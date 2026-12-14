"""Align section inputs and compute smoothed 250-gene expression targets."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from ..dataset.io import (
    coordinate_path, find_patch_table, patch_path, patient, read_coordinates, read_counts,
)
from ..utils import panel_path, profile, sha256, write_json


def prepare(data_root, output, dataset="pcw"):
    """Build input arrays in the historical row order (y, then x)."""
    data_root = Path(data_root).resolve()
    output = Path(output).resolve()
    protocol = profile(dataset)
    genes = protocol["genes"]
    if sha256(panel_path(dataset)) != protocol["panel_sha256"]:
        raise ValueError(f"Packaged {dataset} gene panel does not match the profile")
    expected = sorted(section for fold in protocol["folds"] for section in fold["heldout"])
    names = expected
    if dataset == "pcw":
        names = sorted(path.name.removesuffix("_coord.csv")
                       for path in (data_root / "coord").glob("*_coord.csv"))
    missing = [name for name in expected if not coordinate_path(data_root, dataset, name).is_file()]
    if names != expected or missing:
        raise ValueError(f"{dataset} sections differ from the profile. Missing: {missing}")
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for name in names:
        count_path, counts = read_counts(data_root, dataset, name)
        pos_path = coordinate_path(data_root, dataset, name)
        pos = read_coordinates(data_root, dataset, name)
        patch_table = find_patch_table(data_root, dataset, name)
        if not counts.index.is_unique or not pos.index.is_unique:
            raise ValueError(f"Duplicate expression or coordinate spot in {name}")
        meta = pos.loc[counts.index.intersection(pos.index)].sort_values(["y", "x"])
        ids = meta.index.astype(str).to_numpy()
        if dataset != "pcw" and len(ids) != protocol["section_spots"][name]:
            raise ValueError(f"Unexpected spot count for {dataset}/{name}: {len(ids)}")
        raw = counts.loc[ids, genes].to_numpy(dtype=np.float64)
        if not (len(ids) and np.isfinite(raw).all() and (raw >= 0).all() and np.allclose(raw, np.rint(raw))):
            raise ValueError(f"Invalid count matrix for {name}")
        unsmoothed = np.log10(normalize(raw, norm="l1", axis=1) * 10000 + 1)
        coords = meta[["x", "y"]].to_numpy(dtype=np.int64)
        lookup = {tuple(xy): index for index, xy in enumerate(coords)}
        offsets = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        target = np.stack([unsmoothed[[lookup[(int(x) + dx, int(y) + dy)]
                            for dx, dy in offsets if (int(x) + dx, int(y) + dy) in lookup]].mean(0)
                           for x, y in coords])
        patches = pd.read_csv(patch_table)
        patches[["x", "y"]] = patches[["x", "y"]].round().astype(int)
        if patches.duplicated(["x", "y"]).any():
            raise ValueError(f"Duplicate rows in {patch_table}")
        patches = patches.set_index(["x", "y"])
        paths = [str(patch_path(data_root, patches.loc[tuple(xy), "path"], dataset, patch_table).relative_to(data_root))
                 for xy in coords]
        pixels = meta[["pixel_x", "pixel_y"]].to_numpy(float)
        archive = output / f"{name}.npz"
        np.savez_compressed(archive, target=target.astype(np.float32), coords=coords, pixels=pixels,
                            spot_ids=ids.astype(str), patches=np.asarray(paths))
        records.append(dict(section=name, patient=patient(dataset, name), spots=len(ids),
                            patch_table=str(patch_table.relative_to(data_root)),
                            patch_table_sha256=sha256(patch_table), aligned_input_sha256=sha256(archive),
                            counts_sha256=sha256(count_path), coordinates_sha256=sha256(pos_path)))
    write_json(output / "manifest.json", dict(dataset=dataset, genes=genes, splits=protocol["folds"],
               gene_sha256=protocol["panel_sha256"], sections=records))
