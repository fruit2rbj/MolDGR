"""Prepare aligned PCW patches and expression arrays."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from .settings import PANEL, profile, read_json, sha256, write_json


def patient(dataset, section):
    if dataset != "pcw":
        raise ValueError(f"Unsupported dataset: {dataset}")
    return next(group for group in ("4.5-5PCW", "6.5PCW", "9PCW") if group in section)



def normalized_spot(value):
    return "x".join(str(value).split("x")[-2:])



def patch_path(root, value):
    value = str(value).replace(chr(92), "/")
    marker = "/STimage-1K4M/PCW/"
    tail = value.split(marker, 1)[1] if marker in value else value
    path = (root / tail).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise FileNotFoundError(f"Cannot resolve patch within the PCW data root: {value}")
    return path



def prepare(data_root, output):
    """Build input arrays in the historical row order (y, then x)."""
    data_root = Path(data_root).resolve()
    output = Path(output).resolve()
    protocol = profile()
    genes = protocol["genes"]
    if sha256(PANEL) != protocol["panel_sha256"]:
        raise ValueError("Packaged PCW gene panel does not match the protocol")
    names = sorted(path.name.removesuffix("_coord.csv")
                   for path in (data_root / "coord").glob("*_coord.csv"))
    expected = sorted(section for fold in protocol["folds"] for section in fold["heldout"])
    if names != expected:
        raise ValueError(f"PCW sections differ from the protocol. Missing: {sorted(set(expected) - set(names))}")
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for name in names:
        count_path = data_root / "gene_exp" / f"{name}_count.csv"
        pos_path = data_root / "coord" / f"{name}_coord.csv"
        patch_table = data_root / "PCW" / name / "per_patch.csv"
        counts = pd.read_csv(count_path)
        counts.index = counts.iloc[:, 0].map(normalized_spot)
        counts = counts.iloc[:, 1:]
        pos = pd.read_csv(pos_path)
        pos.index = pos.iloc[:, 0].map(normalized_spot)
        pos["x"] = [int(spot.split("x")[0]) for spot in pos.index]
        pos["y"] = [int(spot.split("x")[1]) for spot in pos.index]
        if not counts.index.is_unique or not pos.index.is_unique:
            raise ValueError(f"Duplicate expression or coordinate spot in {name}")
        meta = pos.loc[counts.index.intersection(pos.index)].sort_values(["y", "x"])
        ids = meta.index.astype(str).to_numpy()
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
        paths = [str(patch_path(data_root, patches.loc[tuple(xy), "path"]).relative_to(data_root))
                 for xy in coords]
        pixels = meta[["xaxis", "yaxis"]].to_numpy(float)
        archive = output / f"{name}.npz"
        np.savez_compressed(archive, target=target.astype(np.float32), coords=coords, pixels=pixels,
                            spot_ids=ids.astype(str), patches=np.asarray(paths))
        records.append(dict(section=name, patient=patient("pcw", name), spots=len(ids),
                            patch_table=str(patch_table.relative_to(data_root)),
                            patch_table_sha256=sha256(patch_table), aligned_input_sha256=sha256(archive),
                            counts_sha256=sha256(count_path), coordinates_sha256=sha256(pos_path)))
    write_json(output / "manifest.json", dict(dataset="pcw", genes=genes, splits=protocol["folds"],
               gene_sha256=protocol["panel_sha256"], sections=records))



def load_input(directory, data_root):
    directory, data_root = Path(directory).resolve(), Path(data_root).resolve()
    manifest = read_json(directory / "manifest.json")
    protocol = profile()
    if manifest["genes"] != protocol["genes"] or manifest["splits"] != protocol["folds"]:
        raise ValueError("Input manifest does not match the PCW gene panel and folds")
    expected = {section for fold in protocol["folds"] for section in fold["heldout"]}
    found = [record["section"] for record in manifest["sections"]]
    if set(found) != expected or len(found) != len(expected):
        raise ValueError("Input manifest does not contain each PCW section exactly once")
    sections = {}
    for record in manifest["sections"]:
        name = record["section"]
        archive = directory / f"{name}.npz"
        if sha256(archive) != record["aligned_input_sha256"]:
            raise ValueError(f"Prepared input changed: {name}")
        with np.load(archive, allow_pickle=False) as file:
            section = {key: file[key] for key in ("target", "coords", "pixels", "spot_ids", "patches")}
        section["patches"] = [str(patch_path(data_root, value)) for value in section["patches"]]
        sections[name] = section
    return manifest, sections
