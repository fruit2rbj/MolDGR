"""Locate section data and load validated, aligned spot records."""
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import profile, read_json, sha256


def patient(dataset, section):
    if dataset == "pcw":
        return next(group for group in ("4.5-5PCW", "6.5PCW", "9PCW") if group in section)
    return profile(dataset)["section_groups"][section]


def normalized_spot(value):
    return "x".join(str(value).split("x")[-2:])


def patch_path(root, value, dataset="pcw", table=None):
    value = str(value).replace(chr(92), "/")
    layout = {"pcw": "STimage-1K4M/PCW", "scc": "skin"}.get(dataset, dataset)
    marker = f"/{layout}/"
    tail = value.split(marker, 1)[1] if marker in value else value
    candidate = (root / tail).resolve()
    if candidate.is_relative_to(root) and candidate.is_file():
        return candidate
    # An extracted patch table may use filenames relative to its own directory.
    if table is not None and not Path(value).is_absolute():
        candidate = (table.parent / value).resolve()
        if candidate.is_relative_to(root) and candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Cannot resolve patch within the {dataset} data root: {value}")


def coordinate_path(root, dataset, section):
    if dataset == "pcw":
        return root / "coord" / f"{section}_coord.csv"
    return root / "ST-spotfiles" / f"{section}_selection.tsv"


def read_coordinates(root, dataset, section):
    path = coordinate_path(root, dataset, section)
    if dataset == "pcw":
        pos = pd.read_csv(path)
        pos.index = pos.iloc[:, 0].map(normalized_spot)
        pos["x"] = [int(spot.split("x")[0]) for spot in pos.index]
        pos["y"] = [int(spot.split("x")[1]) for spot in pos.index]
        return pos.rename(columns={"xaxis": "pixel_x", "yaxis": "pixel_y"})
    pos = pd.read_csv(path, sep="\t")
    pos[["x", "y"]] = pos[["x", "y"]].round().astype(int)
    pos.index = pos["x"].astype(str) + "x" + pos["y"].astype(str)
    return pos


def read_counts(root, dataset, section):
    if dataset == "pcw":
        path = root / "gene_exp" / f"{section}_count.csv"
        counts = pd.read_csv(path)
        counts.index = counts.iloc[:, 0].map(normalized_spot)
        return path, counts.iloc[:, 1:]
    path = root / "ST-cnts" / f"{section}_sub.parquet"
    return path, pd.read_parquet(path)


def find_patch_table(root, dataset, section):
    if dataset == "pcw":
        return root / "PCW" / section / "per_patch.csv"
    extracted = root / "patches" / section / "per_patch.csv"
    if extracted.is_file():
        return extracted
    exact = root / section / "per_patch.csv"
    candidates = [exact] if exact.is_file() else []
    candidates.extend(root.glob(f"*_{section}/per_patch.csv"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one patch table for {dataset}/{section}, found {len(candidates)}")
    return candidates[0]


def load_input(directory, data_root, dataset="pcw"):
    directory, data_root = Path(directory).resolve(), Path(data_root).resolve()
    manifest = read_json(directory / "manifest.json")
    protocol = profile(dataset)
    if (manifest["dataset"] != dataset or manifest["genes"] != protocol["genes"]
            or manifest["splits"] != protocol["folds"] or manifest["gene_sha256"] != protocol["panel_sha256"]):
        raise ValueError(f"Input manifest does not match the {dataset} gene panel and folds")
    expected = {section for fold in protocol["folds"] for section in fold["heldout"]}
    found = [record["section"] for record in manifest["sections"]]
    if set(found) != expected or len(found) != len(expected):
        raise ValueError(f"Input manifest does not contain each {dataset} section exactly once")
    sections = {}
    for record in manifest["sections"]:
        name = record["section"]
        archive = directory / f"{name}.npz"
        if sha256(archive) != record["aligned_input_sha256"]:
            raise ValueError(f"Prepared input changed: {name}")
        with np.load(archive, allow_pickle=False) as file:
            section = {key: file[key] for key in ("target", "coords", "pixels", "spot_ids", "patches")}
        section["patches"] = [str(patch_path(data_root, value, dataset)) for value in section["patches"]]
        sections[name] = section
    return manifest, sections
