"""Extract 224-pixel spot patches from histology images."""
import csv
from pathlib import Path
import shutil
import subprocess
import tempfile

from ..dataset.io import read_coordinates, read_counts
from ..utils import profile


def crop_spots(image_path, output, section, rows, relative_path):
    vips = shutil.which("vips")
    if not vips:
        raise RuntimeError("Install the libvips command-line tools to extract spot patches")
    output.mkdir(parents=True, exist_ok=False)
    records = []
    with tempfile.TemporaryDirectory(prefix="moldgr-crops-") as temporary:
        # Decode the section once and crop from the native VIPS image.
        slide = Path(temporary) / "slide.v"
        subprocess.run([vips, "copy", str(image_path), str(slide)], check=True)
        for x, y, pixel_x, pixel_y in rows:
            left, top = int(pixel_x - 112), int(pixel_y - 112)
            filename = f"{section}_{x}_{y}.png"
            subprocess.run([vips, "crop", str(slide), str(output / filename),
                            str(left), str(top), "224", "224"], check=True)
            records.append((x, y, pixel_x, pixel_y, str(relative_path / filename)))
    with (output / "per_patch.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("x", "y", "pixel-x", "pixel-y", "path"))
        writer.writerows(records)


def crop_section(image_path, coordinate_path, output, section):
    with coordinate_path.open(newline="", encoding="utf-8-sig") as file:
        rows = []
        for record in csv.DictReader(file):
            barcode = next(iter(record.values()))
            x, y = (round(float(value)) for value in barcode.split("x")[-2:])
            rows.append((x, y, float(record["xaxis"]), float(record["yaxis"])))
    crop_spots(image_path, output, section, rows, Path("PCW") / section)


def section_image(root, dataset, section, group):
    canonical = root / "image" / f"{section}.png"
    if canonical.is_file():
        return canonical
    images = root / "ST-imgs"
    if dataset == "her2st":
        matches = sorted(p for p in (images / group / section).glob("*")
                         if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"})
    elif dataset == "stnet":
        matches = [images / f"HE_{section}{ext}" for ext in (".tif", ".jpg")]
        matches = [p for p in matches if p.is_file()][:1]
    else:
        matches = sorted(images.glob(f"*_{section}.jpg"))
    if len(matches) != 1:
        raise ValueError(f"Expected one histology image for {dataset}/{section}, found {len(matches)}")
    return matches[0]


def extract_patches(data_root, dataset="pcw"):
    root = Path(data_root).resolve()
    protocol = profile(dataset)
    sections = sorted(name for fold in protocol["folds"] for name in fold["heldout"])
    if dataset == "pcw":
        output = root / "PCW"
        for section in sections:
            for source in (root / "image" / f"{section}.png", root / "coord" / f"{section}_coord.csv"):
                if not source.is_file():
                    raise FileNotFoundError(source)
        output.mkdir(exist_ok=False)
        for section in sections:
            crop_section(root / "image" / f"{section}.png", root / "coord" / f"{section}_coord.csv",
                         output / section, section)
        return

    inputs = {}
    for section in sections:
        image = section_image(root, dataset, section, protocol["section_groups"][section])
        coordinates = read_coordinates(root, dataset, section)
        _, counts = read_counts(root, dataset, section)
        selected = coordinates.loc[counts.index.intersection(coordinates.index)]
        if len(selected) != protocol["section_spots"][section]:
            raise ValueError(f"Unexpected number of patch sites for {dataset}/{section}")
        inputs[section] = image, selected[["x", "y", "pixel_x", "pixel_y"]]
    output = root / "patches"
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix=".moldgr-patches-", dir=root) as temporary:
        staged = Path(temporary) / "patches"
        for section, (image, selected) in inputs.items():
            crop_spots(image, staged / section, section, selected.itertuples(index=False, name=None),
                       Path("patches") / section)
        staged.rename(output)
