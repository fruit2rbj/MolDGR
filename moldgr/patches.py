"""Extract 224-pixel PCW spots from the provided section images."""
import csv
from pathlib import Path
import shutil
import subprocess
import tempfile

from .settings import profile


def crop_section(image_path, coordinate_path, output, section):
    vips = shutil.which("vips")
    if not vips:
        raise RuntimeError("Install the libvips command-line tools to extract raw PCW patches")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with tempfile.TemporaryDirectory(prefix="moldgr-crops-") as temporary:
        # Decode the section once so each crop can read the native VIPS image.
        slide = Path(temporary) / "slide.v"
        subprocess.run([vips, "copy", str(image_path), str(slide)], check=True)
        with coordinate_path.open(newline="", encoding="utf-8-sig") as file:
            for record in csv.DictReader(file):
                barcode = next(iter(record.values()))
                pixel_x, pixel_y = float(record["xaxis"]), float(record["yaxis"])
                x, y = (round(float(value)) for value in barcode.split("x")[-2:])
                left, top = int(pixel_x - 112), int(pixel_y - 112)
                filename = f"{section}_{x}_{y}.png"
                subprocess.run([vips, "crop", str(slide), str(output / filename),
                                str(left), str(top), "224", "224"], check=True)
                rows.append((x, y, pixel_x, pixel_y, str(Path("PCW") / section / filename)))
    with (output / "per_patch.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("x", "y", "pixel-x", "pixel-y", "path"))
        writer.writerows(rows)


def extract_patches(data_root):
    root = Path(data_root).resolve()
    sections = sorted(name for fold in profile()["folds"] for name in fold["heldout"])
    for section in sections:
        for source in (root / "image" / f"{section}.png", root / "coord" / f"{section}_coord.csv"):
            if not source.is_file():
                raise FileNotFoundError(source)
    output = root / "PCW"
    output.mkdir(exist_ok=False)
    for section in sections:
        crop_section(root / "image" / f"{section}.png", root / "coord" / f"{section}_coord.csv",
                     output / section, section)
