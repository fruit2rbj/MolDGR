"""Dataset profiles, packaged gene panels, and asset checks."""
import hashlib
import json
from pathlib import Path

# Editable checkouts keep config/ at the project root. Wheels bundle it under moldgr/.
_PACKAGE = Path(__file__).resolve().parent
DATA = _PACKAGE / "config" if (_PACKAGE / "config").is_dir() else _PACKAGE.parent / "config"
DATASETS = ("pcw", "her2st", "stnet", "scc")


def profile_path(dataset="pcw"):
    if dataset not in DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return DATA / dataset / "profile.json"


def panel_path(dataset="pcw"):
    return profile_path(dataset).with_name("genes.npy")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def profile(dataset="pcw"):
    return read_json(profile_path(dataset))


def fold_split(protocol, fold):
    if not 0 <= fold < len(protocol["folds"]):
        raise ValueError(f"Fold {fold} is outside the {protocol['dataset']} split configuration")
    return protocol["folds"][fold]


def check_uni(path, dataset="pcw"):
    path = Path(path).resolve()
    expected = profile(dataset)["uni_sha256"]
    if sha256(path) != expected:
        raise ValueError(f"UNI checkpoint SHA-256 differs from the dataset profile: {path}")
    return path
