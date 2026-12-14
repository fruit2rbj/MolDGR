"""Run the visual path of a trained model on one held-out fold."""
import codecs
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..dataset.io import load_input
from ..dataset.patches import AlignedPatches
from ..model.aligned import AlignedMolDGR
from ..utils import check_uni, fold_split, profile



def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)


def save_predictions(output, manifest, sections, names, predictions):
    """Export model outputs with the identifiers needed to map each row back to a spot."""
    values = np.concatenate([predictions[name] for name in names])
    spots = np.concatenate([sections[name]["spot_ids"] for name in names])
    genes = np.asarray(manifest["genes"], dtype=str)
    if values.shape != (len(spots), len(genes)) or not np.isfinite(values).all():
        raise ValueError("Invalid prediction shape or non-finite values")
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "predictions.npz",
        prediction=values,
        genes=genes,
        spot_ids=spots.astype(str),
        section_ids=np.concatenate([np.repeat(n, len(sections[n]["spot_ids"])) for n in names]),
        coords=np.concatenate([sections[n]["coords"] for n in names]),
        pixels=np.concatenate([sections[n]["pixels"] for n in names]),
    )
    print(f"Saved {len(spots)} spots and {len(genes)} genes to {output / 'predictions.npz'}")


def predict(args):
    """Replay a checkpoint on one held-out fold and export spot-aligned predictions."""
    dataset = getattr(args, "dataset", "pcw")
    p = profile(dataset)
    split = fold_split(p, args.fold)
    uni = check_uni(args.uni, dataset)
    seed_all(p["seed"])
    manifest, sections = load_input(args.inputs, args.data_root, dataset)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA inference but CUDA is unavailable")
    model = AlignedMolDGR(sections, p["panel_sha256"], **dict(p["model"],
                          graph_dir=str(Path(args.graphs).resolve()), uni_weights=str(uni)))
    # Lightning includes NumPy arrays in training metadata alongside the tensors.
    checkpoint_types = [codecs.encode, np.core.multiarray._reconstruct, np.ndarray, np.dtype,
                   np.dtypes.Float32DType, np.dtypes.Float64DType, np.dtypes.Int64DType,
                   np.dtypes.StrDType]
    previous_types = list(torch.serialization.get_safe_globals())
    torch.serialization.add_safe_globals(checkpoint_types)
    try:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    finally:
        torch.serialization.clear_safe_globals()
        torch.serialization.add_safe_globals(previous_types)
    state = checkpoint["state_dict"]
    provenance = checkpoint.get("e11", {})
    provenance_model = provenance.get("effective", {})
    if (provenance.get("uni_sha256", p["uni_sha256"]) != p["uni_sha256"]
            or provenance_model.get("fold", args.fold) != args.fold
            or provenance_model.get("gene_sha256", p["panel_sha256"]) != p["panel_sha256"]):
        raise ValueError("Checkpoint fold, gene panel, or UNI version differs from the requested protocol")
    current = model.state_dict()
    frozen = {name for name, value in model.named_parameters() if not value.requires_grad}
    missing = set(current) - set(state)
    molecular = {f"molecular_proj_head.{key}" for key in model.molecular_proj_head.state_dict()}
    # Shared-head checkpoints can still be replayed through the visual path.
    if molecular.isdisjoint(state):
        missing -= molecular
    if not missing <= frozen:
        raise ValueError("The checkpoint is missing trained parameters or model buffers")
    model.load_state_dict({**current, **state}, strict=True)
    model.eval().to(device)
    names = split["heldout"]
    loader = DataLoader(AlignedPatches(sections, names), batch_size=1,
                        num_workers=1, shuffle=False)
    rows = {name: [] for name in names}
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for patch, batch_names, indices in loader:
            output = model(patch.to(device), None, batch_names, indices.to(device))[0]
            for name, row in zip(batch_names, output.float().cpu().numpy()):
                rows[name.split("+", 1)[0]].append(row)
    output = Path(args.output).resolve()
    predictions = {name: np.stack(values) for name, values in rows.items()}
    save_predictions(output, manifest, sections, names, predictions)
