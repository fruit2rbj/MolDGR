"""Command-line entry point for the MolDGR workflow."""
import argparse
import os
from pathlib import Path
import sys

# Support both a source checkout and the installed console command.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .utils import DATASETS, profile


def make_parser():
    parser = argparse.ArgumentParser(description="MolDGR spatial gene expression prediction")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, help_text, *, data=False, work=False, uni=False):
        cmd = commands.add_parser(name, help=help_text, description=help_text)
        cmd.add_argument("--dataset", choices=DATASETS, default="pcw", help="dataset profile (default: pcw)")
        if data:
            cmd.add_argument("--data-root", required=True, type=Path, help="root of one dataset")
        if work:
            cmd.add_argument("--work-dir", type=Path, help="dataset workspace (default: work/<dataset>)")
        if uni:
            cmd.add_argument("--uni", required=True, type=Path, help="original UNI pytorch_model.bin")
        return cmd

    def feature_options(cmd):
        source = cmd.add_mutually_exclusive_group(required=True)
        source.add_argument("--uni", type=Path, help="extract features with the UNI checkpoint")
        source.add_argument("--historical-graphs", type=Path, help="verify cached features against trusted graphs")
        cmd.add_argument("--device", default="cuda", help="device for feature extraction (default: cuda)")

    preprocess = command("preprocess", "prepare expression, build both graphs and check alignment", data=True, work=True)
    feature_options(preprocess)
    preprocess.add_argument("--extract-patches", action="store_true", help="first crop missing patch sets with libvips")

    predict = command("predict", "replay one checkpoint on a held-out fold", data=True, work=True, uni=True)
    predict.add_argument("--fold", required=True, type=int)
    predict.add_argument("--checkpoint", type=Path, required=True, help="compatible MolDGR checkpoint")
    predict.add_argument("--device", default="cuda", help="cuda or cpu")
    predict.add_argument("--inputs", type=Path, help="override the prepared inputs directory")
    predict.add_argument("--graphs", type=Path, help="override the aligned graph directory")
    predict.add_argument("--output", type=Path, help="default: <work-dir>/replay/foldN")

    command("extract-patches", "crop 224 x 224 patches using libvips", data=True)
    prepare = command("prepare", "align expression and patch metadata", data=True)
    graphs = command("graphs", "build spatial and semantic graphs from prepared inputs", data=True)
    feature_options(graphs)
    validate = command("validate-graphs", "check graph rows and edge endpoints", data=True)
    validate.add_argument("--graphs", type=Path, required=True)
    validate.add_argument("--original", action="store_true", help="also check archived PCW graph hashes")
    for cmd in (prepare, graphs):
        cmd.add_argument("--output", type=Path, required=True)
    for cmd in (graphs, validate):
        cmd.add_argument("--inputs", type=Path, required=True)
    return parser


def resolve_args(argv=None):
    """Resolve workspace defaults and validate the requested fold."""
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.command in {"preprocess", "predict"}:
        work = args.work_dir = args.work_dir or Path("work") / args.dataset
        args.inputs = getattr(args, "inputs", None) or work / "inputs"
        args.graphs = getattr(args, "graphs", None) or work / "graphs"
    if args.command == "predict":
        count = len(profile(args.dataset)["folds"])
        if not 0 <= args.fold < count:
            parser.error(f"{args.dataset} fold must be in 0..{count - 1}")
        args.output = args.output or work / "replay" / f"fold{args.fold}"
    return args


def main(argv=None):
    args = resolve_args(argv)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.command == "predict":
        from .experiment.predict import predict
        predict(args)
    else:
        from .preprocess.pipeline import run
        run(args)


if __name__ == "__main__":
    main()
