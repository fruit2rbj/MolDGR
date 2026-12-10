"""Command-line interface for public MolDGR data preparation."""
import argparse
from pathlib import Path


def make_parser():
    parser = argparse.ArgumentParser(description="MolDGR data-preparation utilities")
    sub = parser.add_subparsers(dest="command", required=True)
    patches = sub.add_parser("extract-patches", help="extract 224-pixel PCW spots using libvips")
    patches.add_argument("--data-root", type=Path, required=True)
    prepare = sub.add_parser("prepare", help="prepare aligned PCW expression and patch metadata")
    prepare.add_argument("--data-root", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    return parser


def main():
    args = make_parser().parse_args()
    if args.command == "extract-patches":
        from .patches import extract_patches
        extract_patches(args.data_root)
    else:
        from .inputs import prepare
        prepare(args.data_root, args.output)


if __name__ == "__main__":
    main()
