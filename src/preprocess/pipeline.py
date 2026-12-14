"""Execute one preprocessing stage or the complete preparation workflow."""


def run(args):
    full = args.command == "preprocess"
    if full:
        for path in (args.inputs, args.graphs):
            if path.exists():
                raise FileExistsError(f"{path} exists. Use a fresh workspace or run individual stages.")
    if args.command == "extract-patches" or (full and args.extract_patches):
        from .patches import extract_patches
        extract_patches(args.data_root, args.dataset)
    if full or args.command == "prepare":
        from .expression import prepare
        prepare(args.data_root, args.inputs if full else args.output, args.dataset)
    if full or args.command == "graphs":
        from .graphs import build_graphs
        build_graphs(args.data_root, args.inputs, args.graphs if full else args.output,
                     args.uni, args.device, args.historical_graphs, args.dataset)
    if full or args.command == "validate-graphs":
        from .graphs import validate_graphs
        validate_graphs(args.inputs, args.data_root, args.graphs,
                        original=not full and args.original, dataset=args.dataset)
