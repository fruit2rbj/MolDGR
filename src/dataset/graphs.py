"""Validate graph tensors against the aligned spot records."""
import numpy as np
import torch


def load_aligned_graph(path, section, panel_sha256):
    """Require graph rows and edge endpoints to use the prepared spot order."""
    graph = torch.load(path, map_location="cpu", weights_only=False)
    count = len(section["target"])
    if (graph.spot_ids != list(section["spot_ids"])
            or not np.array_equal(graph.pos.numpy(), section["coords"])
            or graph.gene_sha256 != panel_sha256
            or graph.x.shape != (count, 1024)
            or not torch.isfinite(graph.x).all()):
        raise ValueError(f"Misaligned graph or invalid node features: {path}")
    for edge_index in (graph.edge_index_spatial, graph.edge_index_semantic):
        if (edge_index.dtype != torch.long or edge_index.ndim != 2 or edge_index.shape[0] != 2
                or not edge_index.numel() or edge_index.min() < 0 or edge_index.max() >= count):
            raise ValueError(f"Graph edge refers to an invalid spot: {path}")
    return graph
