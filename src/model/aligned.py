"""Spot-aligned MolDGR with cached graph tensors for each section."""
from pathlib import Path

import torch

from ..dataset.graphs import load_aligned_graph
from .moldgr import NGHist2ST


class AlignedMolDGR(NGHist2ST):
    """Cache validated graph tensors and evaluation-only graph embeddings."""

    def __init__(self, sections, panel_sha256, **kwargs):
        super().__init__(**kwargs)
        self.sections = sections
        self.panel_sha256 = panel_sha256
        self._graphs = {}
        self._evaluation_graphs = {}

    def graph(self, name):
        section = name.split("+", 1)[0]
        if section not in self._graphs:
            path = Path(self.graph_dir) / f"{section}_graph.pt"
            graph = load_aligned_graph(path, self.sections[section], self.panel_sha256)
            self._graphs[section] = graph
        graph = self._graphs[section]
        if graph.x.device != self.device:
            graph = graph.to(self.device)
        return graph

    def get_dual_graph_feats(self, names, node_indices):
        results = {}
        cache = not self.training and not torch.is_grad_enabled()
        for name in sorted(set(names)):
            if cache and name in self._evaluation_graphs:
                results[name] = self._evaluation_graphs[name]
            else:
                graph = self.graph(name)
                results[name] = (self.gnn_spatial(graph.x, graph.edge_index_spatial),
                                 self.gnn_semantic(graph.x, graph.edge_index_semantic))
                if cache:
                    self._evaluation_graphs[name] = results[name]
        return tuple(torch.stack([results[name][branch][idx] for name, idx in zip(names, node_indices)])
                     for branch in (0, 1))
