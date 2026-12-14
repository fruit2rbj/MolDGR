import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.preprocess.graphs import section_graph


class GraphAlignmentTest(unittest.TestCase):
    def test_remaps_both_feature_rows_and_graph_endpoints(self):
        coords = np.array([[2, 0], [0, 0], [1, 0]])
        features = torch.stack([torch.full((1024,), float(i)) for i in (2, 0, 1)])
        aligned = {"spot_ids": ["0x0", "1x0", "2x0"], "coords": coords[[1, 2, 0]]}
        spatial = torch.tensor([[0, 1], [1, 2]])
        semantic = torch.tensor([[2, 1], [0, 0]])
        config = dict(spatial_knn_k=1, semantic_knn_k=1, spatial_clusters=1, semantic_clusters=1)

        with patch("src.preprocess.graphs.build_hierarchical_adj", side_effect=[spatial, semantic]):
            result = section_graph("section", coords, features, aligned, config, 2020, "panel")

        torch.testing.assert_close(result.x[:, 0], torch.tensor([0.0, 1.0, 2.0]))
        torch.testing.assert_close(result.edge_index_spatial, torch.tensor([[2, 0], [0, 1]]))
        torch.testing.assert_close(result.edge_index_semantic, torch.tensor([[1, 0], [2, 2]]))
