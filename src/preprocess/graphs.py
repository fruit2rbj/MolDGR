"""Build the aligned spatial and semantic graphs for each section."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.neighbors import kneighbors_graph, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch.utils.data import DataLoader
from torch_geometric.data import Data
from torch_geometric.utils import from_scipy_sparse_matrix, remove_self_loops, add_self_loops
from torchvision import transforms
from tqdm import tqdm

from ..dataset.graphs import load_aligned_graph
from ..dataset.io import load_input, patch_path
from ..dataset.patches import PatchDataset
from ..model.moldgr import load_uni_model
from ..utils import check_uni, profile, profile_path, read_json, sha256


def extract_features(image_paths, model, device):
    transform = transforms.Compose([transforms.Resize(224), transforms.ToTensor(), transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
    dataset = PatchDataset(image_paths, transform=transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    features = []
    with torch.no_grad():
        for batch in tqdm(loader, desc='Extracting Features'):
            features.append(model(batch.to(device)).cpu())
    return torch.cat(features, dim=0)

def build_hierarchical_adj(base_metric_data, cluster_metric_data, k_knn, n_clusters, metric_type='euclidean'):
    """
    Build a graph with local neighbors and edges linking cluster representatives.

    Use base_metric_data for Euclidean or cosine KNN and cluster_metric_data
    for K-means and representative selection. Return a [2, E] edge index.
    """
    data_np = base_metric_data.numpy()
    cluster_data_np = cluster_metric_data.numpy()
    num_nodes = data_np.shape[0]
    if num_nodes < 2:
        return torch.empty((2, 0), dtype=torch.long)
    k_knn = max(1, min(k_knn, num_nodes - 1))
    n_clusters = max(1, min(n_clusters, num_nodes))
    if metric_type == 'euclidean':
        adj_knn = kneighbors_graph(data_np, n_neighbors=k_knn, mode='connectivity', include_self=False)
        knn_edge_index, _ = from_scipy_sparse_matrix(adj_knn)
    else:
        nbrs = NearestNeighbors(n_neighbors=k_knn + 1, metric='cosine', algorithm='brute').fit(data_np)
        _, indices = nbrs.kneighbors(data_np)
        sources, targets = ([], [])
        for i in range(num_nodes):
            for neighbor in indices[i, 1:]:
                sources.append(i)
                targets.append(neighbor)
        knn_edge_index = torch.tensor([sources, targets], dtype=torch.long)
    kmeans = KMeans(n_clusters=n_clusters, n_init=10)
    cluster_labels = kmeans.fit_predict(cluster_data_np)
    centroid_indices = []
    for cid in range(n_clusters):
        member_indices = np.where(cluster_labels == cid)[0]
        if len(member_indices) == 0:
            continue
        center = cluster_data_np[member_indices].mean(axis=0)
        if metric_type == 'euclidean':
            dists = np.linalg.norm(cluster_data_np[member_indices] - center, axis=1)
        else:
            dists = np.linalg.norm(cluster_data_np[member_indices] - center, axis=1)
        exemplar_idx = member_indices[np.argmin(dists)]
        centroid_indices.append(exemplar_idx)
    extra_sources = []
    extra_targets = []
    for i in range(num_nodes):
        cid = cluster_labels[i]
        if cid < len(centroid_indices):
            c_idx = centroid_indices[cid]
            if i != c_idx:
                extra_sources.extend([i, c_idx])
                extra_targets.extend([c_idx, i])
    unique_centroids = list(set(centroid_indices))
    for i in range(len(unique_centroids)):
        for j in range(i + 1, len(unique_centroids)):
            c1 = unique_centroids[i]
            c2 = unique_centroids[j]
            extra_sources.extend([c1, c2])
            extra_targets.extend([c2, c1])
    highway_edge_index = torch.tensor([extra_sources, extra_targets], dtype=torch.long)
    if highway_edge_index.numel() > 0:
        full_edge_index = torch.cat([knn_edge_index, highway_edge_index], dim=1)
    else:
        full_edge_index = knn_edge_index
    full_edge_index = torch.unique(full_edge_index, dim=1)
    full_edge_index, _ = remove_self_loops(full_edge_index)
    full_edge_index, _ = add_self_loops(full_edge_index, num_nodes=num_nodes)
    return full_edge_index


def section_graph(name, coords, features, aligned, config, seed, panel_sha256):
    """Build in patch-table order and remap both edge lists to target order."""
    spot_ids = [f"{x}x{y}" for x, y in coords]
    if len(set(spot_ids)) != len(coords) or set(spot_ids) != set(aligned["spot_ids"]):
        raise ValueError(f"Patch and expression spot sets differ: {name}")
    lookup = {spot: index for index, spot in enumerate(spot_ids)}
    order = np.array([lookup[spot] for spot in aligned["spot_ids"]])
    inverse = np.empty(len(order), dtype=np.int64)
    inverse[order] = np.arange(len(order))
    if not np.array_equal(coords[order], aligned["coords"]):
        raise ValueError(f"Patch and expression coordinates differ: {name}")
    if features.shape != (len(coords), 1024) or not torch.isfinite(features).all():
        raise ValueError(f"Invalid UNI features: {name}")
    xy = torch.tensor(coords, dtype=torch.float32)
    combined = torch.tensor(np.concatenate([StandardScaler().fit_transform(features.numpy()),
                0.5 * StandardScaler().fit_transform(xy.numpy())], axis=1), dtype=torch.float32)
    edges = {}
    with threadpool_limits(limits=4):
        for branch, base, cluster, distance in (
            ("spatial", xy, combined, "euclidean"), ("semantic", features, features, "cosine")
        ):
            branch_seed = int(hashlib.sha256(f"{seed}|{name}|{branch}".encode()).hexdigest()[:8], 16)
            np.random.seed(branch_seed)
            old_edges = build_hierarchical_adj(base, cluster, config[f"{branch}_knn_k"],
                                               config[f"{branch}_clusters"], distance)
            remapped = torch.from_numpy(inverse)[old_edges]
            if not torch.equal(torch.from_numpy(order)[remapped], old_edges):
                raise ValueError(f"Edge remapping changed spot identities: {name}")
            edges[branch] = remapped
    return Data(x=features[order].clone(), pos=xy[order].clone(), edge_index_spatial=edges["spatial"],
                edge_index_semantic=edges["semantic"], spot_ids=list(aligned["spot_ids"]),
                gene_sha256=panel_sha256)


def build_graphs(data_root, inputs, output, uni, device, historical_graphs=None, dataset="pcw"):
    data_root = Path(data_root).resolve()
    output = Path(output).resolve()
    protocol = profile(dataset)
    manifest, sections = load_input(inputs, data_root, dataset)
    torch.set_num_threads(4)
    model = None
    if historical_graphs:
        historical_graphs = Path(historical_graphs).resolve()
    else:
        model = load_uni_model(check_uni(uni, dataset), dynamic_img_size=True).to(device).eval()
    output.mkdir(parents=True, exist_ok=False)
    for record in manifest["sections"]:
        name = record["section"]
        table = (data_root / record["patch_table"]).resolve()
        if not table.is_relative_to(data_root):
            raise ValueError(f"Patch table is outside the dataset root: {table}")
        if sha256(table) != record["patch_table_sha256"]:
            raise ValueError(f"Patch table changed after input preparation: {table}")
        frame = pd.read_csv(table)
        xy = frame[["x", "y"]].to_numpy()
        if not np.allclose(xy, np.rint(xy)):
            raise ValueError(f"Non-integral patch coordinates: {table}")
        coords = xy.astype(np.int64)
        if model is None:
            cached = torch.load(table.with_name("per_patch_features.pt"), map_location="cpu", weights_only=True)
            features = cached["features"] if isinstance(cached, dict) else cached
            features = torch.as_tensor(features).float().contiguous()
            old = torch.load(historical_graphs / f"{name}_graph.pt", map_location="cpu", weights_only=False)
            if not torch.equal(old.x, features) or not np.array_equal(old.pos.numpy(), coords):
                raise ValueError(f"Historical graph and cached patch rows differ: {name}")
        else:
            paths = [str(patch_path(data_root, value, dataset, table)) for value in frame["path"]]
            features = extract_features(paths, model, device).float().contiguous()
        aligned = sections[name]
        if len(coords) != len(aligned["coords"]):
            spot_ids = set(aligned["spot_ids"])
            keep = np.array([f"{x}x{y}" in spot_ids for x, y in coords])
            coords, features = coords[keep], features[keep]
        graph = section_graph(name, coords, features, aligned, protocol["graph"],
                              protocol["seed"], protocol["panel_sha256"])
        target = output / f"{name}_graph.pt"
        torch.save(graph, target)
        load_aligned_graph(target, sections[name], protocol["panel_sha256"])
        print(f"{name}: {graph.num_nodes} aligned spots", flush=True)


def validate_graphs(inputs, data_root, graphs, original=False, dataset="pcw"):
    if original and dataset != "pcw":
        raise ValueError("Frozen original graph hashes are bundled for PCW")
    _, sections = load_input(inputs, data_root, dataset)
    protocol = profile(dataset)
    hashes = (read_json(profile_path(dataset).with_name("source_hashes.json"))["recorded_graph_sha256"]
              if original else {})
    for name, section in sections.items():
        file = Path(graphs) / f"{name}_graph.pt"
        load_aligned_graph(file, section, protocol["panel_sha256"])
        if original and sha256(file) != hashes[file.name]:
            raise ValueError(f"Graph does not match the frozen file SHA-256: {file.name}")
    print(f"Validated {len(sections)} aligned graphs.")
