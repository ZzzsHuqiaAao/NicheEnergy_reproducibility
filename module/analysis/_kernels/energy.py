"""Local state-modulated Dirichlet energy."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors

def build_knn_graph(coords: np.ndarray, sections: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return focal, neighbour and distance arrays within each section/spot."""
    focal_parts: list[np.ndarray] = []
    neighbour_parts: list[np.ndarray] = []
    distance_parts: list[np.ndarray] = []
    sections = np.asarray(sections).astype(str)
    for section in pd.unique(sections):
        idx = np.flatnonzero(sections == section)
        if len(idx) < 2:
            continue
        use_k = min(k, len(idx) - 1)
        model = NearestNeighbors(n_neighbors=use_k, algorithm="auto", n_jobs=8).fit(coords[idx])
        distances, neighbours = model.kneighbors(None, n_neighbors=use_k, return_distance=True)
        focal_parts.append(np.repeat(idx.astype(np.int32), use_k))
        neighbour_parts.append(idx[neighbours.ravel()].astype(np.int32))
        distance_parts.append(distances.ravel().astype(np.float32))
    if not focal_parts:
        raise RuntimeError("No section contained enough cells for a spatial graph")
    focal = np.concatenate(focal_parts)
    neighbour = np.concatenate(neighbour_parts)
    distance = np.concatenate(distance_parts)
    expected_edges = sum(max(min(k, int((sections == section).sum()) - 1), 0) * int((sections == section).sum()) for section in pd.unique(sections))
    if len(focal) != expected_edges:
        raise RuntimeError(f"KNN edge count mismatch: {len(focal)} != {expected_edges}")
    return focal, neighbour, distance

def torch_lower_median(values: np.ndarray) -> float:
    """Match ``torch.median`` for a one-dimensional finite array."""
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan")
    kth = (len(values) - 1) // 2
    return float(np.partition(values.copy(), kth)[kth])

def local_diagnostics(
    z: np.ndarray,
    s: np.ndarray,
    focal: np.ndarray,
    neighbour: np.ndarray,
    distance: np.ndarray,
    chunk_edges: int = 250_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute local state-modulated Dirichlet energy and the same-graph unweighted s gradient."""
    n = s.shape[0]
    distance_scale = max(torch_lower_median(distance), 1e-8)
    z_norm = np.linalg.norm(z, axis=1).astype(np.float32)
    numerator = np.zeros(n, dtype=np.float64)
    denominator = np.zeros(n, dtype=np.float64)
    gradient_sum = np.zeros(n, dtype=np.float64)
    count = np.zeros(n, dtype=np.int32)
    for start in range(0, len(focal), chunk_edges):
        stop = min(start + chunk_edges, len(focal))
        a = focal[start:stop]
        b = neighbour[start:stop]
        delta = np.asarray(s[a], dtype=np.float32) - np.asarray(s[b], dtype=np.float32)
        squared = np.einsum("ij,ij->i", delta, delta, optimize=True).astype(np.float32)
        dot = np.einsum("ij,ij->i", np.asarray(z[a]), np.asarray(z[b]), optimize=True)
        cosine = dot / np.maximum(z_norm[a] * z_norm[b], 1e-8)
        intrinsic = np.clip(0.5 * (1.0 + cosine), 0.0, 1.0).astype(np.float32)
        distance_weight = (0.7 + 0.3 / (1.0 + distance[start:stop] / distance_scale)).astype(np.float32)
        weight = intrinsic * distance_weight
        np.add.at(numerator, a, weight * squared)
        np.add.at(denominator, a, weight)
        np.add.at(gradient_sum, a, squared)
        np.add.at(count, a, 1)
    energy = np.divide(numerator, denominator, out=np.full(n, np.nan), where=denominator > 0)
    gradient = np.divide(gradient_sum, count, out=np.full(n, np.nan), where=count > 0)
    global_direct = float(np.sum(numerator) / max(np.sum(denominator), 1e-8))
    return energy.astype(np.float32), gradient.astype(np.float32), denominator.astype(np.float32), global_direct

def percentile_within_section(values: np.ndarray, sections: np.ndarray) -> np.ndarray:
    output = np.full(len(values), np.nan, dtype=np.float32)
    for section in pd.unique(sections):
        idx = np.flatnonzero(sections == section)
        local = np.asarray(values[idx], dtype=np.float64)
        finite = np.isfinite(local)
        if not finite.any():
            continue
        if finite.sum() == 1:
            ranks = np.array([0.5], dtype=np.float64)
        else:
            ranks = rankdata(local[finite], method="average") / (finite.sum() + 1.0)
        output[idx[finite]] = ranks.astype(np.float32)
    return output
