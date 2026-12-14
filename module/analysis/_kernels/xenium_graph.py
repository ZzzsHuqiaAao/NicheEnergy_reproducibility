"""Spatial graph construction and iterative tumour-domain decoding."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse, stats
from pathlib import Path
from dataclasses import dataclass
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata


@dataclass
class DecodeResult:
    q: np.ndarray
    domain: np.ndarray
    hard: np.ndarray
    boundary: np.ndarray
    interface_endpoint: np.ndarray
    node_transition: np.ndarray
    side_jump: np.ndarray
    boundary_score: np.ndarray
    component_sizes: list[int]
    interface_edge: np.ndarray


def canonical_pair_unique(pairs: np.ndarray, n_local: int) -> np.ndarray:
    if pairs.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    pairs = np.asarray(pairs, dtype=np.int64)
    lo = np.minimum(pairs[:, 0], pairs[:, 1])
    hi = np.maximum(pairs[:, 0], pairs[:, 1])
    keep = lo != hi
    keys = lo[keep] * np.int64(n_local) + hi[keep]
    keys = np.unique(keys)
    return np.column_stack([keys // n_local, keys % n_local]).astype(np.int64, copy=False)


def section_graph(
    xy: np.ndarray,
    distance_cutoff: float,
    knn_k: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Union distance-truncated Delaunay and mutual-kNN edges."""

    n = len(xy)
    if n <= knn_k:
        raise RuntimeError("section too small for requested graph")
    triangulation = Delaunay(xy)
    triangles = triangulation.simplices
    delaunay_pairs = np.concatenate(
        [triangles[:, [0, 1]], triangles[:, [0, 2]], triangles[:, [1, 2]]], axis=0
    )
    delaunay_pairs = canonical_pair_unique(delaunay_pairs, n)
    delaunay_distance = np.linalg.norm(
        xy[delaunay_pairs[:, 0]] - xy[delaunay_pairs[:, 1]], axis=1
    )
    delaunay_pairs = delaunay_pairs[delaunay_distance <= distance_cutoff]

    distance, neighbour = cKDTree(xy).query(xy, k=knn_k + 1, workers=-1)
    source = np.repeat(np.arange(n, dtype=np.int64), knn_k)
    target = neighbour[:, 1:].reshape(-1).astype(np.int64, copy=False)
    directed_distance = distance[:, 1:].reshape(-1)
    valid = (source != target) & np.isfinite(directed_distance) & (
        directed_distance <= distance_cutoff
    )
    lo = np.minimum(source[valid], target[valid])
    hi = np.maximum(source[valid], target[valid])
    directed_keys = lo * np.int64(n) + hi
    unique_keys, counts = np.unique(directed_keys, return_counts=True)
    mutual_keys = unique_keys[counts == 2]
    mutual_pairs = np.column_stack([mutual_keys // n, mutual_keys % n]).astype(
        np.int64, copy=False
    )

    edges = canonical_pair_unique(np.concatenate([delaunay_pairs, mutual_pairs], axis=0), n)
    edge_distance = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
    if np.any(edge_distance > distance_cutoff + 1e-10):
        raise RuntimeError("distance cutoff violation in section graph")
    diagnostics = {
        "n_cells": int(n),
        "n_delaunay_edges_after_cutoff": int(len(delaunay_pairs)),
        "n_mutual_knn_edges_after_cutoff": int(len(mutual_pairs)),
        "n_union_edges": int(len(edges)),
    }
    return edges, edge_distance, diagnostics


def build_graph(
    sections: np.ndarray,
    xy: np.ndarray,
    distance_cutoff: float,
    knn_k: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, slice], dict[str, dict[str, int]]]:
    all_edges: list[np.ndarray] = []
    all_distance: list[np.ndarray] = []
    edge_slices: dict[str, slice] = {}
    diagnostics: dict[str, dict[str, int]] = {}
    offset = 0
    for section in ("Rep_1", "Rep_2"):
        global_nodes = np.flatnonzero(sections == section)
        local_edges, distance, diag = section_graph(
            xy[global_nodes], distance_cutoff=distance_cutoff, knn_k=knn_k
        )
        global_edges = global_nodes[local_edges]
        all_edges.append(global_edges)
        all_distance.append(distance)
        edge_slices[section] = slice(offset, offset + len(global_edges))
        diagnostics[section] = diag
        offset += len(global_edges)
    edges = np.concatenate(all_edges, axis=0).astype(np.int64, copy=False)
    distance = np.concatenate(all_distance).astype(np.float64, copy=False)
    if np.any(sections[edges[:, 0]] != sections[edges[:, 1]]):
        raise RuntimeError("cross-section edge detected")
    return edges, distance, edge_slices, diagnostics


def adjacency_from_edges(edges: np.ndarray, n: int) -> sparse.csr_matrix:
    row = np.concatenate([edges[:, 0], edges[:, 1]])
    col = np.concatenate([edges[:, 1], edges[:, 0]])
    return sparse.csr_matrix(
        (np.ones(len(row), dtype=np.int8), (row, col)), shape=(n, n)
    )


def robust_standardize_s(values: np.ndarray, sections: np.ndarray) -> np.ndarray:
    result = np.empty(values.shape, dtype=np.float32)
    for section in ("Rep_1", "Rep_2"):
        mask = sections == section
        part = np.asarray(values[mask], dtype=np.float32)
        median = np.median(part, axis=0)
        mad_scale = np.float32(1.4826) * np.median(np.abs(part - median), axis=0)
        std = np.std(part, axis=0)
        scale = np.where(mad_scale > 1e-8, mad_scale, np.where(std > 1e-8, std, 1.0))
        result[mask] = (part - median) / scale
    if not np.isfinite(result).all():
        raise RuntimeError("non-finite robust-standardized s")
    return result


def edge_rank_from_s(
    s_standardized: np.ndarray,
    edges: np.ndarray,
    edge_slices: dict[str, slice],
    chunk_size: int,
) -> np.ndarray:
    dimensions = s_standardized.shape[1]
    distance = np.empty(len(edges), dtype=np.float32)
    for start in range(0, len(edges), chunk_size):
        stop = min(start + chunk_size, len(edges))
        chunk = edges[start:stop]
        delta = s_standardized[chunk[:, 0]] - s_standardized[chunk[:, 1]]
        distance[start:stop] = np.sqrt(
            np.sum(delta * delta, axis=1, dtype=np.float32) / np.float32(dimensions)
        )
    ranks = np.empty(len(edges), dtype=np.float32)
    for section in ("Rep_1", "Rep_2"):
        edge_slice = edge_slices[section]
        section_distance = distance[edge_slice]
        ranks[edge_slice] = (
            rankdata(section_distance, method="average") / len(section_distance)
        ).astype(np.float32)
    return ranks


def top_two_incident_mean(edge_values: np.ndarray, edges: np.ndarray, n: int) -> np.ndarray:
    nodes = np.concatenate([edges[:, 0], edges[:, 1]])
    values = np.concatenate([edge_values, edge_values])
    order = np.lexsort((values, nodes))
    sorted_nodes = nodes[order]
    sorted_values = values[order]
    counts = np.bincount(sorted_nodes, minlength=n)
    ends = np.cumsum(counts)
    result = np.zeros(n, dtype=np.float32)
    present = counts > 0
    result[present] = sorted_values[ends[present] - 1]
    two = counts >= 2
    result[two] = np.float32(0.5) * (
        sorted_values[ends[two] - 1] + sorted_values[ends[two] - 2]
    )
    return result


def component_roster(mask: np.ndarray, adjacency: sparse.csr_matrix) -> list[np.ndarray]:
    nodes = np.flatnonzero(mask)
    if len(nodes) == 0:
        return []
    n_components, labels = connected_components(
        adjacency[nodes][:, nodes], directed=False, return_labels=True
    )
    return [nodes[labels == label] for label in range(n_components)]


def retain_supported_domain(
    initial: np.ndarray,
    p0: np.ndarray,
    adjacency: sparse.csr_matrix,
) -> tuple[np.ndarray, list[int]]:
    retained = np.zeros(len(initial), dtype=bool)
    sizes: list[int] = []
    for nodes in component_roster(initial, adjacency):
        if len(nodes) >= 20 or int(np.sum(p0[nodes] >= 0.95)) >= 5:
            retained[nodes] = True
            sizes.append(int(len(nodes)))
    if not retained.any() or retained.all():
        raise RuntimeError("degenerate supported tumour domain")
    return retained, sorted(sizes, reverse=True)


def weighted_anchored_updates(
    p0: np.ndarray,
    edges: np.ndarray,
    weights: np.ndarray,
    n_iterations: int = 5,
) -> np.ndarray:
    left, right = edges[:, 0], edges[:, 1]
    denominator = np.bincount(
        np.concatenate([left, right]),
        weights=np.concatenate([weights, weights]),
        minlength=len(p0),
    )
    q = np.asarray(p0, dtype=np.float64).copy()
    for _ in range(n_iterations):
        numerator = np.bincount(
            np.concatenate([left, right]),
            weights=np.concatenate([weights * q[right], weights * q[left]]),
            minlength=len(p0),
        )
        neighbour_mean = np.divide(
            numerator,
            denominator,
            out=q.copy(),
            where=denominator > 0,
        )
        q = 0.8 * p0 + 0.2 * neighbour_mean
    return q.astype(np.float32)


def structured_decode(
    p0: np.ndarray,
    edge_s_rank: np.ndarray | None,
    edges: np.ndarray,
    edge_distance: np.ndarray,
    adjacency: sparse.csr_matrix,
    distance_scale: float,
) -> DecodeResult:
    spatial_weight = np.exp(-np.square(edge_distance / distance_scale))
    if edge_s_rank is None:
        weight = spatial_weight
        node_transition = np.ones(len(p0), dtype=np.float32)
    else:
        weight = spatial_weight * np.exp(-2.0 * np.square(edge_s_rank))
        node_transition = top_two_incident_mean(edge_s_rank, edges, len(p0))
    q = weighted_anchored_updates(p0, edges, weight)
    domain, component_sizes = retain_supported_domain(q >= 0.5, p0, adjacency)
    crossing = domain[edges[:, 0]] != domain[edges[:, 1]]
    interface_edges = edges[crossing]
    if len(interface_edges) == 0:
        raise RuntimeError("decoder produced no tumour-domain crossing edge")
    interface_endpoint = np.zeros(len(p0), dtype=bool)
    interface_endpoint[np.unique(interface_edges)] = True

    ambiguity = np.clip(4.0 * q * (1.0 - q), 0.0, 1.0)
    if edge_s_rank is None:
        endpoint_preference = np.sqrt(ambiguity)
    else:
        endpoint_preference = np.sqrt(ambiguity * np.clip(node_transition, 0.0, 1.0))
    left = interface_edges[:, 0]
    right = interface_edges[:, 1]
    choose_left = endpoint_preference[left] > endpoint_preference[right]
    exact_tie = endpoint_preference[left] == endpoint_preference[right]
    choose_left |= exact_tie & (left < right)
    chosen = np.where(choose_left, left, right)
    boundary = np.zeros(len(p0), dtype=bool)
    boundary[chosen] = True

    edge_jump = np.abs(q[edges[:, 0]] - q[edges[:, 1]])
    side_jump = np.zeros(len(p0), dtype=np.float32)
    np.maximum.at(side_jump, edges[:, 0], edge_jump)
    np.maximum.at(side_jump, edges[:, 1], edge_jump)
    raw_score = np.cbrt(
        ambiguity
        * np.clip(node_transition, 0.0, 1.0)
        * np.clip(side_jump, 0.0, 1.0)
    )
    support = np.zeros(len(p0), dtype=np.float32)
    support[interface_endpoint] = 1.0
    one_hop = np.asarray(adjacency @ interface_endpoint.astype(np.int8)).ravel() > 0
    support[one_hop & ~interface_endpoint] = 0.35
    boundary_score = raw_score * support
    maximum = float(np.max(boundary_score))
    if maximum <= 0:
        raise RuntimeError("decoder produced a zero continuous boundary score")
    boundary_score = (boundary_score / maximum).astype(np.float32)

    hard = np.full(len(p0), "nMal", dtype="U4")
    hard[domain] = "Mal"
    hard[boundary] = "Bdy"
    direct = ((hard[edges[:, 0]] == "Mal") & (hard[edges[:, 1]] == "nMal")) | (
        (hard[edges[:, 0]] == "nMal") & (hard[edges[:, 1]] == "Mal")
    )
    if np.any(direct):
        raise RuntimeError("structured partition contains a direct Mal--nMal edge")
    if not np.all(boundary[interface_edges[:, 0]] | boundary[interface_edges[:, 1]]):
        raise RuntimeError("at least one interface edge lacks a selected boundary endpoint")
    return DecodeResult(
        q=q,
        domain=domain,
        hard=hard,
        boundary=boundary,
        interface_endpoint=interface_endpoint,
        node_transition=node_transition,
        side_jump=side_jump,
        boundary_score=boundary_score,
        component_sizes=component_sizes,
        interface_edge=crossing,
    )
