"""Isolated correction for PyG's sorted-batch spatial graph contract.

Only graph construction is sorted; processed expressions, patient MNN and model
row order are unchanged. This is not a per-core model-fitting implementation.
"""
from __future__ import annotations

import hashlib
import numpy as np
import torch


def array_sha(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
    digest.update(value.view(np.uint8))
    return digest.hexdigest()


def audit_core_graph(edge_index, core_codes, expected_k=20):
    edge = edge_index.detach().cpu().numpy()
    codes = np.asarray(core_codes)
    if edge.ndim != 2 or edge.shape[0] != 2 or edge.dtype.kind not in 'iu':
        raise ValueError('Expected integer PyG edge_index (2,E)')
    if not edge.size or edge.min() < 0 or edge.max() >= len(codes):
        raise ValueError('Invalid graph endpoints')
    cross = int(np.count_nonzero(codes[edge[0]] != codes[edge[1]]))
    self_edges = int(np.count_nonzero(edge[0] == edge[1]))
    indegree = np.bincount(edge[1], minlength=len(codes))
    if cross or self_edges or not np.all(indegree == expected_k):
        raise ValueError(f'Invalid core KNN: cross={cross}, self={self_edges}, incoming={indegree.min()}..{indegree.max()}')
    return dict(n_nodes=len(codes), n_edges=edge.shape[1], n_cores=len(np.unique(codes)),
                cross_core_edges=cross, self_edges=self_edges,
                incoming_degree_min=int(indegree.min()), incoming_degree_max=int(indegree.max()),
                edge_index_array_sha256=array_sha(edge))


def build_core_graph(coords, core_codes, graph_config, build_graph):
    """Call the original builder on stably core-sorted rows, then map back."""
    coords, codes = np.asarray(coords), np.asarray(core_codes)
    cfg = dict(graph_config)
    if cfg.get('mode') != 'knn' or int(cfg.get('k', -1)) != 20:
        raise ValueError(f'Frozen DECIPHER graph contract drift: {cfg}')
    if cfg.get('self_loop', False) or cfg.get('undirected', False):
        raise ValueError('The frozen graph has no self-loops and is directed')
    if coords.shape[0] != len(codes) or not np.isfinite(coords).all():
        raise ValueError('Coordinates or core codes invalid')
    _, dense_codes = np.unique(codes, return_inverse=True)
    if np.bincount(dense_codes).min() <= cfg['k']:
        raise ValueError('A core has too few cells for KNN20')
    order = np.argsort(dense_codes, kind='stable')
    sorted_codes = dense_codes[order]
    assert np.all(sorted_codes[1:] >= sorted_codes[:-1])
    local = build_graph(np.ascontiguousarray(coords[order]), batch=sorted_codes, **cfg)
    index = torch.from_numpy(order.astype(np.int64)).to(local.device)
    mapped = index[local.long()]
    audit = audit_core_graph(mapped, dense_codes, cfg['k'])
    audit.update(input_core_codes_sorted=bool(np.all(dense_codes[1:] >= dense_codes[:-1])),
                 input_code_descents=int(np.sum(dense_codes[1:] < dense_codes[:-1])),
                 graph_sort_permutation_sha256=array_sha(order),
                 implementation='stable core sort before original PyG build_graph, then map endpoints back')
    return mapped, audit


def guarded_fit(model):
    """Check the actual graph passed into DECIPHER spatial_emb, without changing it."""
    import decipher.cls as cls
    cores = np.asarray(model.meta['graph_batch'].astype(str))
    expected = audit_core_graph(model.edge_index, cores)
    original = cls.spatial_emb
    seen = []

    def checked(x, spatial_edge, config, mnn_dataset=None, pretrained_model=None, batch=None, **kwargs):
        check = audit_core_graph(spatial_edge, cores)
        if check['edge_index_array_sha256'] != expected['edge_index_array_sha256']:
            raise RuntimeError('The graph changed between preflight and spatial training')
        if not np.array_equal(np.asarray(batch), np.asarray(model.batch)):
            raise RuntimeError('Patient MNN/batch codes changed')
        if not config.ignore_batch and model.batch is not None and mnn_dataset is None:
            raise RuntimeError('Patient MNN was lost')
        seen.append(check)
        return original(x, spatial_edge, config, mnn_dataset, pretrained_model, batch, **kwargs)

    cls.spatial_emb = checked
    try:
        model.fit_omics()
    finally:
        cls.spatial_emb = original
    if len(seen) != 1:
        raise RuntimeError(f'Expected one joint spatial training call, observed {len(seen)}')
    return seen[0]
