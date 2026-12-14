"""Sparse storage adapter for unmodified GraphST Encoder_sparse mathematics.

The package's Slide constructor densifies its neighbourhood readout mask even
though the encoder adjacency is sparse. This adapter keeps both graphs sparse.
It does not alter trainable layers, graph weights, readout, or losses.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.neighbors import NearestNeighbors


def core_blocked_graphs(coords, groups, k=3):
    """Match upstream construct_interaction_KNN separately within each core.

    In particular retain upstream's indices[:, 0] source convention even for
    tied/duplicate coordinates, rather than silently changing its tie handling.
    The directed readout and symmetric convolution adjacency are distinct.
    """
    coords, groups = np.asarray(coords), np.asarray(groups).astype(str)
    if coords.shape != (len(groups), 2) or not np.isfinite(coords).all():
        raise ValueError('finite N by 2 coordinates required')
    sources, targets, sizes = [], [], {}
    nonself_first_neighbor = 0
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        if len(rows) <= k:
            raise ValueError(f'core {group} has insufficient cells for k={k}')
        neighbors = NearestNeighbors(n_neighbors=k + 1).fit(coords[rows])
        _, indices = neighbors.kneighbors(coords[rows])
        nonself_first_neighbor += int(np.sum(indices[:, 0] != np.arange(len(rows))))
        sources.append(rows[np.repeat(indices[:, 0], k)])
        targets.append(rows[indices[:, 1:].ravel()])
        sizes[group] = int(len(rows))
    source, target = np.concatenate(sources), np.concatenate(targets)
    if np.any(groups[source] != groups[target]):
        raise RuntimeError('cross-core edge detected')
    directed = sp.coo_matrix((np.ones(len(source)), (source, target)),
                            shape=(len(groups), len(groups))).tocsr()
    directed.data[:] = 1.0
    symmetric = directed.maximum(directed.T).tocsr()
    readout = (directed + sp.eye(len(groups), format='csr')).tocsr()
    with_self = symmetric + sp.eye(len(groups), format='csr')
    invsqrt = sp.diags(np.power(np.asarray(with_self.sum(1)).ravel(), -0.5))
    normalized = (with_self.dot(invsqrt).transpose().dot(invsqrt)).tocoo()
    metadata = {
        'n_cores': len(sizes), 'core_sizes': sizes, 'k': k,
        'directed_knn_nnz': int(directed.nnz),
        'symmetric_convolution_nnz_without_added_self': int(symmetric.nnz),
        'readout_nnz': int(readout.nnz), 'normalized_adjacency_nnz': int(normalized.nnz),
        'cross_core_edges': 0,
        'upstream_tie_source_not_query_count': nonself_first_neighbor,
        'convolution': 'D^-1/2 (union(K3,K3.T) + I) D^-1/2',
        'readout': 'row_mean((directed K3 + I) @ ReLU(hidden)), followed by L2 normalization',
        'tie_policy': 'exact upstream indices[:,0] source convention',
    }
    return normalized, readout, metadata


def torch_sparse(matrix, device='cpu', dtype=torch.float32):
    coo = matrix.tocoo()
    indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
    values = torch.from_numpy(coo.data).to(dtype=dtype)
    return torch.sparse_coo_tensor(indices, values, coo.shape).coalesce().to(device)


class SparseAvgReadout(nn.Module):
    """Exactly AvgReadout, with sparse matrix multiplication and row sums."""
    def forward(self, emb, mask=None):
        if mask is None or mask.layout != torch.sparse_coo:
            raise ValueError('sparse COO readout mask required')
        vsum = torch.sparse.mm(mask, emb)
        row_sum = torch.sparse.sum(mask, dim=1).to_dense().unsqueeze(1)
        if torch.any(row_sum <= 0):
            raise ValueError('GraphST self-loop mask must have positive row sums')
        return F.normalize(vsum / row_sum, p=2, dim=1)


def graphst_objective(outputs, features, labels, alpha=10., beta=1.):
    _, reconstruction, logits, shuffled_logits = outputs
    reconstruction_loss = F.mse_loss(features, reconstruction)
    contrastive1 = F.binary_cross_entropy_with_logits(logits, labels)
    contrastive2 = F.binary_cross_entropy_with_logits(shuffled_logits, labels)
    return alpha * reconstruction_loss + beta * (contrastive1 + contrastive2), (
        reconstruction_loss, contrastive1, contrastive2)
