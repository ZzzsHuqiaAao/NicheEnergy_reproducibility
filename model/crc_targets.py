import numpy as np
import scipy.sparse as sp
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

def require(condition, message):
    if not condition: raise ValueError(message)
def make_target(x, adjacency, hops, n_components=30):
    """No metadata/labels accepted; symmetric diffusion then L2/PCA/single RMS."""
    import numpy as np
    from sklearn.decomposition import PCA
    require(not isinstance(hops, bool) and hops in (0, 1, 2), 'hops must be 0, 1, or 2')
    values = np.array(x, dtype=np.float32, copy=True)
    require(values.ndim == 2 and np.isfinite(values).all(), 'Invalid input values')
    require(adjacency.shape == (len(values), len(values)), 'Graph/input shape mismatch')
    for _ in range(hops):
        values = np.asarray(adjacency @ values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    values = values / np.maximum(norms, np.float32(1e-12))
    pca = PCA(n_components=n_components, random_state=0, whiten=False)
    projected = pca.fit_transform(values).astype(np.float32)
    rms = float(np.sqrt(np.mean(projected.astype(np.float64) ** 2)))
    require(rms > 0 and np.isfinite(rms), 'Degenerate fixed target')
    target = np.ascontiguousarray(projected / rms, dtype=np.float32)
    return target, pca, dict(hops=hops, global_rms=rms, per_column_whitening=False,
        row_l2_floor=1e-12, pca_components=n_components, pca_random_state=0,
        pca_solver=getattr(pca, '_fit_svd_solver', None), labels_used=False,
        explained_variance_ratio=pca.explained_variance_ratio_.tolist(),
        zero_input_norm_rows=int((norms[:, 0] == 0).sum()))
