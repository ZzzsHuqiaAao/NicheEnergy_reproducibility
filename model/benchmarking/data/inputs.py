"""Verify downloads by file hash and rebuilt H5ADs by ordered data values."""
import hashlib
from model.benchmarking.common import BENCHMARKING, names_sha, read, record, sha


def check_source(path):
    checksums = read(BENCHMARKING / 'data/source_checksums.json')
    if sha(path) != checksums[path.name]:
        raise ValueError(f'Public input checksum differs: {path}')
    return path


def content_sha256(path):
    import anndata as ad
    import numpy as np
    from scipy.sparse import issparse

    data = ad.read_h5ad(path)
    digest = hashlib.sha256()

    def labels(values):
        digest.update(names_sha(values).encode())

    def matrix(x):
        labels(x.shape)
        for start in range(0, x.shape[0], 2048):
            block = x[start:start + 2048]
            if issparse(block):
                block = block.toarray()
            digest.update(np.ascontiguousarray(block, dtype='<f8'))

    for frame in (data.obs, data.var):
        labels(frame.index)
        labels(sorted(frame))
        for key in sorted(frame):
            labels(frame[key])
    matrix(data.X)
    matrix(data.obsm['spatial'])
    labels(sorted(data.layers))
    for key in sorted(data.layers):
        matrix(data.layers[key])
    return digest.hexdigest()


def verified_input(path, item):
    info = record(path)
    if info['sha256'] != item['sha256']:
        if 'content_sha256' not in item or content_sha256(path) != item['content_sha256']:
            raise ValueError(f'Study input differs from manuscript: {path}')
        info['content_sha256'] = item['content_sha256']
    return info
