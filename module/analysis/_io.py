"""Strict row-alignment and input receipts for analysis commands."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def embeddings(path, obs_names, key='s'):
    """Require explicit cell IDs: unlabeled .npy arrays are never guessed."""
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive['obs_names'].astype(str), np.asarray(obs_names).astype(str)):
            raise ValueError(f'Cell identifiers or row order differ: {path}')
        values = archive[key]
        if values.ndim != 2 or len(values) != len(obs_names) or not np.isfinite(values).all():
            raise ValueError(f'Invalid {key} representation: {path}')
        return values


def receipt(output, inputs, **details):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    payload = dict(inputs=[dict(name=Path(p).name, sha256=sha256(p), bytes=Path(p).stat().st_size) for p in inputs], **details)
    (output/'receipt.json').write_text(json.dumps(payload, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))+'\n')


def aligned_metadata(path, obs_names):
    frame = pd.read_csv(path, dtype={'cell_id': str})
    if not frame.cell_id.is_unique or not np.array_equal(frame.cell_id.to_numpy(), np.asarray(obs_names).astype(str)):
        raise ValueError('Metadata cell_id must match the complete input row order exactly.')
    return frame
