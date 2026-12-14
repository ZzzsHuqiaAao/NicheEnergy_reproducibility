"""Small, dependency-free provenance helpers shared by benchmark entry points."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]
BENCHMARKING = PACKAGE / 'model' / 'benchmarking'
SOURCE_DATA = PACKAGE / 'module' / 'metrics' / 'source_data'
DATASETS = ('MTG', 'STG', 'WB', 'CosMx', 'CRC')

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def record(path, relative_to=None):
    path = Path(path).resolve()
    stored = str(path.relative_to(Path(relative_to).resolve())) if relative_to is not None else str(path)
    return {'path': stored, 'sha256': sha(path), 'bytes': path.stat().st_size}

def names_sha(names):
    """Canonical CRC identity digest: length-prefixed UTF-8, preserving order."""
    digest = hashlib.sha256()
    for value in names:
        encoded = str(value).encode('utf-8')
        digest.update(len(encoded).to_bytes(8, 'little'))
        digest.update(encoded)
    return digest.hexdigest()

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')

def config(dataset):
    return read(BENCHMARKING / 'configs' / (dataset + '.json'))

def seeds(value):
    result = list(range(int(value.split('-')[0]), int(value.split('-')[1]) + 1)) if '-' in value else [int(x) for x in value.split(',')]
    if not result or len(set(result)) != len(result) or any(x not in range(10) for x in result):
        raise ValueError('Seeds must be unique integers from 0 through 9')
    return result

def verify_receipt(path):
    receipt = read(path)
    if receipt['status'] != 'COMPLETE':
        raise ValueError('Receipt is not complete: ' + str(path))
    for item in receipt['outputs']:
        target = Path(item['path'])
        if not target.is_absolute(): target = Path(path).parent / target
        if sha(target) != item['sha256']:
            raise ValueError('Changed output: ' + item['path'])
    return receipt
