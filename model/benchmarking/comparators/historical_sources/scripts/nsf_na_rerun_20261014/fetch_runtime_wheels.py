"""Fetch pinned public wheels with bounded parallel ranges and PyPI SHA256 QA.

Reuse only the exact already-downloaded wheel prefix. No packages are installed
by this helper; all artifacts stay inside the scoped runtime-wheel directory.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import time
import urllib.request

ROOT = Path('@WORKSPACE@')
OUT = ROOT / 'results/nsf_na_rerun_20261014'
DEST = OUT / 'environment_wheels'
DEST.mkdir(parents=True, exist_ok=True)
spec = json.loads((OUT / 'protocol/env-spec.json').read_text())

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()

records = []
for package in spec['pip_phases'][0]:
    name, version = package.split('==')
    with urllib.request.urlopen(f'https://pypi.org/pypi/{name}/{version}/json', timeout=30) as response:
        data = json.load(response)
    choices = [u for u in data['urls'] if 'x86_64.whl' in u['filename']]
    entry = sorted(choices, key=lambda u: 'manylinux2014' in u['filename'], reverse=True)[0]
    destination = DEST / entry['filename']
    expected = entry['digests']['sha256']
    if destination.exists() and destination.stat().st_size == entry['size'] and sha(destination) == expected:
        records.append(entry)
        continue
    candidates = list(Path('/tmp').glob('pip-unpack-*/' + entry['filename']))
    candidates = [p for p in candidates if p.is_file() and p.stat().st_size <= entry['size']]
    partial = destination.with_suffix('.whl.partial')
    # Freeze the available prefix length; its final hash is checked against PyPI.
    offset = 0
    if candidates:
        source = max(candidates, key=lambda p: p.stat().st_size)
        offset = source.stat().st_size
        with source.open('rb') as r, partial.open('wb') as w:
            left = offset
            while left:
                block = r.read(min(left, 4 * 1024 * 1024))
                if not block: raise RuntimeError('Downloaded prefix vanished during reuse')
                w.write(block)
                left -= len(block)
    else:
        partial.touch(exist_ok=False)
    descriptor = os.open(partial, os.O_WRONLY)
    def fetch(interval):
        start, stop = interval
        for attempt in range(3):
            try:
                request = urllib.request.Request(entry['url'], headers={'Range': f'bytes={start}-{stop}'})
                with urllib.request.urlopen(request, timeout=45) as response:
                    assert response.status == 206
                    assert response.headers['Content-Range'] == f"bytes {start}-{stop}/{entry['size']}"
                    pos = start
                    while pos <= stop:
                        block = response.read(min(1024 * 1024, stop - pos + 1))
                        if not block: raise RuntimeError('Incomplete range')
                        count = os.pwrite(descriptor, block, pos)
                        assert count == len(block)
                        pos += count
                return
            except Exception:
                if attempt == 2: raise
                time.sleep(2)
    intervals = [(i, min(i + 8 * 1024 * 1024, entry['size']) - 1)
                 for i in range(offset, entry['size'], 8 * 1024 * 1024)]
    print('FETCH', name, 'reuse_bytes', offset, 'remaining_ranges', len(intervals), flush=True)
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(fetch, intervals))
    finally:
        os.close(descriptor)
    assert partial.stat().st_size == entry['size'] and sha(partial) == expected, 'PyPI wheel hash mismatch'
    os.replace(partial, destination)
    records.append(entry)
    print('VERIFIED', name, destination.stat().st_size, flush=True)
(DEST / 'verified_pypi_wheels.json').write_text(json.dumps(records, indent=2) + '\n')
print('ALL_PINNED_WHEELS_SHA256_VERIFIED', flush=True)
