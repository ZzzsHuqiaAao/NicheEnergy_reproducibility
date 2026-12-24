"""Copy archived comparator sources into a NEW, independent workspace.

Resolve paths and verify study inputs before copying. No training is performed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--env-root', type=Path, required=True)
    parser.add_argument('--external-root', type=Path)
    parser.add_argument('--data-root', type=Path, help='Optionally copy the seven verified study inputs into historical paths')
    args = parser.parse_args()
    source = Path(__file__).resolve().parent / 'historical_sources'
    package = source.parents[3]
    workspace = args.workspace.resolve()
    if workspace == package or package in workspace.parents:
        raise ValueError('Use a separate workspace outside the code release.')
    if workspace.exists():
        raise FileExistsError('Choose a new workspace; existing paths are preserved.')
    rules = {'@WORKSPACE@': str(workspace), '@ENV_ROOT@': str(args.env_root.resolve()),
             '@USER_ROOT@': str((args.external_root or workspace/'external_assets').resolve())}
    if any(any(c in p for c in '\'"\\\n\r') for p in rules.values()):
        raise ValueError('Workspace paths must not contain quotes, backslashes or newlines.')
    copies = []
    if args.data_root:
        if not __package__:
            import sys
            sys.path.insert(0, str(package))
        from model.benchmarking.data.inputs import verified_input
        inputs = json.loads((package/'model/benchmarking/data/benchmark_inputs.json').read_text())
        for info in inputs['datasets'].values():
            for item in info['inputs']:
                if item['role'] != 'source':
                    continue
                src = args.data_root / item['relative_path']
                actual = verified_input(src, item)
                if actual['sha256'] != item['sha256']:
                    # The CRC drivers also check the file hash at run time.
                    rules[item['sha256']] = actual['sha256']
                copies.append((src, workspace / item['workspace_target']))
    pending = []
    manifest = json.loads((source.parent/'source_manifest.json').read_text())
    for row in manifest['files']:
        p = source / row['source']
        if hashlib.sha256(p.read_bytes()).hexdigest() != row['packaged_sha256']:
            raise ValueError('Archived source changed: ' + row['source'])
        content = p.read_text()
        for old, new in rules.items():
            content = content.replace(old, new)
        pending.append((workspace / row['source'], content))
    for dest, content in pending:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content)
    for src, dest in copies:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    (workspace/'MATERIALIZATION.json').write_text(json.dumps({
        'source_files': len(pending), 'input_files': len(copies),
        'training_executed': False, 'scientific_receipts_modified': False,
        'scope': 'Historical sources relocated; method environments and additional frozen assets remain necessary.'
    }, indent=2)+'\n')
    print(workspace)


if __name__ == '__main__':
    main()
