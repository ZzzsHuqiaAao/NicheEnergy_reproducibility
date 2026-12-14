"""Inspect or launch one preserved comparator driver in a materialized workspace.

Default is a command preview. Use --execute only after supplying the documented
method environment, dataset inputs and any required frozen manifests/assets.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--script', help='Exact relative path from --list')
    parser.add_argument('--python', default=sys.executable, help='Interpreter in the method-specific environment')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('driver_arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    rows = json.loads((Path(__file__).parent/'source_manifest.json').read_text())['files']
    choices = sorted(r['source'] for r in rows if r['source'].endswith('.py')
                     and ('run' in Path(r['source']).stem or 'benchmarking/' in r['source']))
    if args.list:
        print('\n'.join(choices))
        return
    if args.script not in choices or args.workspace is None:
        parser.error('Supply --workspace and an exact --script from --list.')
    workspace = args.workspace.resolve()
    if not (workspace/'MATERIALIZATION.json').is_file():
        raise ValueError('First run model.benchmarking.comparators.materialize.')
    script = workspace / args.script
    extra = args.driver_arguments
    if extra and extra[0] == '--':
        extra = extra[1:]
    command = [args.python, str(script), *extra]
    print(shlex.join(command), flush=True)
    if args.execute:
        subprocess.run(command, cwd=script.parent, check=True)


if __name__ == '__main__':
    main()
