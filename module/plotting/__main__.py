"""Recreate the study figures from the data distributed with this repository."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
COMMANDS = {
    "benchmark": "benchmark_plot.benchmark",
    "spatial": "analysis.spatial",
    "xenium": "analysis.xenium_panels",
    "molecular": "analysis.molecular",
    "crc": "analysis.crc_panels",
}
GROUPS = {
    "benchmark": ["Figure2.pdf", *(f"FigureS{i}.pdf" for i in range(1, 6))],
    "spatial": ["Figure3.pdf", *(f"FigureS{i}.pdf" for i in range(6, 19))],
    "xenium": ["Figure4.pdf", "FigureS19.pdf", "FigureS20.pdf", "FigureS21.pdf"],
    "molecular": ["Figure5.pdf", "FigureS22.pdf"],
    "crc": ["Figure6.pdf", "FigureS23.pdf", "TableS1.csv"],
}


def draw(group, output):
    subprocess.run([sys.executable, "-m", COMMANDS[group], "--output", str(output)],
                   cwd=ROOT, env=dict(os.environ, MPLBACKEND="Agg"), check=True)
    for name in GROUPS[group]:
        path = output / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"No output for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", choices=GROUPS, nargs="+", default=list(GROUPS))
    args = parser.parse_args()
    target = args.output.resolve()
    if target == ROOT or target in ROOT.parents or any(
        target == ROOT / d or ROOT / d in target.parents
        for d in ("model", "module", "analysis", "benchmarking", "benchmark_plot", "benchmark_metrics")
    ):
        parser.error("Choose a separate results directory.")
    with TemporaryDirectory() as temporary:
        for group in dict.fromkeys(args.group):
            print("Rendering", group, flush=True)
            draw(group, Path(temporary))
        shutil.copytree(temporary, target, dirs_exist_ok=True)
    print("Saved", target)


if __name__ == "__main__":
    main()
