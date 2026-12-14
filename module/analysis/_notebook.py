"""Shared external input paths and command runner for analysis notebooks."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "module" / "analysis" / "source_data"
DATA = Path(os.environ.get("NICHEENERGY_BIOLOGY_DATA", ROOT.parent / "data" / "biology")).expanduser().resolve()
OUTPUT = Path(os.environ.get("NICHEENERGY_BIOLOGY_OUTPUT", ROOT.parent / "results" / "biology")).expanduser().resolve()


def require_inputs(*paths):
    """Validate explicit input paths before starting an analysis."""
    missing = [str(Path(p)) for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError("Missing analysis inputs: " + ", ".join(missing) + ". Set NICHEENERGY_BIOLOGY_DATA to the directory containing the dataset folders.")
    return paths


def run(module, *arguments):
    """Run one analysis with the current notebook Python environment."""
    command = [sys.executable, "-m", "module.analysis." + module, *map(str, arguments)]
    subprocess.run(command, cwd=ROOT, check=True)
