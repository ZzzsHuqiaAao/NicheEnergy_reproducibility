"""Download and verify the public wheels used by the native CRC CellCharter driver."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.parse import urlparse
from urllib.request import urlopen


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_assets(workspace, verify_only=False):
    workspace = Path(workspace).resolve()
    if not (workspace / "MATERIALIZATION.json").is_file():
        raise ValueError("First run model.benchmarking.comparators.materialize.")
    manifest = json.loads(Path(__file__).with_name("cellcharter_assets.json").read_text())
    verified = []
    for item in manifest["files"]:
        destination = (workspace / item["path"]).resolve()
        if workspace not in destination.parents:
            raise ValueError("Asset destination must remain inside the workspace.")
        if not destination.exists():
            if verify_only:
                raise FileNotFoundError(destination)
            url = urlparse(item["url"])
            if url.scheme != "https" or url.hostname != "files.pythonhosted.org":
                raise ValueError("Only public PyPI file downloads are supported.")
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                    with urlopen(item["url"], timeout=60) as response:
                        for block in iter(lambda: response.read(1024 * 1024), b""):
                            stream.write(block)
                if sha256(temporary) != item["sha256"]:
                    raise ValueError("Downloaded wheel hash mismatch: " + item["filename"])
                temporary.replace(destination)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        if sha256(destination) != item["sha256"]:
            raise ValueError("Existing wheel hash mismatch: " + str(destination))
        verified.append({"path": item["path"], "sha256": item["sha256"]})
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps({"verified": fetch_assets(args.workspace, args.verify_only)}, indent=2))


if __name__ == "__main__":
    main()
