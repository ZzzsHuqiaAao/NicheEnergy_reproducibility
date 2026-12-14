from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmark_definitions import RUNNER_PROTOCOL_VERSION


PROJECT = Path("@WORKSPACE@")
REPRO = PROJECT / "SIMVI_reproducibility"
SCRIPT_ROOT = REPRO / "benchmarking/crc_codex_all_cores_20260914"
RESULT_ROOT = REPRO / "Benchmarking_results/CRC_CODEX_all_cores_20260914"
RAW_H5AD = REPRO / "datasets/crc_codex/CRC_codex_sif_input.h5ad"
OLD_H5AD = (
    REPRO
    / "datasets/crc_codex/CRC_codex_sif_input_valid_niche_selected3spots_18_36A_4_8B_9_17B.h5ad"
)
DATA_H5AD = RESULT_ROOT / "input/CRC_codex_valid_niche_all_140_cores.h5ad"
EMB_DIR = RESULT_ROOT / "embeddings"
TIMING_DIR = RESULT_ROOT / "timing"
LOG_DIR = RESULT_ROOT / "logs"
METRIC_DIR = RESULT_ROOT / "metrics"
FIG_DIR = RESULT_ROOT / "figures"
MANIFEST_DIR = RESULT_ROOT / "manifests"


def ensure_dirs() -> None:
    for path in (
        DATA_H5AD.parent,
        EMB_DIR,
        TIMING_DIR,
        LOG_DIR,
        METRIC_DIR,
        FIG_DIR,
        MANIFEST_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
    digest.update(value.view(np.uint8))
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def atomic_save_npy(path: Path, value: np.ndarray) -> None:
    """Write an array without ever exposing a partially written final path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.save(handle, value, allow_pickle=False)
    os.replace(temporary, path)


def receipt_outputs_complete(
    receipt_path: Path,
    *,
    method: str,
    seed: int,
    outputs: list[tuple[Path, tuple[int, int]]],
    required_top_level: dict[str, Any] | None = None,
    required_parameters: dict[str, Any] | None = None,
    expected_input_sha256: str | None = None,
) -> bool:
    """Return True only for a fully validated, provenance-matched run.

    This is intentionally stricter than an existence check: the receipt must be
    complete, correspond to the current frozen input, declare every output, and
    contain hashes that match finite float32 arrays of the expected shapes.
    """
    if not receipt_path.is_file() or any(not path.is_file() for path, _ in outputs):
        return False
    try:
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("status") != "complete":
            return False
        if receipt.get("method") != method or receipt.get("seed") != seed:
            return False
        if receipt.get("runner_protocol_version") != RUNNER_PROTOCOL_VERSION:
            return False
        if method in {"Harmony", "scVI", "CellCharter", "SIMVI", "NicheEnergy"} and not isinstance(
            receipt.get("shared_setup_snapshot"), dict
        ):
            return False
        if required_top_level and any(receipt.get(key) != value for key, value in required_top_level.items()):
            return False
        parameters = receipt.get("parameters", {})
        if required_parameters is not None and parameters != required_parameters:
            return False
        if not DATA_H5AD.is_file():
            return False
        current_input_sha256 = expected_input_sha256 or sha256_file(DATA_H5AD)
        if receipt.get("input_h5ad_sha256") != current_input_sha256:
            return False
        declared = {
            item.get("path"): item
            for item in receipt.get("outputs", [])
            if isinstance(item, dict) and isinstance(item.get("path"), str)
        }
        for path, expected_shape in outputs:
            value = np.load(path, mmap_mode="r", allow_pickle=False)
            if value.shape != expected_shape or value.dtype != np.float32:
                return False
            if not np.isfinite(value).all():
                return False
            item = declared.get(str(path))
            if item is None or item.get("sha256") != sha256_file(path):
                return False
        return True
    except Exception:
        return False


def parse_seed_range(value: str) -> range:
    if "-" in value:
        lo, hi = (int(item) for item in value.split("-", 1))
    else:
        lo = hi = int(value)
    if lo < 0 or hi < lo:
        raise ValueError(f"invalid seed range: {value}")
    return range(lo, hi + 1)


def package_versions(names: list[str]) -> dict[str, str | None]:
    from importlib import metadata

    result: dict[str, str | None] = {}
    for name in names:
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def gpu_snapshot() -> list[dict[str, Any]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.check_output(command, text=True, timeout=15)
    except Exception as error:
        return [{"error": repr(error)}]
    keys = [
        "index",
        "name",
        "uuid",
        "memory_total_mib",
        "memory_used_mib",
        "memory_free_mib",
        "utilization_percent",
        "temperature_c",
    ]
    rows = []
    for line in output.splitlines():
        values = [item.strip() for item in line.split(",")]
        rows.append(dict(zip(keys, values)))
    return rows


def gpu_compute_snapshot() -> list[dict[str, Any]]:
    """Record active CUDA processes so runtime contention remains auditable."""
    command = [
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.check_output(command, text=True, timeout=15)
    except Exception as error:
        return [{"error": repr(error)}]
    rows = []
    for line in output.splitlines():
        if not line.strip():
            continue
        values = [item.strip() for item in line.split(",", 3)]
        if len(values) == 4:
            rows.append(
                dict(
                    zip(
                        ("gpu_uuid", "pid", "used_memory_mib", "process_name"),
                        values,
                    )
                )
            )
    return rows


def base_receipt(method: str, seed: int | None, argv: list[str]) -> dict[str, Any]:
    return {
        "status": "running",
        "method": method,
        "seed": seed,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": argv,
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "pid": os.getpid(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_start": gpu_snapshot(),
        "gpu_compute_processes_start": gpu_compute_snapshot(),
        "runner_protocol_version": RUNNER_PROTOCOL_VERSION,
        "input_h5ad": str(DATA_H5AD),
        "input_h5ad_sha256": sha256_file(DATA_H5AD) if DATA_H5AD.is_file() else None,
        "phases_seconds": {},
    }


def finish_receipt(
    receipt: dict[str, Any],
    path: Path,
    started: float,
    outputs: list[Path],
    error: BaseException | None = None,
    torch_module: Any | None = None,
) -> None:
    receipt["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    receipt["total_seconds"] = time.perf_counter() - started
    receipt["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    receipt["gpu_end"] = gpu_snapshot()
    receipt["gpu_compute_processes_end"] = gpu_compute_snapshot()
    if torch_module is not None and getattr(torch_module.cuda, "is_available", lambda: False)():
        try:
            receipt["torch_peak_allocated_mib"] = torch_module.cuda.max_memory_allocated() / 2**20
            receipt["torch_peak_reserved_mib"] = torch_module.cuda.max_memory_reserved() / 2**20
        except Exception as gpu_error:
            receipt["torch_peak_error"] = repr(gpu_error)
    receipt["outputs"] = []
    for output in outputs:
        item = {"path": str(output), "exists": output.is_file()}
        if output.is_file():
            item.update(size=output.stat().st_size, sha256=sha256_file(output))
        receipt["outputs"].append(item)
    if error is None:
        receipt["status"] = "complete"
    else:
        receipt["status"] = "failed"
        receipt["error"] = repr(error)
    atomic_json(path, receipt)


class Phase:
    def __init__(self, receipt: dict[str, Any], name: str):
        self.receipt = receipt
        self.name = name
        self.started = 0.0

    def __enter__(self):
        self.started = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.receipt["phases_seconds"][self.name] = time.perf_counter() - self.started


def validate_embedding(array: np.ndarray, n_obs: int, label: str) -> np.ndarray:
    value = np.asarray(array, dtype=np.float32)
    if value.ndim != 2 or value.shape[0] != n_obs:
        raise ValueError(f"{label}: invalid shape {value.shape}; expected first dimension {n_obs}")
    if not np.isfinite(value).all():
        raise ValueError(f"{label}: non-finite values")
    return value


ensure_dirs()
