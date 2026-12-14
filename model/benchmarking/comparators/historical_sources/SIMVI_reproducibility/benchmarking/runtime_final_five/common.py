"""Receipt, timing, GPU-audit and output primitives for runtime runners."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
import threading
import time
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from functools import lru_cache
from typing import Any, Iterable

import numpy as np

from benchmark_definitions import (
    FROZEN_INPUT_MANIFEST,
    PROJECT,
    PROTOCOL_VERSION,
    RESULT_ROOT,
    SCRIPT_ROOT,
    THREADS,
    dataset_spec,
    frozen_parameters,
    output_widths,
    runner_for,
)


IDLE_MAX_UTILIZATION_PERCENT = 10.0
IDLE_MIN_FREE_MIB = 20_480.0
IDLE_CHECKS = 3
IDLE_INTERVAL_SECONDS = 10.0
MONITOR_INTERVAL_SECONDS = 5.0
CPU_IDLE_MAX_UTILIZATION_PERCENT = 10.0
CPU_AFFINITY_ENV = "NICHEENERGY_RUNTIME_CPU_CORES"
FROZEN_INPUT_MANIFEST_SHA_ENV = "NICHEENERGY_RUNTIME_FROZEN_INPUTS_SHA256"
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def ensure_result_dirs() -> None:
    for name in ("embeddings", "receipts", "logs", "manifests", "tables", "figures"):
        (RESULT_ROOT / name).mkdir(parents=True, exist_ok=True)


def set_thread_environment() -> None:
    for variable in THREAD_VARIABLES:
        os.environ[variable] = str(THREADS)


def threadpool_runtime_info() -> list[dict[str, Any]]:
    try:
        from threadpoolctl import threadpool_info

        return threadpool_info()
    except Exception as error:
        return [{"error": repr(error)}]


def configure_torch_threads(torch_module: Any) -> None:
    """Apply and verify the campaign CPU-thread limit inside Torch itself."""
    torch_module.set_num_threads(THREADS)
    try:
        torch_module.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch allows setting this only before inter-op work begins. A fresh
        # runner should not hit this branch; retain the explicit check below.
        pass
    if int(torch_module.get_num_threads()) != THREADS:
        raise RuntimeError(
            f"Torch intra-op thread limit drifted: {torch_module.get_num_threads()} != {THREADS}"
        )
    if int(torch_module.get_num_interop_threads()) > THREADS:
        raise RuntimeError(
            "Torch inter-op thread limit exceeds the pinned-core budget: "
            f"{torch_module.get_num_interop_threads()} > {THREADS}"
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=128)
def cached_sha256_file(path_string: str, size_bytes: int, mtime_ns: int) -> str:
    """Cache immutable-within-process file hashes by path/stat identity."""
    return sha256_file(Path(path_string))


def sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(temporary, path)


def atomic_save_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.save(handle, value, allow_pickle=False)
    os.replace(temporary, path)


def validate_embedding(value: Any, n_obs: int, label: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] != n_obs:
        raise ValueError(f"{label}: shape {array.shape}, expected ({n_obs}, d)")
    if not np.isfinite(array).all():
        raise ValueError(f"{label}: contains non-finite values")
    return array


def parse_seeds(value: str) -> tuple[int, ...]:
    values: set[int] = set()
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            lo, hi = (int(part) for part in token.split("-", 1))
            if lo > hi:
                raise ValueError(f"invalid seed range {token!r}")
            values.update(range(lo, hi + 1))
        else:
            values.add(int(token))
    from benchmark_definitions import SEEDS

    result = tuple(sorted(values))
    if not result or any(seed not in SEEDS for seed in result):
        raise ValueError(f"seeds must be a non-empty subset of {SEEDS}")
    return result


def parse_csv_choices(value: str, allowed: Iterable[str]) -> tuple[str, ...]:
    allowed_tuple = tuple(allowed)
    chosen = tuple(item.strip() for item in value.split(",") if item.strip())
    unknown = set(chosen) - set(allowed_tuple)
    if unknown:
        raise ValueError(f"unknown values {sorted(unknown)}; allowed={allowed_tuple}")
    return chosen


def package_versions(names: Iterable[str]) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for name in names:
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


@lru_cache(maxsize=64)
def package_versions_for_executable(
    executable: str, names: tuple[str, ...]
) -> dict[str, str | None]:
    """Query package metadata in the runner's own frozen environment.

    Receipt validation normally runs from the core SIMVI environment, while
    GraphST, SpiceMix, STARLING, DECIPHER and NSF use distinct interpreters.
    Comparing their receipts with the validator process's metadata would make
    every legitimate cross-environment result look stale.
    """
    program = (
        "import importlib.metadata as m,json,sys\n"
        "names=json.loads(sys.argv[1])\n"
        "out={}\n"
        "for name in names:\n"
        "  try: out[name]=m.version(name)\n"
        "  except m.PackageNotFoundError: out[name]=None\n"
        "print(json.dumps(out,sort_keys=True))\n"
    )
    output = subprocess.check_output(
        [executable, "-c", program, json.dumps(list(names))],
        text=True,
        timeout=60,
    )
    return json.loads(output)


def _csv(command: list[str]) -> list[list[str]]:
    output = subprocess.check_output(command, text=True, timeout=15)
    return [[item.strip() for item in line.split(",")] for line in output.splitlines() if line.strip()]


def gpu_inventory() -> list[dict[str, Any]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        rows = _csv(command)
    except Exception as error:
        return [{"error": repr(error)}]
    keys = (
        "index",
        "name",
        "uuid",
        "memory_total_mib",
        "memory_used_mib",
        "memory_free_mib",
        "utilization_percent",
        "temperature_c",
    )
    values = []
    for row in rows:
        item = dict(zip(keys, row))
        for key in ("index", "memory_total_mib", "memory_used_mib", "memory_free_mib", "utilization_percent", "temperature_c"):
            try:
                item[key] = float(item[key]) if key != "index" else int(item[key])
            except (KeyError, ValueError):
                pass
        values.append(item)
    return values


def gpu_compute_processes() -> list[dict[str, Any]]:
    command = [
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
        "--format=csv,noheader,nounits",
    ]
    try:
        rows = _csv(command)
    except Exception as error:
        return [{"error": repr(error)}]
    result = []
    for row in rows:
        if len(row) != 4:
            continue
        uuid, pid, memory, name = row
        try:
            pid_value: int | str = int(pid)
        except ValueError:
            pid_value = pid
        try:
            memory_value: float | str = float(memory)
        except ValueError:
            memory_value = memory
        result.append(
            {"gpu_uuid": uuid, "pid": pid_value, "used_memory_mib": memory_value, "process_name": name}
        )
    return result


def gpu_state(physical_gpu: int, *, own_pid: int | None = None) -> dict[str, Any]:
    own_pid = os.getpid() if own_pid is None else own_pid
    inventory = gpu_inventory()
    card = next((row for row in inventory if row.get("index") == physical_gpu), None)
    if card is None:
        return {"physical_gpu": physical_gpu, "error": "GPU not present in nvidia-smi inventory"}
    uuid = card.get("uuid")
    processes = [row for row in gpu_compute_processes() if row.get("gpu_uuid") == uuid]
    external = [row for row in processes if row.get("pid") != own_pid]
    idle = (
        isinstance(card.get("utilization_percent"), (int, float))
        and card["utilization_percent"] <= IDLE_MAX_UTILIZATION_PERCENT
        and isinstance(card.get("memory_free_mib"), (int, float))
        and card["memory_free_mib"] >= IDLE_MIN_FREE_MIB
        and not external
    )
    return {
        "observed_utc": utc_now(),
        "physical_gpu": physical_gpu,
        "card": card,
        "compute_processes": processes,
        "external_compute_processes": external,
        "idle_under_protocol": bool(idle),
    }


def configure_cpu_affinity(evidence_tier: str) -> tuple[int, ...]:
    """Pin the full runner process tree to the launcher-assigned four cores."""
    encoded = os.environ.get(CPU_AFFINITY_ENV, "").strip()
    if not encoded:
        raise RuntimeError(
            f"{evidence_tier} timing requires {CPU_AFFINITY_ENV} from the launcher"
        )
    cores = tuple(sorted({int(token) for token in encoded.split(",") if token.strip()}))
    if len(cores) != THREADS:
        raise ValueError(f"{CPU_AFFINITY_ENV} must name exactly {THREADS} unique cores")
    available = set(os.sched_getaffinity(0))
    if not set(cores).issubset(available):
        raise ValueError(f"requested CPU cores {cores} are outside process affinity {sorted(available)}")
    os.sched_setaffinity(0, set(cores))
    applied = tuple(sorted(os.sched_getaffinity(0)))
    if applied != cores:
        raise RuntimeError(f"failed to apply CPU affinity: requested={cores}, applied={applied}")
    return applied


def _cpu_ticks(cores: Iterable[int]) -> tuple[int, int]:
    selected = set(cores)
    total = 0
    busy = 0
    with Path("/proc/stat").open() as handle:
        for line in handle:
            name, *values = line.split()
            if not name.startswith("cpu") or not name[3:].isdigit():
                continue
            if int(name[3:]) not in selected:
                continue
            ticks = [int(value) for value in values]
            row_total = sum(ticks)
            # idle+iowait are not executing another user process on the core.
            row_idle = sum(ticks[index] for index in (3, 4) if index < len(ticks))
            total += row_total
            busy += row_total - row_idle
    return total, busy


def cpu_state(cores: Iterable[int], interval_seconds: float = 1.0) -> dict[str, Any]:
    """Measure aggregate utilization on an explicitly reserved CPU core set."""
    core_tuple = tuple(sorted(cores))
    try:
        total0, busy0 = _cpu_ticks(core_tuple)
        time.sleep(interval_seconds)
        total1, busy1 = _cpu_ticks(core_tuple)
        total_delta = total1 - total0
        utilization = 100.0 * (busy1 - busy0) / total_delta if total_delta > 0 else float("inf")
        idle = len(core_tuple) == THREADS and utilization <= CPU_IDLE_MAX_UTILIZATION_PERCENT
        return {
            "observed_utc": utc_now(),
            "resource": "cpu",
            "affinity": list(core_tuple),
            "interval_seconds": interval_seconds,
            "utilization_percent": utilization,
            "idle_under_protocol": bool(idle),
        }
    except Exception as error:
        return {
            "observed_utc": utc_now(),
            "resource": "cpu",
            "affinity": list(core_tuple),
            "error": repr(error),
            "idle_under_protocol": False,
        }


def wait_for_idle_gpu(
    physical_gpu: int,
    *,
    checks: int = IDLE_CHECKS,
    interval_seconds: float = IDLE_INTERVAL_SECONDS,
) -> list[dict[str, Any]]:
    observations = []
    consecutive = 0
    while consecutive < checks:
        state = gpu_state(physical_gpu)
        observations.append(state)
        consecutive = consecutive + 1 if state.get("idle_under_protocol") else 0
        if consecutive < checks:
            time.sleep(interval_seconds)
    return observations


def _process_family_cpu_ticks(root_pid: int) -> int:
    """Return live root+descendant user/system ticks from procfs."""
    rows: dict[int, tuple[int, int]] = {}
    for stat_path in Path("/proc").glob("[0-9]*/stat"):
        try:
            content = stat_path.read_text()
            pid = int(content.split("(", 1)[0].strip())
            tail = content[content.rfind(")") + 2 :].split()
            rows[pid] = (int(tail[1]), int(tail[11]) + int(tail[12]))
        except (OSError, ValueError, IndexError):
            continue
    family = {root_pid}
    changed = True
    while changed:
        changed = False
        for pid, (parent, _) in rows.items():
            if parent in family and pid not in family:
                family.add(pid)
                changed = True
    return sum(rows.get(pid, (0, 0))[1] for pid in family)


class ContentionMonitor(AbstractContextManager):
    """Sample the selected physical GPU throughout a run.

    The runner itself is excluded by PID.  Any other compute PID, utilization
    above the formal threshold, or free memory below the threshold is retained
    as a violation and makes an otherwise formal receipt ineligible.
    """

    def __init__(self, physical_gpu: int | None, interval_seconds: float = MONITOR_INTERVAL_SECONDS):
        self.physical_gpu = physical_gpu
        self.interval_seconds = interval_seconds
        self.cpu_cores = tuple(sorted(os.sched_getaffinity(0)))
        self.observations: list[dict[str, Any]] = []
        self.cpu_observations: list[dict[str, Any]] = []
        self._previous_cpu: tuple[int, int, int] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample(self) -> None:
        try:
            total, busy = _cpu_ticks(self.cpu_cores)
            own = _process_family_cpu_ticks(os.getpid())
            item: dict[str, Any] = {
                "observed_utc": utc_now(),
                "resource": "cpu",
                "affinity": list(self.cpu_cores),
            }
            if self._previous_cpu is not None:
                previous_total, previous_busy, previous_own = self._previous_cpu
                total_delta = total - previous_total
                busy_delta = busy - previous_busy
                own_delta = max(0, own - previous_own)
                external_delta = max(0, busy_delta - own_delta)
                external_utilization = (
                    100.0 * external_delta / total_delta if total_delta > 0 else float("inf")
                )
                item.update(
                    total_ticks=total_delta,
                    busy_ticks=busy_delta,
                    own_family_ticks=own_delta,
                    external_busy_ticks_upper_bound=external_delta,
                    external_utilization_percent_upper_bound=external_utilization,
                    idle_under_protocol=external_utilization <= CPU_IDLE_MAX_UTILIZATION_PERCENT,
                )
            else:
                item.update(idle_under_protocol=True, note="baseline sample; no interval yet")
            self._previous_cpu = (total, busy, own)
            self.cpu_observations.append(item)
        except Exception as error:
            self.cpu_observations.append(
                {
                    "observed_utc": utc_now(),
                    "resource": "cpu",
                    "affinity": list(self.cpu_cores),
                    "error": repr(error),
                    "idle_under_protocol": False,
                }
            )
        if self.physical_gpu is not None:
            self.observations.append(gpu_state(self.physical_gpu))

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self.sample()

    def __enter__(self) -> "ContentionMonitor":
        self.sample()
        self._thread = threading.Thread(target=self._loop, name="gpu-contention-monitor", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_seconds + 1.0))
        self.sample()

    def summary(self) -> dict[str, Any]:
        if self.physical_gpu is None:
            violations = []
        else:
            # Utilization and free memory include this runner's own training
            # workload after launch.  They are retained as diagnostics, while
            # ongoing contention is defined by another CUDA PID (or an audit
            # query failure).  The full idle thresholds apply at dispatch and
            # runner preflight, before this process initializes CUDA.
            violations = [
                row
                for row in self.observations
                if row.get("error") or row.get("external_compute_processes")
            ]
        external_pids = sorted(
            {
                str(proc.get("pid"))
                for row in self.observations
                for proc in row.get("external_compute_processes", [])
            }
        )
        util = [row.get("card", {}).get("utilization_percent") for row in self.observations]
        free = [row.get("card", {}).get("memory_free_mib") for row in self.observations]
        util = [float(value) for value in util if isinstance(value, (int, float))]
        free = [float(value) for value in free if isinstance(value, (int, float))]
        return {
            "sample_interval_seconds": self.interval_seconds,
            "resource": "cpu" if self.physical_gpu is None else "gpu",
            "n_observations": len(self.observations),
            "n_violations": len(violations),
            "external_pids": external_pids,
            "max_utilization_percent": max(util) if util else None,
            "min_free_memory_mib": min(free) if free else None,
            "start": self.observations[0] if self.observations else None,
            "end": self.observations[-1] if self.observations else None,
            "violations": violations,
        }

    def cpu_summary(self) -> dict[str, Any]:
        violations = [
            row
            for row in self.cpu_observations
            if row.get("error") or not row.get("idle_under_protocol", False)
        ]
        external = [
            float(row["external_utilization_percent_upper_bound"])
            for row in self.cpu_observations
            if isinstance(row.get("external_utilization_percent_upper_bound"), (int, float))
        ]
        return {
            "sample_interval_seconds": self.interval_seconds,
            "resource": "cpu",
            "affinity": list(self.cpu_cores),
            "n_observations": len(self.cpu_observations),
            "n_violations": len(violations),
            "max_external_utilization_percent_upper_bound": max(external) if external else None,
            "method": "procfs per-core busy ticks minus live runner-family CPU ticks",
            "conservative_note": "short-lived children that exit between samples can only make the external upper bound larger",
            "start": self.cpu_observations[0] if self.cpu_observations else None,
            "end": self.cpu_observations[-1] if self.cpu_observations else None,
            "violations": violations,
        }


def synchronize_cuda(torch_module: Any | None) -> None:
    if torch_module is None:
        return
    if not torch_module.cuda.is_available():
        raise RuntimeError("GPU-timed method requires CUDA, but torch.cuda.is_available() is false")
    # Synchronization errors must propagate.  Otherwise asynchronous GPU work
    # could escape a phase clock while the resulting receipt still appeared
    # valid.  CPU-only methods pass ``None`` and remain an intentional no-op.
    torch_module.cuda.synchronize()


class Phase(AbstractContextManager):
    def __init__(self, receipt: dict[str, Any], name: str, torch_module: Any | None = None):
        self.receipt = receipt
        self.name = name
        self.torch_module = torch_module
        self.started = 0.0

    def __enter__(self) -> "Phase":
        synchronize_cuda(self.torch_module)
        self.started = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        synchronize_cuda(self.torch_module)
        self.receipt.setdefault("phases_seconds", {})[self.name] = time.perf_counter() - self.started


def receipt_path(dataset: str, method: str, seed: int, evidence_tier: str = "formal") -> Path:
    if evidence_tier not in {"formal", "observed"}:
        raise ValueError(evidence_tier)
    slug = method.lower().replace("+", "_plus_").replace(" ", "_")
    return RESULT_ROOT / "receipts" / evidence_tier / dataset / slug / f"seed_{seed}.json"


def embedding_paths(dataset: str, method: str, seed: int, evidence_tier: str = "formal") -> list[Path]:
    if evidence_tier not in {"formal", "observed"}:
        raise ValueError(evidence_tier)
    slug = method.lower().replace("+", "_plus_").replace(" ", "_")
    root = RESULT_ROOT / "embeddings" / evidence_tier / dataset / slug
    if method in {"NicheEnergy", "SIMVI"}:
        return [root / f"seed_{seed}_z.npy", root / f"seed_{seed}_s.npy"]
    if method == "DECIPHER":
        return [root / f"seed_{seed}_center.npy", root / f"seed_{seed}_neighbour.npy"]
    if method == "NSF":
        return [root / f"seed_{seed}_nonspatial.npy", root / f"seed_{seed}_spatial.npy"]
    return [root / f"seed_{seed}.npy"]


def input_manifest(dataset: str) -> list[dict[str, Any]]:
    result = []
    for path in dataset_spec(dataset)["inputs"]:
        path = Path(path)
        result.append(
            {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
                "sha256": sha256_file(path),
            }
        )
    return result


def code_manifest(runner_path: Path) -> list[dict[str, str]]:
    paths = [runner_path, SCRIPT_ROOT / "common.py", SCRIPT_ROOT / "data_loader.py", SCRIPT_ROOT / "benchmark_definitions.py"]
    return [{"path": str(path), "sha256": sha256_file(path)} for path in paths]


def campaign_code_manifest() -> list[dict[str, Any]]:
    """Hash every executable campaign source plus the human-readable protocol."""
    paths = sorted([*SCRIPT_ROOT.glob("*.py"), SCRIPT_ROOT / "PROTOCOL.md"])
    return [
        {
            "path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in paths
    ]


def implementation_code_manifest(paths: Iterable[str | Path | None]) -> list[dict[str, Any]]:
    """Hash concrete implementation files, expanding directory inputs to Python trees."""
    result: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for value in paths:
        if value is None:
            continue
        path = Path(value).resolve()
        if path.is_dir():
            candidates = sorted(
                candidate.resolve()
                for candidate in path.rglob("*.py")
                if "__pycache__" not in candidate.parts
            )
            if not candidates:
                raise FileNotFoundError(f"implementation source tree has no Python files: {path}")
        elif path.is_file():
            candidates = [path]
        else:
            raise FileNotFoundError(f"implementation source does not exist: {path}")
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            stat = candidate.stat()
            result.append(
                {
                    "path": str(candidate),
                    "size_bytes": stat.st_size,
                    "sha256": sha256_file(candidate),
                }
            )
    if not result:
        raise ValueError("implementation code manifest cannot be empty")
    return sorted(result, key=lambda item: item["path"])


def freeze_implementation_sources(
    receipt: dict[str, Any], paths: Iterable[str | Path | None]
) -> list[dict[str, Any]]:
    """Snapshot implementation sources after import but before timed method work."""
    manifest = implementation_code_manifest(paths)
    receipt["implementation_code_files"] = manifest
    receipt["implementation_code_files_pre"] = manifest
    receipt["implementation_code_manifest_sha256"] = sha256_json(manifest)
    return manifest


def base_receipt(
    dataset: str,
    method: str,
    seed: int,
    argv: list[str],
    physical_gpu: int | None,
    evidence_tier: str,
    allow_contended: bool,
    runner_path: Path,
) -> dict[str, Any]:
    parameters = frozen_parameters(dataset, method, seed)
    campaign_files = campaign_code_manifest()
    frozen_input_manifest_sha256 = os.environ.get(FROZEN_INPUT_MANIFEST_SHA_ENV)
    if (
        not isinstance(frozen_input_manifest_sha256, str)
        or len(frozen_input_manifest_sha256) != 64
        or not FROZEN_INPUT_MANIFEST.is_file()
        or sha256_file(FROZEN_INPUT_MANIFEST) != frozen_input_manifest_sha256
    ):
        raise RuntimeError(
            "runner requires the launcher's validated frozen-input manifest binding"
        )
    return {
        "status": "running",
        "protocol_version": PROTOCOL_VERSION,
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "parameters": parameters,
        "contract_sha256": sha256_json(parameters),
        "started_utc": utc_now(),
        "argv": argv,
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "pid": os.getpid(),
        "project_root": str(PROJECT),
        "result_root": str(RESULT_ROOT),
        "physical_gpu": physical_gpu,
        "device_class": "cpu" if physical_gpu is None else "gpu",
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "cpu_affinity_source": os.environ.get(CPU_AFFINITY_ENV),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "thread_environment": {name: os.environ.get(name) for name in THREAD_VARIABLES},
        "evidence_tier": evidence_tier,
        "allow_contended": allow_contended,
        "formal_eligible": False,
        "timing_semantics": {
            "input_load_seconds": "read and canonicalize frozen input; reported separately",
            "representation_pipeline_seconds": "method setup/preprocessing/graph/model construction/fit/inference/postprocessing/save after input is loaded",
            "fit_seconds": (
                "method fit-call/API time; may include method-internal embedding "
                "extraction or post-fit work when the public API does not separate it"
            ),
            "child_process_wall_seconds": (
                "legacy-named runner-internal elapsed from early script initialization "
                "through completed method work, sampled before final receipt audits; excludes "
                "interpreter startup and post-snapshot output validation/hash/receipt write"
            ),
            "cold_start_plus_pipeline_seconds": (
                "legacy-named diagnostic: ordinary runner-internal pre-finalization elapsed; "
                "for compounds, parent plus child partial ledgers; not a full-process cold-start clock"
            ),
        },
        "input_files": input_manifest(dataset),
        "frozen_input_manifest": str(FROZEN_INPUT_MANIFEST),
        "frozen_input_manifest_sha256": frozen_input_manifest_sha256,
        "code_files": code_manifest(runner_path),
        "campaign_code_files": campaign_files,
        "campaign_code_manifest_sha256": sha256_json(campaign_files),
        "phases_seconds": {},
    }


def preflight_gpu(receipt: dict[str, Any]) -> dict[str, Any]:
    cpu = cpu_state(receipt.get("cpu_affinity", ()))
    receipt["cpu_preflight"] = cpu
    if not receipt["allow_contended"] and not cpu.get("idle_under_protocol", False):
        raise RuntimeError(
            "assigned CPU cores do not satisfy the formal idle gate; use the launcher, "
            "or explicitly use --allow-contended --evidence-tier observed"
        )
    if receipt.get("physical_gpu") is None:
        state = {
            "observed_utc": utc_now(),
            "resource": "cpu",
            "idle_under_protocol": True,
            "note": "CPU-only runner does not consume a GPU reservation",
        }
        receipt["gpu_preflight"] = state
        return state
    state = gpu_state(int(receipt["physical_gpu"]))
    receipt["gpu_preflight"] = state
    if not receipt["allow_contended"] and not state.get("idle_under_protocol", False):
        raise RuntimeError(
            "selected GPU does not satisfy the formal idle gate; use the launcher, "
            "or explicitly use --allow-contended --evidence-tier observed"
        )
    return state


def complete_receipt(
    receipt: dict[str, Any],
    path: Path,
    outputs: list[Path],
    *,
    monitor: ContentionMonitor,
    process_started: float,
    pipeline_seconds: float | None,
    error: BaseException | None = None,
    torch_module: Any | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    original_error = error
    if extra:
        receipt.update(extra)
    # Implementation sources are frozen immediately after imports and before
    # any timed preprocessing/training. Re-hash those exact files now so a
    # mid-run source edit cannot be misrepresented as the code that executed.
    implementation_pre = receipt.get("implementation_code_files_pre")
    if isinstance(implementation_pre, list) and implementation_pre:
        try:
            implementation_post = implementation_code_manifest(
                item.get("path") for item in implementation_pre
            )
            implementation_stable = implementation_post == implementation_pre
            receipt["implementation_code_files"] = implementation_pre
            receipt["implementation_code_files_post"] = implementation_post
            receipt["implementation_source_stable"] = implementation_stable
            receipt["implementation_code_manifest_sha256"] = sha256_json(
                implementation_pre
            )
            if not implementation_stable and error is None:
                error = RuntimeError("implementation source changed during the runtime replicate")
        except BaseException as source_error:
            receipt["implementation_source_stable"] = False
            receipt["implementation_source_audit_error"] = repr(source_error)
            if error is None:
                error = source_error
    elif error is None:
        receipt["implementation_source_stable"] = False
        error = RuntimeError("implementation sources were not frozen before timed work")
    campaign_pre = receipt.get("campaign_code_files")
    try:
        campaign_post = campaign_code_manifest()
        receipt["campaign_code_files_post"] = campaign_post
        receipt["campaign_source_stable"] = campaign_post == campaign_pre
        if campaign_post != campaign_pre and error is None:
            error = RuntimeError("runtime campaign source changed during the replicate")
    except BaseException as campaign_error:
        receipt["campaign_source_stable"] = False
        receipt["campaign_source_audit_error"] = repr(campaign_error)
        if error is None:
            error = campaign_error
    if isinstance(receipt.get("packages"), dict):
        receipt["package_manifest_sha256"] = sha256_json(receipt["packages"])
    receipt["finished_utc"] = utc_now()
    child_process_wall_seconds = time.perf_counter() - process_started
    receipt["child_process_wall_seconds"] = child_process_wall_seconds
    if receipt.get("method") in {"CellCharter", "STAGATE+Harmony"}:
        parent_cold = receipt.get("parent_cold_start_plus_pipeline_seconds")
        if isinstance(parent_cold, (int, float)) and math.isfinite(parent_cold) and parent_cold > 0:
            end_to_end_cold = float(parent_cold) + child_process_wall_seconds
            receipt["cold_start_plus_pipeline_seconds"] = end_to_end_cold
            receipt["end_to_end_cold_start_plus_pipeline_seconds"] = end_to_end_cold
        elif error is None:
            error = RuntimeError("compound receipt lacks parent cold-start-plus-pipeline time")
    else:
        receipt["cold_start_plus_pipeline_seconds"] = child_process_wall_seconds
    receipt["representation_pipeline_seconds"] = pipeline_seconds
    # Compound methods report the complete parent+child fit ledger, whereas
    # ordinary methods use their own ``fit`` phase.
    receipt["fit_seconds"] = receipt.get(
        "end_to_end_fit_seconds", receipt.get("phases_seconds", {}).get("fit")
    )
    receipt["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    threadpools = threadpool_runtime_info()
    threadpool_violations = [
        row
        for row in threadpools
        if row.get("error")
        or (
            isinstance(row.get("num_threads"), (int, float))
            and int(row["num_threads"]) > THREADS
        )
    ]
    receipt["threadpool_runtime"] = threadpools
    receipt["threadpool_audit"] = {
        "maximum_allowed_threads": THREADS,
        "n_violations": len(threadpool_violations),
        "violations": threadpool_violations,
    }
    receipt["gpu_contention"] = monitor.summary()
    receipt["cpu_contention"] = monitor.cpu_summary()
    if torch_module is not None:
        try:
            receipt["torch_cuda_initialized"] = bool(torch_module.cuda.is_initialized())
            receipt["torch_peak_allocated_mib"] = torch_module.cuda.max_memory_allocated() / 2**20
            receipt["torch_peak_reserved_mib"] = torch_module.cuda.max_memory_reserved() / 2**20
            receipt["torch_num_threads"] = int(torch_module.get_num_threads())
            receipt["torch_num_interop_threads"] = int(torch_module.get_num_interop_threads())
        except Exception as gpu_error:
            receipt["torch_gpu_receipt_error"] = repr(gpu_error)
    from benchmark_definitions import runtime_requires_gpu

    gpu_runtime_expected = runtime_requires_gpu(receipt["dataset"], receipt["method"])
    receipt["gpu_runtime_expected"] = gpu_runtime_expected
    if gpu_runtime_expected and receipt.get("torch_cuda_initialized") is not True:
        gpu_initialization_error = RuntimeError(
            "GPU runtime completed without verified torch CUDA initialization"
        )
        if error is None:
            error = gpu_initialization_error
    receipt["outputs"] = []
    for output in outputs:
        item: dict[str, Any] = {"path": str(output), "exists": output.is_file()}
        if output.is_file():
            array = np.load(output, mmap_mode="r", allow_pickle=False)
            item.update(
                size_bytes=output.stat().st_size,
                sha256=sha256_file(output),
                shape=list(array.shape),
                dtype=str(array.dtype),
            )
        receipt["outputs"].append(item)
    receipt["status"] = "complete" if error is None else "failed"
    if error is not None:
        receipt["error"] = repr(error)
    receipt["formal_eligible"] = bool(
        error is None
        and receipt.get("evidence_tier") == "formal"
        and not receipt.get("allow_contended")
        and receipt.get("cpu_preflight", {}).get("idle_under_protocol") is True
        and receipt["cpu_contention"].get("n_violations") == 0
        and receipt["gpu_contention"].get("n_violations") == 0
        and receipt["threadpool_audit"].get("n_violations") == 0
        and (
            torch_module is None
            or (
                isinstance(receipt.get("torch_num_threads"), int)
                and receipt["torch_num_threads"] <= THREADS
                and isinstance(receipt.get("torch_num_interop_threads"), int)
                and receipt["torch_num_interop_threads"] <= THREADS
            )
        )
        and receipt.get("parent_formal_eligible", True)
    )
    atomic_json(path, receipt)
    if original_error is None and error is not None:
        raise error


def _all_finite_chunked(array: np.ndarray, rows_per_chunk: int = 8_192) -> bool:
    """Validate even multi-GB memmaps without materializing one full mask."""
    for start in range(0, int(array.shape[0]), rows_per_chunk):
        if not np.isfinite(array[start : start + rows_per_chunk]).all():
            return False
    return True


def completed_output_is_valid(dataset: str, method: str, seed: int, evidence_tier: str = "formal") -> bool:
    path = receipt_path(dataset, method, seed, evidence_tier)
    outputs = embedding_paths(dataset, method, seed, evidence_tier)
    if not path.is_file() or any(not output.is_file() for output in outputs):
        return False
    try:
        receipt = json.loads(path.read_text())
        if receipt.get("status") != "complete" or receipt.get("protocol_version") != PROTOCOL_VERSION:
            return False
        if receipt.get("dataset") != dataset or receipt.get("method") != method or receipt.get("seed") != seed:
            return False
        if receipt.get("evidence_tier") != evidence_tier:
            return False
        if receipt.get("allow_contended") != (evidence_tier == "observed"):
            return False
        if evidence_tier == "observed" and receipt.get("formal_eligible") is not False:
            return False
        # A formal-tier attempt that observed contention is deliberately not a
        # completed formal replicate.  It must be quarantined before retrying,
        # never silently reused by the launcher.
        if evidence_tier == "formal" and receipt.get("formal_eligible") is not True:
            return False
        parameters = frozen_parameters(dataset, method, seed)
        if receipt.get("parameters") != parameters:
            return False
        if receipt.get("contract_sha256") != sha256_json(parameters):
            return False
        affinity = receipt.get("cpu_affinity")
        if not isinstance(affinity, list) or len(affinity) != THREADS or len(set(affinity)) != THREADS:
            return False
        encoded_affinity = receipt.get("cpu_affinity_source")
        if not isinstance(encoded_affinity, str):
            return False
        if sorted(int(token) for token in encoded_affinity.split(",")) != sorted(affinity):
            return False
        if any(receipt.get("thread_environment", {}).get(name) != str(THREADS) for name in THREAD_VARIABLES):
            return False
        if receipt.get("threadpool_audit", {}).get("n_violations") != 0:
            return False
        if not isinstance(receipt.get("cpu_preflight"), dict):
            return False
        if not isinstance(receipt.get("cpu_contention"), dict):
            return False
        if not isinstance(receipt.get("gpu_preflight"), dict):
            return False
        if not isinstance(receipt.get("gpu_contention"), dict):
            return False
        from benchmark_definitions import DEFAULT_GPUS, runtime_device_class, runtime_requires_gpu

        if receipt.get("device_class") != runtime_device_class(dataset, method):
            return False
        if runtime_requires_gpu(dataset, method):
            if not isinstance(receipt.get("physical_gpu"), int) or receipt.get("physical_gpu") < 0:
                return False
            if receipt.get("gpu_runtime_expected") is not True:
                return False
            if receipt.get("torch_cuda_initialized") is not True:
                return False
        elif receipt.get("physical_gpu") is not None:
            return False
        if not isinstance(receipt.get("representation_pipeline_seconds"), (int, float)):
            return False
        if not np.isfinite(receipt["representation_pipeline_seconds"]) or receipt["representation_pipeline_seconds"] <= 0:
            return False
        if method in {"CellCharter", "STAGATE+Harmony"}:
            parent_method = "scVI" if method == "CellCharter" else "STAGATE"
            parent_path = receipt_path(dataset, parent_method, seed, evidence_tier)
            parent_output = embedding_paths(dataset, parent_method, seed, evidence_tier)[0]
            if receipt.get("parent_method") != parent_method:
                return False
            if receipt.get("parent_evidence_tier") != evidence_tier:
                return False
            if receipt.get("parent_receipt") != str(parent_path):
                return False
            if receipt.get("parent_receipt_sha256") != sha256_file(parent_path):
                return False
            if receipt.get("parent_output_sha256") != sha256_file(parent_output):
                return False
            if not completed_output_is_valid(dataset, parent_method, seed, evidence_tier):
                return False
            parent = json.loads(parent_path.read_text())
            parent_pipeline = parent.get("representation_pipeline_seconds")
            parent_cold = parent.get("cold_start_plus_pipeline_seconds")
            incremental = receipt.get("incremental_seconds")
            child_wall = receipt.get("child_process_wall_seconds")
            if not all(
                isinstance(value, (int, float)) and math.isfinite(value) and value > 0
                for value in (parent_pipeline, parent_cold, incremental, child_wall)
            ):
                return False
            expected_pipeline = float(parent_pipeline) + float(incremental)
            expected_cold = float(parent_cold) + float(child_wall)
            if not math.isclose(
                float(receipt["representation_pipeline_seconds"]), expected_pipeline,
                rel_tol=1e-9, abs_tol=1e-6,
            ):
                return False
            if not math.isclose(
                float(receipt.get("end_to_end_seconds", float("nan"))), expected_pipeline,
                rel_tol=1e-9, abs_tol=1e-6,
            ):
                return False
            if receipt.get("parent_cold_start_plus_pipeline_seconds") != parent_cold:
                return False
            if not math.isclose(
                float(receipt.get("cold_start_plus_pipeline_seconds", float("nan"))), expected_cold,
                rel_tol=1e-9, abs_tol=1e-6,
            ):
                return False
            if not math.isclose(
                float(receipt.get("end_to_end_cold_start_plus_pipeline_seconds", float("nan"))),
                expected_cold, rel_tol=1e-9, abs_tol=1e-6,
            ):
                return False
        else:
            child_wall = receipt.get("child_process_wall_seconds")
            cold = receipt.get("cold_start_plus_pipeline_seconds")
            if not (
                isinstance(child_wall, (int, float))
                and isinstance(cold, (int, float))
                and math.isclose(float(child_wall), float(cold), rel_tol=1e-9, abs_tol=1e-6)
            ):
                return False
        expected_spec = dataset_spec(dataset)
        loaded = receipt.get("input_loaded", {})
        if loaded.get("n_obs") != expected_spec["expected_shape"][0]:
            return False
        if loaded.get("n_vars") != expected_spec["expected_shape"][1]:
            return False
        if loaded.get("obs_names_sha256") != expected_spec["obs_names_sha256"]:
            return False
        if loaded.get("var_names_sha256") != expected_spec["var_names_sha256"]:
            return False
        input_files = receipt.get("input_files", [])
        if receipt.get("frozen_input_manifest") != str(FROZEN_INPUT_MANIFEST):
            return False
        if not FROZEN_INPUT_MANIFEST.is_file():
            return False
        if receipt.get("frozen_input_manifest_sha256") != sha256_file(FROZEN_INPUT_MANIFEST):
            return False
        expected_input_paths = [str(Path(item)) for item in expected_spec["inputs"]]
        if [item.get("path") for item in input_files] != expected_input_paths:
            return False
        for item in input_files:
            source = Path(item["path"])
            stat = source.stat()
            current = cached_sha256_file(str(source), stat.st_size, stat.st_mtime_ns)
            if (
                item.get("size_bytes") != stat.st_size
                or item.get("mtime_ns") != stat.st_mtime_ns
                or item.get("sha256") != current
            ):
                return False
        code_files = receipt.get("code_files", [])
        expected_runner = runner_for(method)[1]
        expected_code_paths = [
            str(expected_runner),
            str(SCRIPT_ROOT / "common.py"),
            str(SCRIPT_ROOT / "data_loader.py"),
            str(SCRIPT_ROOT / "benchmark_definitions.py"),
        ]
        if [item.get("path") for item in code_files] != expected_code_paths:
            return False
        for item in code_files:
            source = Path(item["path"])
            stat = source.stat()
            current = cached_sha256_file(str(source), stat.st_size, stat.st_mtime_ns)
            if item.get("sha256") != current:
                return False
        campaign_files = receipt.get("campaign_code_files", [])
        current_campaign_files = campaign_code_manifest()
        if campaign_files != current_campaign_files:
            return False
        if receipt.get("campaign_code_files_post") != campaign_files:
            return False
        if receipt.get("campaign_source_stable") is not True:
            return False
        if receipt.get("campaign_code_manifest_sha256") != sha256_json(campaign_files):
            return False
        implementation_files = receipt.get("implementation_code_files", [])
        if not isinstance(implementation_files, list) or not implementation_files:
            return False
        if receipt.get("implementation_code_files_pre") != implementation_files:
            return False
        if receipt.get("implementation_code_files_post") != implementation_files:
            return False
        if receipt.get("implementation_source_stable") is not True:
            return False
        if receipt.get("implementation_code_manifest_sha256") != sha256_json(implementation_files):
            return False
        implementation_paths = [item.get("path") for item in implementation_files]
        if len(implementation_paths) != len(set(implementation_paths)):
            return False
        for item in implementation_files:
            source = Path(item["path"])
            stat = source.stat()
            current = cached_sha256_file(str(source), stat.st_size, stat.st_mtime_ns)
            if item.get("size_bytes") != stat.st_size or item.get("sha256") != current:
                return False
        if not isinstance(receipt.get("packages"), dict) or not receipt["packages"]:
            return False
        expected_executable = runner_for(method)[0].resolve()
        declared_executable = receipt.get("executable")
        if not isinstance(declared_executable, str):
            return False
        if Path(declared_executable).resolve() != expected_executable:
            return False
        package_names = tuple(sorted(receipt["packages"]))
        if package_versions_for_executable(str(expected_executable), package_names) != receipt["packages"]:
            return False
        if receipt.get("package_manifest_sha256") != sha256_json(receipt["packages"]):
            return False
        n_obs = int(dataset_spec(dataset)["expected_shape"][0])
        widths = output_widths(dataset, method)
        if len(outputs) != len(widths) or len(receipt.get("outputs", [])) != len(outputs):
            return False
        # Every runner environment must validate its own staged dependencies.
        # ``zip(strict=True)`` is unavailable in the Python 3.9 GraphST
        # environment; the explicit length check immediately above supplies
        # the same safety without making validation version-dependent.
        for output, width in zip(outputs, widths):
            array = np.load(output, mmap_mode="r", allow_pickle=False)
            if array.shape != (n_obs, width) or array.dtype != np.float32:
                return False
            if not _all_finite_chunked(array):
                return False
            declared = next((item for item in receipt.get("outputs", []) if item.get("path") == str(output)), None)
            if (
                declared is None
                or declared.get("exists") is not True
                or declared.get("shape") != [n_obs, width]
                or declared.get("dtype") != "float32"
                or declared.get("size_bytes") != output.stat().st_size
                or declared.get("sha256") != sha256_file(output)
            ):
                return False
        return True
    except Exception:
        return False


def refuse_existing_partial(dataset: str, method: str, seed: int, evidence_tier: str = "formal") -> None:
    if completed_output_is_valid(dataset, method, seed, evidence_tier):
        return
    paths = [receipt_path(dataset, method, seed, evidence_tier), *embedding_paths(dataset, method, seed, evidence_tier)]
    if method == "DECIPHER":
        paths.append(
            RESULT_ROOT / "work" / evidence_tier / "decipher" / dataset / f"seed_{seed}"
        )
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite incomplete/stale runtime artifacts; quarantine explicitly first: "
            + ", ".join(existing)
        )
