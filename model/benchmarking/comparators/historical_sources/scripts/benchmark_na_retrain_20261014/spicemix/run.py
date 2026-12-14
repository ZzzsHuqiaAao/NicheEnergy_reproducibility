#!/usr/bin/env python
"""Frozen native SpiceMix WB/CosMx retries; one seed per fresh process.

Only this campaign's SpiceMix directory is written. No tuning, CPU fallback,
automatic numerical retries, legacy-file replacement, scoring or paper writes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import resource
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

ROOT = Path("@WORKSPACE@")
RESULT = ROOT / "results/benchmark_na_retrain_20261014/spicemix"
PROTOCOL_DIR = RESULT / "protocol"
RUNTIME = ROOT / "SIMVI_reproducibility/benchmarking/runtime_final_five_20260915"
NATIVE = ROOT / "SIMVI_reproducibility/benchmarking/spicemix"
LEGACY_INPUT_MANIFEST = ROOT / "results/runtime_benchmark_final_five_20260915/manifests/frozen_inputs.json"
PYTHON = "@ENV_ROOT@/spicemix/bin/python"
VERSION = "spicemix_na_native_20261014_v1"
PACKAGES = {
    "torch": "2.5.1", "numpy": "1.26.4", "scipy": "1.15.2",
    "scanpy": "1.11.5", "anndata": "0.11.4", "scikit-learn": "1.7.2",
    "pytorch-lightning": "1.9.5", "h5py": "3.8.0",
}
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "4"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True


def utc():
    return datetime.now(timezone.utc).isoformat()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def freeze_json(path, value):
    """Never silently replace a frozen protocol or input identity."""
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError(f"Frozen contract differs: {path}; do not silently replace")
    else:
        write_json(path, value)


def source_manifest():
    paths = sorted(NATIVE.glob("*.py")) + [
        RUNTIME / "run_spicemix.py", RUNTIME / "data_loader.py",
        RUNTIME / "benchmark_definitions.py",
        ROOT / "SIMVI_reproducibility/benchmarking/cosmx_lymph/spicemix.py",
        ROOT / "SIMVI_reproducibility/benchmarking/cosmx_lymph/_load_cosmx.py",
    ]
    return {str(path): file_sha(path) for path in paths}


def parameters(dataset):
    common = {
        "K": 20, "n_neighbors": 10, "lambda_Sigma_x_inv": 1e-6,
        "power_Sigma_x_inv": 2, "initialization": "kmeans",
        "nonspatial_iterations": 10, "spatial_iterations": 100,
        "native_inner_iterations_and_tolerances": "unchanged native defaults",
        "graph_batch_key": "batch", "graph_metric": "euclidean",
        "graph_directed": True, "graph_include_self": False,
        "Es_isempty_rule": "derive_from_actual_edge_lists",
        "output_row_semantics": "scatter_grouped_output_to_frozen_rows",
        "replicate_order": "lexicographically sorted string batch labels",
        "expression_scale": "K * Y / mean_replicate_row_sum",
        "context": {"device": "cuda:0", "dtype": "float32"},
        "native_source_modified": False, "automatic_retry": False,
    }
    if dataset == "WB":
        return {**common, "input": "frozen WB counts layer",
                "normalize_total_target_sum": 10000.0, "log1p": True,
                "pca_input": False,
                "protocol_origin": "corrected runtime_final_five_20260915 WB SpiceMix"}
    return {**common, "input": "source h5ad already-log-normalized X, frozen 1227 HVGs",
            "normalize_total_target_sum": None, "log1p": False,
            "pca_input": False,
            "protocol_origin": "first executable native CosMx protocol authorized 2026-10-14",
            "legacy_wrapper_difference": [
                "Retain source log-normalized X; do not feed signed PCA20 scores to native model",
                "lambda=1e-6 and power=2 supplied explicitly from frozen native settings",
                "Unsupported constructor random_state removed; seed passed to native initialize(kmeans)",
                "Nonexistent load_data replaced by native Ys/Gs/GG/Es wiring",
                "Nonexistent n_epochs=200 API replaced by frozen 10 nonspatial plus 100 spatial outer updates",
                "Not claimed identical to an executable historical CosMx model; none exists",
            ]}


def contract():
    legacy = json.loads(LEGACY_INPUT_MANIFEST.read_text())
    return {
        "protocol_version": VERSION, "datasets": ["WB", "CosMx"],
        "seeds": list(range(10)), "physical_gpu_allowlist": [1, 2, 3, 4],
        "parameters": {dataset: parameters(dataset) for dataset in ("WB", "CosMx")},
        "expected_shapes": {"WB": [122564, 1120], "CosMx": [19718, 1227]},
        "output_shapes": {"WB": [122564, 20], "CosMx": [19718, 20]},
        "input_files": {dataset: legacy["datasets"][dataset]["files"][0]
                        for dataset in ("WB", "CosMx")},
        "frozen_row_ids": {dataset: {
            key: legacy["datasets"][dataset]["loader_contract"][key]
            for key in ("obs_names_sha256", "var_names_sha256")}
            for dataset in ("WB", "CosMx")},
        "native_and_provenance_sources": source_manifest(),
        "legacy_input_manifest_sha256": file_sha(LEGACY_INPUT_MANIFEST),
        "packages": PACKAGES,
        "seed_policy": "Every 0..9 seed attempted once; retain successes and all failures, no score selection",
        "claim_boundary": "Fresh benchmark attempts only; no automatic paper adoption or idle-runtime claim",
    }


def environment_spec():
    command = (f"{PYTHON} scripts/benchmark_na_retrain_20261014/spicemix/run.py "
               "--dataset WB --seed 0 --gpu 4 --phase witness")
    return {
        "base": "existing conda spicemix Python3.10.13; warm reuse, no installs",
        "python": PYTHON, "system_pkgs": [], "pip_phases": [],
        "observed_packages": PACKAGES,
        "env": {name: "4" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                        "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")},
        "run_commands": [], "weight_dirs": {},
        "tier": {"cpus": 4, "gpus": 1, "physical_gpu_allowlist": [1, 2, 3, 4]},
        "smoke": {"import_names": ["torch", "numpy", "scanpy", "model"],
                  "gpu_tests": [{"cmd": command, "expect": "SPICEMIX_GPU_MODEL_WITNESS_PASS"}],
                  "cli_checks": ["nvidia-smi"]},
    }


def check_packages():
    observed = {name: importlib.metadata.version(name) for name in PACKAGES}
    if observed != PACKAGES:
        raise RuntimeError(f"Frozen environment drift: {observed}")
    if sys.version_info[:3] != (3, 10, 13):
        raise RuntimeError(f"Frozen Python version drift: {sys.version}")
    return observed


def check_contract(dataset, check_input=True):
    observed = contract()
    saved = json.loads((PROTOCOL_DIR / "protocol.json").read_text())
    if observed != saved:
        raise RuntimeError("Protocol, native source, provenance source or input manifest changed")
    if check_input:
        record = saved["input_files"][dataset]
        if file_sha(record["path"]) != record["sha256"]:
            raise RuntimeError(f"{dataset} source file hash differs from frozen input")
    check_packages()
    return saved


def load_data(dataset):
    import numpy as np
    import scanpy as sc
    from data_loader import load_dataset, describe_loaded, index_sha256
    if dataset == "WB":
        adata = load_dataset(dataset)
        adata.X = adata.layers["counts"].copy()
        sc.pp.normalize_total(adata, target_sum=10000)
        sc.pp.log1p(adata)
    else:
        source = json.loads((PROTOCOL_DIR / "protocol.json").read_text())["input_files"][dataset]["path"]
        adata = sc.read_h5ad(source)
        adata = adata[:, np.asarray(adata.var["highly_variable"], dtype=bool)].copy()
        adata.obs["batch"] = "lymph_node"
    saved = json.loads((PROTOCOL_DIR / "protocol.json").read_text())
    if list(adata.shape) != saved["expected_shapes"][dataset]:
        raise RuntimeError(f"Input shape drift: {adata.shape}")
    for axis, index in (("obs_names", adata.obs_names), ("var_names", adata.var_names)):
        if index_sha256(index) != saved["frozen_row_ids"][dataset][axis + "_sha256"]:
            raise RuntimeError(f"Frozen {axis} changed")
    if not adata.obs_names.is_unique:
        raise RuntimeError("Input row IDs must be unique")
    matrix = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    matrix = np.asarray(matrix, dtype=np.float32)
    spatial = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    groups = adata.obs["batch"].astype(str).to_numpy()
    metadata = describe_loaded(adata, dataset)
    metadata.update(expression_min=float(matrix.min()), expression_max=float(matrix.max()),
                    expression_array_sha256=array_sha(matrix),
                    spatial_array_sha256=array_sha(spatial),
                    group_sizes={str(g): int((groups == g).sum()) for g in sorted(set(groups))},
                    labels_used_for_training=False, cells_removed=0)
    return matrix, spatial, groups, np.asarray(adata.obs_names, dtype=str), np.asarray(adata.var_names, dtype=str), metadata


def array_sha(array):
    import numpy as np
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def synthetic_data(dataset):
    """Fixed positive 120x24 input with all 20 components in both graph blocks."""
    import numpy as np
    rng = np.random.default_rng(20261014)
    labels = np.tile(np.arange(20), 3)
    basis = 6 * np.eye(20, 24, dtype=np.float32) + 0.2
    a = basis[labels] + rng.uniform(0, 0.08, (60, 24)).astype(np.float32)
    b = basis[labels] + rng.uniform(0, 0.08, (60, 24)).astype(np.float32)
    # Interleave groups so output scatter is actually exercised.
    matrix = np.stack((a, b), axis=1).reshape(120, 24)
    if dataset == "WB":
        matrix = np.log1p(matrix * (10000 / matrix.sum(1))[:, None]).astype(np.float32)
    else:
        matrix = np.log1p(matrix).astype(np.float32)
    spatial = np.repeat(np.stack((np.arange(60) % 10, np.arange(60) // 10), axis=1), 2, axis=0).astype(float)
    groups = np.tile(np.asarray(["block_a", "block_b"]), 60)
    return matrix, spatial, groups, np.asarray([f"synthetic_{i}" for i in range(120)]), np.asarray([f"gene_{i}" for i in range(24)]), {
        "synthetic": True, "shape": [120, 24], "expression_array_sha256": array_sha(matrix),
        "group_sizes": {"block_a": 60, "block_b": 60}, "labels_used_for_training": False,
    }


def gpu_preflight(gpu, phase, dataset):
    raw = subprocess.check_output([
        "nvidia-smi", "-i", str(gpu),
        "--query-gpu=index,uuid,name,memory.free,memory.total", "--format=csv,noheader,nounits",
    ], text=True).strip()
    fields = [value.strip() for value in raw.split(",")]
    if int(fields[0]) != gpu or gpu not in (1, 2, 3, 4):
        raise RuntimeError("Physical GPU exclusion policy violated")
    required = 1024 if phase == "witness" else (8192 if dataset == "WB" else 4096)
    if float(fields[3]) < required:
        raise RuntimeError(f"Insufficient free GPU memory ({fields[3]} MiB < gate {required} MiB)")
    return {"index": gpu, "uuid": fields[1], "name": fields[2],
            "free_mib_before": float(fields[3]), "total_mib": float(fields[4]),
            "conservative_free_memory_gate_mib": required, "shared_gpu_allowed": True}


def build_model(matrix, spatial, groups, seed, native_class, torch):
    import numpy as np
    from sklearn.neighbors import kneighbors_graph
    if not np.isfinite(matrix).all() or matrix.min() < 0 or not np.isfinite(spatial).all():
        raise ValueError("Native input must be finite, nonnegative expression and finite coordinates")
    replicates = sorted(set(groups))
    indices = [np.flatnonzero(groups == group) for group in replicates]
    concatenated = np.concatenate(indices)
    if not np.array_equal(np.sort(concatenated), np.arange(len(matrix))):
        raise AssertionError("Replicate groups do not exactly partition frozen rows")
    edge_lists, global_edges = [], []
    for index in indices:
        graph = kneighbors_graph(spatial[index], n_neighbors=10, mode="connectivity",
                                 include_self=False, metric="euclidean").tocsr()
        if not np.all(np.diff(graph.indptr) == 10) or np.any(graph.diagonal()):
            raise AssertionError("Unexpected KNN10 degree/self edge")
        edge_lists.append([graph[row].indices.astype(np.int64) for row in range(len(index))])
        src, dst = graph.nonzero()
        global_edges.append(np.stack((index[src], index[dst]), axis=1))
    global_edges = np.concatenate(global_edges)
    cross_edges = int(np.count_nonzero(groups[global_edges[:, 0]] != groups[global_edges[:, 1]]))
    if cross_edges:
        raise AssertionError(f"Cross-section edges: {cross_edges}")
    context = {"device": "cuda:0", "dtype": torch.float32}
    obj = native_class(K=20, lambda_Sigma_x_inv=1e-6, power_Sigma_x_inv=2,
                       repli_list=replicates, context=context, context_Y=context)
    Ys = [matrix[index].copy() for index in indices]
    means = [float(value.sum(1).mean()) for value in Ys]
    if any(not math.isfinite(value) or value <= 0 for value in means):
        raise ValueError(f"Invalid replicate mean row sum: {means}")
    obj.Ys = [torch.tensor(20 * value / mean, **context) for value, mean in zip(Ys, means)]
    obj.Gs = [matrix.shape[1]] * len(replicates)
    obj.GG = matrix.shape[1]
    obj.Es = edge_lists
    obj.Es_isempty = [sum(map(len, edges)) == 0 for edges in edge_lists]
    if any(obj.Es_isempty):
        raise AssertionError("Spatial neighbour term must be active")
    return obj, concatenated, global_edges, {
        "directed_edges": int(len(global_edges)), "n_graph_batches": len(replicates),
        "cross_graph_batch_edges": cross_edges, "Es_isempty": obj.Es_isempty,
        "spatial_neighbour_term_active": True, "replicates": replicates,
        "global_edges_sha256": array_sha(global_edges), "replicate_mean_row_sums": means,
    }


def check_state(obj, torch):
    import numpy as np
    tensors = {"M": obj.M, "Sigma_x_inv": obj.Sigma_x_inv,
               **{f"Xs_{i}": value for i, value in enumerate(obj.Xs)},
               **{f"Ys_{i}": value for i, value in enumerate(obj.Ys)}}
    for name, value in tensors.items():
        if not torch.isfinite(value).all().item():
            raise FloatingPointError(f"Nonfinite native state: {name}")
        if value.device.type != "cuda" or value.device.index != 0:
            raise RuntimeError(f"CPU fallback/device mismatch for {name}: {value.device}")
    if not np.isfinite(obj.sigma_yxs).all() or np.any(np.asarray(obj.sigma_yxs) <= 0):
        raise FloatingPointError("Invalid native emission standard deviations")
    return {name: str(value.device) for name, value in tensors.items()}


def save_checkpoint(obj, torch, path, stage, iteration, frozen_hash, row_hash):
    def cpu(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {key: cpu(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [cpu(item) for item in value]
        return value
    import numpy as np
    values = {name: cpu(getattr(obj, name, None)) for name in (
        "M", "Xs", "Sigma_x_inv", "sigma_yxs", "prior_xs", "betas", "repli_list", "Q")}
    values.update(stage=stage, iteration=iteration, protocol_sha256=frozen_hash,
                  obs_names_sha256=row_hash, native_source_manifest=source_manifest(),
                  numpy_random_state=np.random.get_state(), python_random_state=random.getstate(),
                  torch_rng_state=torch.get_rng_state(), cuda_rng_state=torch.cuda.get_rng_state(),
                  optimizer_Sigma_x_inv=cpu(obj.optimizer_Sigma_x_inv.state_dict())
                  if obj.optimizer_Sigma_x_inv is not None else None,
                  resume_supported=False, contains_expression=False)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(values, temporary)
    temporary.replace(path)


def prepare(dataset):
    check_packages()
    frozen = contract()
    for name, record in frozen["input_files"].items():
        if file_sha(record["path"]) != record["sha256"]:
            raise RuntimeError(f"{name}: source no longer matches frozen historical input")
    freeze_json(PROTOCOL_DIR / "protocol.json", frozen)
    freeze_json(PROTOCOL_DIR / "env-spec.json", environment_spec())
    freeze_json(PROTOCOL_DIR / "planned_runs.json", [
        {"dataset": name, "seed": seed, "status_at_freeze": "planned",
         "attempt_policy": "one native run; no automatic numerical retries"}
        for name in ("WB", "CosMx") for seed in range(10)])
    matrix, spatial, groups, obs, var, metadata = load_data(dataset)
    if not __import__("numpy").isfinite(matrix).all() or matrix.min() < 0:
        raise ValueError("Prepared expression must be finite and nonnegative")
    freeze_json(PROTOCOL_DIR / f"input_{dataset}.json", metadata)
    print("SPICEMIX_PREPARED", json.dumps({"dataset": dataset, "shape": list(matrix.shape),
          "protocol_sha256": canonical_sha(frozen), "env_spec_hash": canonical_sha(environment_spec())[:8],
          "metadata": metadata}, sort_keys=True), flush=True)


def run(args):
    started = time.perf_counter()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = (RESULT / "witness" / args.dataset / f"seed_{args.seed}_gpu_{args.gpu}_{stamp}"
                 if args.phase == "witness" else RESULT / "runs" / args.dataset / f"seed_{args.seed}")
    if directory.exists():
        raise RuntimeError(f"Existing attempt preserved; refusing rerun/overwrite: {directory}")
    directory.mkdir(parents=True)
    receipt = {"protocol_version": VERSION, "phase": args.phase, "dataset": args.dataset,
               "seed": args.seed, "gpu_physical": args.gpu, "started_utc": utc(),
               "status": "running", "pid": os.getpid(), "argv": sys.argv,
               "executable": sys.executable, "run_directory": str(directory),
               "runner_sha256": file_sha(__file__), "completed_nonspatial_iterations": 0,
               "completed_spatial_iterations": 0, "source_or_environment_modified": False}
    write_json(directory / "receipt.json", receipt)
    obj = torch = None
    stage, iteration, frozen_hash, row_hash = "preflight", 0, None, None
    history = []
    error = None
    def interrupted(signum, frame):
        raise InterruptedError(f"Received signal {signum}; preserving current attempt")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        frozen = check_contract(args.dataset, check_input=(args.phase == "train"))
        frozen_hash = canonical_sha(frozen)
        receipt.update(protocol_sha256=frozen_hash, packages=check_packages(),
                       native_source_manifest=frozen["native_and_provenance_sources"],
                       parameters=parameters(args.dataset), gpu_preflight=gpu_preflight(args.gpu, args.phase, args.dataset))
        import numpy as np
        import torch as torch_module
        from model import SpiceMix
        torch = torch_module
        torch.set_num_threads(4)
        torch.set_num_interop_threads(4)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one visible CUDA device required; CPU fallback forbidden")
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats()
        receipt.update(torch_version=torch.__version__, torch_cuda_version=torch.version.cuda,
                       gpu_name=torch.cuda.get_device_name(0), torch_threads=torch.get_num_threads(),
                       cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"])
        stage = "input_load"
        values = synthetic_data(args.dataset) if args.phase == "witness" else load_data(args.dataset)
        matrix, spatial, groups, obs, var, metadata = values
        row_hash = array_sha(obs)
        if args.phase == "train":
            expected_metadata = json.loads((PROTOCOL_DIR / f"input_{args.dataset}.json").read_text())
            if metadata != expected_metadata:
                raise RuntimeError("Prepared expression/coordinates/groups/rows changed")
        receipt["input"] = metadata
        np.save(directory / "obs_names.npy", obs, allow_pickle=False)
        np.save(directory / "var_names.npy", var, allow_pickle=False)
        np.save(directory / "graph_groups.npy", groups.astype(str), allow_pickle=False)
        stage = "graph_and_model_setup"
        obj, grouped_rows, edges, graph_metadata = build_model(matrix, spatial, groups, args.seed, SpiceMix, torch)
        del matrix, spatial
        np.save(directory / "grouped_row_positions.npy", grouped_rows, allow_pickle=False)
        np.save(directory / "graph_edges.npy", edges, allow_pickle=False)
        receipt["graph"] = graph_metadata
        stage = "native_initialization"
        obj.initialize(method="kmeans", random_state=args.seed)
        receipt["initial_devices"] = check_state(obj, torch)
        initial_M = obj.M.detach().clone()
        initial_Xs = [value.detach().clone() for value in obj.Xs]
        save_checkpoint(obj, torch, directory / "checkpoint_initial.pt", stage, 0, frozen_hash, row_hash)
        stage = "nonspatial"
        nonspatial_n = 1 if args.phase == "witness" else 10
        spatial_n = 1 if args.phase == "witness" else 100
        for iteration in range(nonspatial_n):
            obj.estimate_weights(iteration, use_spatial=[False] * obj.num_repli)
            obj.estimate_parameters(iteration, use_spatial=[False] * obj.num_repli)
            check_state(obj, torch)
            receipt["completed_nonspatial_iterations"] = iteration + 1
            history.append({"stage": stage, "iteration": iteration + 1, "Q": None,
                            "Q_status": "native nonspatial Q contains NaN spatial placeholder", "utc": utc()})
            save_checkpoint(obj, torch, directory / "checkpoint_latest.pt", stage, iteration + 1, frozen_hash, row_hash)
            write_json(directory / "progress.json", {"history": history, "status": "running"})
            write_json(directory / "receipt.json", receipt)
        stage = "spatial_reinitialization"
        obj.initialize_Sigma_x_inv()
        check_state(obj, torch)
        stage = "spatial"
        for iteration in range(1, spatial_n + 1):
            obj.estimate_parameters(iteration, use_spatial=[True] * obj.num_repli)
            obj.estimate_weights(iteration, use_spatial=[True] * obj.num_repli)
            devices = check_state(obj, torch)
            if not math.isfinite(float(obj.Q)):
                raise FloatingPointError("Nonfinite native spatial objective")
            receipt["completed_spatial_iterations"] = iteration
            history.append({"stage": stage, "iteration": iteration, "Q": float(obj.Q), "utc": utc()})
            save_checkpoint(obj, torch, directory / "checkpoint_latest.pt", stage, iteration, frozen_hash, row_hash)
            write_json(directory / "progress.json", {"history": history, "status": "running"})
            write_json(directory / "receipt.json", receipt)
        stage = "export"
        grouped = torch.cat(obj.Xs).detach().cpu().numpy()
        embedding = np.empty((len(obs), 20), dtype=np.float32)
        embedding[grouped_rows] = grouped
        if not np.array_equal(embedding[grouped_rows], grouped):
            raise AssertionError("Output scatter does not reproduce grouped latent states")
        if not np.isfinite(embedding).all():
            raise FloatingPointError("Nonfinite exported embedding")
        delta_M = float((obj.M - initial_M).abs().max().item())
        delta_X = max(float((after - before).abs().max().item()) for after, before in zip(obj.Xs, initial_Xs))
        if max(delta_M, delta_X) <= 0:
            raise AssertionError("No actual native parameter/latent-state update")
        np.save(directory / "embedding.npy", embedding, allow_pickle=False)
        torch.cuda.synchronize()
        receipt.update(status="PASS" if args.phase == "witness" else "completed",
                       output={"path": str(directory / "embedding.npy"), "shape": list(embedding.shape),
                               "finite": True, "sha256": file_sha(directory / "embedding.npy")},
                       obs_names_sha256=row_hash, checkpoint=str(directory / "checkpoint_latest.pt"),
                       devices=devices, max_M_change=delta_M, max_X_change=delta_X,
                       grouped_order_matches_frozen=bool(np.array_equal(grouped_rows, np.arange(len(obs)))),
                       output_row_scatter_verified=True, final_spatial_Q=float(obj.Q),
                       native_convergence_claim=False,
                       scientific_performance_claim=False,
                       checkpoint_sha256=file_sha(directory / "checkpoint_latest.pt"))
    except BaseException as caught:
        error = caught
        traceback.print_exc()
        receipt.update(status="FAIL" if args.phase == "witness" else "failed",
                       error_type=type(caught).__name__, error=repr(caught),
                       traceback=traceback.format_exc(), failure_stage=stage, failure_iteration=iteration)
        if obj is not None and torch is not None:
            try:
                save_checkpoint(obj, torch, directory / "checkpoint_failed.pt", stage, iteration, frozen_hash, row_hash)
                receipt["failed_checkpoint"] = str(directory / "checkpoint_failed.pt")
            except BaseException as checkpoint_error:
                receipt["checkpoint_error"] = repr(checkpoint_error)
    finally:
        receipt.update(finished_utc=utc(), elapsed_seconds=time.perf_counter() - started,
                       peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        if torch is not None and torch.cuda.is_initialized():
            receipt.update(torch_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                           torch_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
        write_json(directory / "receipt.json", receipt)
        write_json(directory / "progress.json", {"history": history, "status": receipt["status"]})
    sentinel = ("SPICEMIX_GPU_MODEL_WITNESS_PASS" if args.phase == "witness" else "SPICEMIX_TRAIN_COMPLETE") if error is None else "SPICEMIX_ATTEMPT_FAILED"
    print(sentinel, json.dumps({"status": receipt["status"], "receipt": str(directory / "receipt.json"),
                               "elapsed_seconds": receipt["elapsed_seconds"],
                               "output": receipt.get("output"), "error": receipt.get("error")}, sort_keys=True), flush=True)
    return 0 if error is None else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("WB", "CosMx"))
    parser.add_argument("--seed", type=int, choices=range(10), default=0)
    parser.add_argument("--gpu", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--phase", choices=("prepare", "witness", "train"), default="train")
    args = parser.parse_args()
    # Only read existing native/runtime code. All writes remain in RESULT.
    sys.path.insert(0, str(RUNTIME))
    sys.path.insert(0, str(NATIVE))
    if args.phase == "prepare":
        prepare(args.dataset)
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
