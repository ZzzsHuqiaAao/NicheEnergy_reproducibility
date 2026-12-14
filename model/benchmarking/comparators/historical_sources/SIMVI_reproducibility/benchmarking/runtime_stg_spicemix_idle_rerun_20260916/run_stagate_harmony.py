#!/usr/bin/env python
"""Fresh-process STAGATE or staged end-to-end STAGATE+Harmony timing."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path


PROCESS_STARTED = time.perf_counter()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "4"

from benchmark_definitions import DATASETS, frozen_parameters
from common import (
    ContentionMonitor, Phase, atomic_save_npy, base_receipt, complete_receipt,
    completed_output_is_valid, configure_cpu_affinity, configure_torch_threads,
    embedding_paths, ensure_result_dirs, freeze_implementation_sources,
    implementation_code_manifest, package_versions,
    preflight_gpu, receipt_path, refuse_existing_partial, set_thread_environment,
    sha256_file, synchronize_cuda, validate_embedding,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    parser.add_argument("--method", required=True, choices=("STAGATE", "STAGATE+Harmony"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--gpu", required=True, type=int, choices=(2, 3, 4))
    parser.add_argument("--evidence-tier", choices=("formal", "observed"), default="formal")
    parser.add_argument("--allow-contended", action="store_true")
    parser.add_argument("--contract-only", action="store_true")
    return parser.parse_args()


def transform_coordinates(adata, batch_key: str, mode: str) -> dict:
    import numpy as np

    groups = adata.obs[batch_key].astype(str).to_numpy()
    ordered_levels = list(adata.obs[batch_key].astype(str).unique())
    spatial = np.asarray(adata.obsm["spatial"], dtype=np.float64).copy()
    if mode == "batch_unique_0_minus_5000_and_unique_2_plus_5000_all_axes":
        if len(ordered_levels) != 3:
            raise RuntimeError(f"historical MTG transform expects three ordered batches, got {ordered_levels}")
        spatial[groups == ordered_levels[0]] -= 5_000.0
        spatial[groups == ordered_levels[2]] += 5_000.0
        detail = {"mode": mode, "ordered_batches": ordered_levels, "offset": 5_000.0, "axes": "all"}
    elif mode == "deterministic_dynamic_x_tiling":
        levels = sorted(set(groups))
        span = float(np.ptp(spatial, axis=0).max())
        gap = span * 3.0 + 1_000.0
        for index, level in enumerate(levels):
            mask = groups == level
            spatial[mask, 0] = spatial[mask, 0] - spatial[mask, 0].min() + index * gap
        detail = {"mode": mode, "ordered_batches": levels, "tile_span": gap, "axis": "x"}
    elif mode == "none_historical_global_fit":
        detail = {"mode": mode, "ordered_batches": ordered_levels}
    else:
        raise ValueError(f"unknown STAGATE coordinate transform {mode!r}")
    adata.obsm["spatial"] = spatial
    return detail


def run_stagate(args, receipt, adata, outputs):
    import numpy as np
    import scanpy as sc
    import torch
    import STAGATE_pyG

    parameters = receipt["parameters"]
    configure_torch_threads(torch)
    stagate_root = Path(STAGATE_pyG.__file__).resolve().parent
    freeze_implementation_sources(receipt, (stagate_root,))
    synchronize_cuda(torch); started = time.perf_counter()
    with Phase(receipt, "preprocessing", torch):
        if parameters["input_layer"] is not None:
            adata.X = adata.layers[parameters["input_layer"]].copy()
        if parameters["normalize_total"]:
            normalize_kwargs = {}
            if parameters["normalize_total_target_sum"] is not None:
                normalize_kwargs["target_sum"] = parameters["normalize_total_target_sum"]
            sc.pp.normalize_total(adata, **normalize_kwargs)
            sc.pp.log1p(adata)
        coordinate_detail = transform_coordinates(
            adata, parameters["graph_batch_key"], parameters["coordinate_transform"]
        )
    with Phase(receipt, "graph_construction", torch):
        STAGATE_pyG.Cal_Spatial_Net(
            adata, k_cutoff=parameters["k_cutoff"], model=parameters["graph_model"]
        )
        network = adata.uns["Spatial_Net"]
        group_by_name = adata.obs[parameters["graph_batch_key"]].astype(str).to_dict()
        left = network["Cell1"].map(group_by_name)
        right = network["Cell2"].map(group_by_name)
        if left.isna().any() or right.isna().any():
            raise RuntimeError("STAGATE graph contains an unresolved cell identifier")
        cross_edges = int(np.sum(left.to_numpy() != right.to_numpy()))
        if parameters["coordinate_transform"] != "none_historical_global_fit" and cross_edges:
            raise RuntimeError(f"STAGATE graph contains {cross_edges} cross-batch edges")
    torch.cuda.reset_peak_memory_stats()
    with Phase(receipt, "model_initialization", torch):
        # train_STAGATE constructs the model internally; this phase records the
        # explicit handoff and leaves all optimization in the fit phase.
        key = f"runtime_STAGATE_{args.seed}"
    with Phase(receipt, "fit", torch):
        trained = STAGATE_pyG.train_STAGATE(
            adata,
            hidden_dims=parameters["hidden_dims"],
            n_epochs=parameters["n_epochs"],
            key_added=key,
            random_seed=args.seed,
            device=torch.device("cuda:0"),
        )
    with Phase(receipt, "inference", torch):
        embedding = validate_embedding(trained.obsm[key], adata.n_obs, "STAGATE")
        if embedding.shape[1] != 30:
            raise ValueError(f"STAGATE width {embedding.shape[1]}, expected 30")
    with Phase(receipt, "save", torch):
        atomic_save_npy(outputs[0], embedding)
    synchronize_cuda(torch)
    receipt.update(
        packages=package_versions(("anndata", "numpy", "scanpy", "torch", "torch-geometric")),
        implementation_module=STAGATE_pyG.__file__,
        graph={
            "directed_edges": int(len(network)),
            "cross_graph_batch_edges": cross_edges,
            "n_graph_batches": len(set(group_by_name.values())),
            "coordinate_transform": coordinate_detail,
        },
    )
    return time.perf_counter() - started, torch


def run_stagate_harmony(args, receipt, adata, outputs):
    import harmonypy
    import numpy as np
    import torch

    parent_path = receipt_path(args.dataset, "STAGATE", args.seed, args.evidence_tier)
    parent_output = embedding_paths(args.dataset, "STAGATE", args.seed, args.evidence_tier)[0]
    if not completed_output_is_valid(args.dataset, "STAGATE", args.seed, args.evidence_tier):
        raise RuntimeError(f"STAGATE+Harmony requires matching parent {parent_path}")
    parent = json.loads(parent_path.read_text())
    parameters = receipt["parameters"]
    configure_torch_threads(torch)
    harmony_root = Path(harmonypy.__file__).resolve().parent
    freeze_implementation_sources(receipt, (harmony_root, torch.__file__))
    synchronize_cuda(torch); started = time.perf_counter()
    with Phase(receipt, "load_parent_stagate", torch):
        embedding = validate_embedding(np.load(parent_output, allow_pickle=False), adata.n_obs, "parent STAGATE")
    with Phase(receipt, "fit", torch):
        harmony = harmonypy.run_harmony(
            embedding,
            adata.obs,
            [parameters["batch_key"]],
            random_state=parameters["harmony_random_state"],
            device=parameters["harmony_device"],
        )
        corrected = np.asarray(harmony.Z_corr)
        if corrected.shape[0] != adata.n_obs and corrected.shape[1] == adata.n_obs:
            corrected = corrected.T
        corrected = validate_embedding(corrected, adata.n_obs, "STAGATE+Harmony")
    with Phase(receipt, "save", torch):
        atomic_save_npy(outputs[0], corrected)
    synchronize_cuda(torch); incremental = time.perf_counter() - started
    parent_seconds = parent.get("representation_pipeline_seconds")
    if not isinstance(parent_seconds, (int, float)):
        raise RuntimeError("parent STAGATE receipt lacks representation_pipeline_seconds")
    parent_fit = parent.get("fit_seconds")
    parent_cold = parent.get("cold_start_plus_pipeline_seconds")
    harmony_fit = receipt.get("phases_seconds", {}).get("fit")
    if (
        not isinstance(parent_fit, (int, float))
        or not isinstance(parent_cold, (int, float))
        or not isinstance(harmony_fit, (int, float))
    ):
        raise RuntimeError("compound fit ledger is incomplete")
    receipt.update(
        device_class="gpu_end_to_end",
        packages=package_versions(("anndata", "harmonypy", "numpy", "torch")),
        implementation_module=harmonypy.__file__,
        parent_method="STAGATE",
        parent_receipt=str(parent_path),
        parent_receipt_sha256=sha256_file(parent_path),
        parent_output_sha256=sha256_file(parent_output),
        parent_evidence_tier=parent.get("evidence_tier"),
        parent_formal_eligible=bool(parent.get("formal_eligible")),
        parent_stagate_seconds=float(parent_seconds),
        parent_cold_start_plus_pipeline_seconds=float(parent_cold),
        harmony_random_state=parameters["harmony_random_state"],
        harmony_seed_semantics=parameters["harmony_seed_semantics"],
        harmony_device=parameters["harmony_device"],
        incremental_seconds=incremental,
        end_to_end_seconds=float(parent_seconds) + incremental,
        end_to_end_fit_seconds=float(parent_fit) + float(harmony_fit),
    )
    return float(parent_seconds) + incremental, torch


def main() -> None:
    args = arguments(); parameters = frozen_parameters(args.dataset, args.method, args.seed)
    if args.contract_only:
        print(json.dumps(parameters, indent=2, sort_keys=True)); return
    if args.allow_contended != (args.evidence_tier == "observed"):
        raise ValueError("observed mode requires both --allow-contended and --evidence-tier observed")
    configure_cpu_affinity(args.evidence_tier)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    set_thread_environment(); ensure_result_dirs()
    if completed_output_is_valid(args.dataset, args.method, args.seed, args.evidence_tier):
        print(f"complete {args.method} {args.dataset} seed {args.seed}; skip", flush=True); return
    refuse_existing_partial(args.dataset, args.method, args.seed, args.evidence_tier)
    outputs = embedding_paths(args.dataset, args.method, args.seed, args.evidence_tier)
    destination = receipt_path(args.dataset, args.method, args.seed, args.evidence_tier)
    receipt = base_receipt(args.dataset, args.method, args.seed, sys.argv, args.gpu, args.evidence_tier, args.allow_contended, Path(__file__).resolve())
    preflight_gpu(receipt)
    monitor = ContentionMonitor(args.gpu); error = None; pipeline_seconds = None; torch_module = None
    with monitor:
        try:
            with Phase(receipt, "input_load"):
                from data_loader import describe_loaded, load_dataset
                adata = load_dataset(args.dataset)
            receipt["input_loaded"] = describe_loaded(adata, args.dataset)
            if args.method == "STAGATE":
                pipeline_seconds, torch_module = run_stagate(args, receipt, adata, outputs)
            else:
                pipeline_seconds, torch_module = run_stagate_harmony(args, receipt, adata, outputs)
        except BaseException as caught:
            error = caught; traceback.print_exc()
    complete_receipt(receipt, destination, outputs, monitor=monitor, process_started=PROCESS_STARTED, pipeline_seconds=pipeline_seconds, error=error, torch_module=torch_module)
    if error is not None: raise SystemExit(1)


if __name__ == "__main__": main()
