#!/usr/bin/env python
"""Fresh-process GraphST runtime replicate for its final-roster datasets."""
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

from benchmark_definitions import DATASETS, METHODS_BY_DATASET, frozen_parameters, output_widths
from common import (
    ContentionMonitor, Phase, atomic_save_npy, base_receipt, complete_receipt,
    completed_output_is_valid, configure_cpu_affinity, configure_torch_threads,
    embedding_paths, ensure_result_dirs, freeze_implementation_sources,
    implementation_code_manifest, package_versions,
    preflight_gpu, receipt_path, refuse_existing_partial, set_thread_environment,
    synchronize_cuda, validate_embedding,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(ds for ds in DATASETS if "GraphST" in METHODS_BY_DATASET[ds]))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--gpu", required=True, type=int, choices=(2, 3, 4))
    parser.add_argument("--evidence-tier", choices=("formal", "observed"), default="formal")
    parser.add_argument("--allow-contended", action="store_true")
    parser.add_argument("--contract-only", action="store_true")
    return parser.parse_args()


def transform_coordinates(adata, batch_key: str, mode: str) -> dict:
    import numpy as np

    groups = adata.obs[batch_key].astype(str).to_numpy()
    levels = list(adata.obs[batch_key].astype(str).unique())
    spatial = np.asarray(adata.obsm["spatial"], dtype=np.float64).copy()
    if mode == "batch_unique_0_minus_5000_and_unique_2_plus_5000_all_axes":
        if len(levels) != 3:
            raise RuntimeError(f"historical MTG transform expects three ordered batches, got {levels}")
        spatial[groups == levels[0]] -= 5_000.0
        spatial[groups == levels[2]] += 5_000.0
        detail = {"mode": mode, "ordered_batches": levels, "offset": 5_000.0, "axes": "all"}
    elif mode in {"none_per_graph_batch_fit", "none_historical_global_fit"}:
        detail = {"mode": mode, "ordered_batches": levels}
    else:
        raise ValueError(f"unknown GraphST coordinate transform {mode!r}")
    adata.obsm["spatial"] = spatial
    return detail


def main() -> None:
    args = arguments()
    method = "GraphST"
    parameters = frozen_parameters(args.dataset, method, args.seed)
    if args.contract_only:
        print(json.dumps(parameters, indent=2, sort_keys=True)); return
    if args.allow_contended != (args.evidence_tier == "observed"):
        raise ValueError("observed mode requires both --allow-contended and --evidence-tier observed")
    configure_cpu_affinity(args.evidence_tier)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    set_thread_environment(); ensure_result_dirs()
    if completed_output_is_valid(args.dataset, method, args.seed, args.evidence_tier):
        print(f"complete {method} {args.dataset} seed {args.seed}; skip", flush=True); return
    refuse_existing_partial(args.dataset, method, args.seed, args.evidence_tier)

    outputs = embedding_paths(args.dataset, method, args.seed, args.evidence_tier)
    destination = receipt_path(args.dataset, method, args.seed, args.evidence_tier)
    receipt = base_receipt(args.dataset, method, args.seed, sys.argv, args.gpu, args.evidence_tier, args.allow_contended, Path(__file__).resolve())
    preflight_gpu(receipt)
    monitor = ContentionMonitor(args.gpu); error = None; pipeline_seconds = None; torch_module = None
    with monitor:
        try:
            with Phase(receipt, "imports"):
                import numpy as np
                import scanpy as sc
                import torch
                from GraphST.GraphST import GraphST
                from data_loader import describe_loaded, load_dataset
                torch_module = torch
                configure_torch_threads(torch)
                graphst_source = Path(sys.modules[GraphST.__module__].__file__).resolve()
                freeze_implementation_sources(receipt, (graphst_source.parent,))
            with Phase(receipt, "input_load"):
                adata = load_dataset(args.dataset)
            receipt["input_loaded"] = describe_loaded(adata, args.dataset)
            synchronize_cuda(torch); pipeline_started = time.perf_counter()
            with Phase(receipt, "preprocessing", torch):
                if parameters["input_layer"] is not None:
                    adata.X = adata.layers[parameters["input_layer"]].copy()
                if parameters["normalize_total"]:
                    normalize_kwargs = {}
                    if parameters["normalize_total_target_sum"] is not None:
                        normalize_kwargs["target_sum"] = parameters["normalize_total_target_sum"]
                    sc.pp.normalize_total(adata, **normalize_kwargs)
                    sc.pp.log1p(adata)
                pre_hvg_n_vars = int(adata.n_vars)
                if parameters["highly_variable_n_top"] is not None:
                    sc.pp.highly_variable_genes(
                        adata,
                        n_top_genes=parameters["highly_variable_n_top"],
                        subset=parameters["hvg_subset_before_model"],
                    )
                else:
                    adata.var["highly_variable"] = True
                post_hvg_n_vars = int(adata.n_vars)
                coordinate_detail = transform_coordinates(
                    adata, parameters["graph_batch_key"], parameters["coordinate_transform"]
                )
                groups = adata.obs[parameters["graph_batch_key"]].astype(str).to_numpy()
                levels = sorted(set(groups))
            torch.cuda.reset_peak_memory_stats()
            directed_edges = 0
            cross_edges = 0
            if parameters["fit_scope"] == "one_independent_model_per_graph_batch_and_scatter":
                expected_width = output_widths(args.dataset, method)[0]
                embedding = np.empty((adata.n_obs, expected_width), dtype=np.float32)
                assigned = np.zeros(adata.n_obs, dtype=bool)
                setup_seconds = 0.0
                fit_seconds = 0.0
                inference_seconds = 0.0
                for level in levels:
                    index = np.flatnonzero(groups == level)
                    sub = adata[index].copy()
                    synchronize_cuda(torch); started = time.perf_counter()
                    model = GraphST(
                        sub,
                        device=torch.device("cuda:0"),
                        random_seed=args.seed,
                        datatype=parameters["datatype"],
                        epochs=parameters["epochs"],
                    )
                    synchronize_cuda(torch); setup_seconds += time.perf_counter() - started
                    adjacency = np.asarray(model.adata.obsm["graph_neigh"])
                    directed_edges += int(np.count_nonzero(adjacency))
                    synchronize_cuda(torch); started = time.perf_counter()
                    trained = model.train()
                    synchronize_cuda(torch); fit_seconds += time.perf_counter() - started
                    started = time.perf_counter()
                    value = validate_embedding(trained.obsm["emb"], len(index), f"{method}/{level}")
                    if value.shape[1] != expected_width:
                        raise ValueError(f"GraphST width {value.shape[1]}, expected {expected_width}")
                    embedding[index] = value
                    assigned[index] = True
                    inference_seconds += time.perf_counter() - started
                    del sub, model, trained, adjacency, value
                    torch.cuda.empty_cache()
                if not assigned.all():
                    raise RuntimeError("GraphST per-batch scatter left unassigned rows")
                receipt["phases_seconds"].update(
                    graph_and_model_initialization=setup_seconds,
                    fit=fit_seconds,
                    inference=inference_seconds,
                )
            elif parameters["fit_scope"] == "one_historical_global_model":
                with Phase(receipt, "graph_and_model_initialization", torch):
                    model = GraphST(
                        adata,
                        device=torch.device("cuda:0"),
                        random_seed=args.seed,
                        datatype=parameters["datatype"],
                        epochs=parameters["epochs"],
                    )
                    adjacency = np.asarray(model.adata.obsm["graph_neigh"])
                    row, column = np.nonzero(adjacency)
                    directed_edges = int(len(row))
                    model_groups = model.adata.obs[parameters["graph_batch_key"]].astype(str).to_numpy()
                    cross_edges = int(np.sum(model_groups[row] != model_groups[column]))
                    if parameters["coordinate_transform"].startswith("batch_unique") and cross_edges:
                        raise RuntimeError(f"GraphST constructed {cross_edges} cross-batch edges after MTG transform")
                with Phase(receipt, "fit", torch):
                    trained = model.train()
                with Phase(receipt, "inference", torch):
                    embedding = validate_embedding(trained.obsm["emb"], adata.n_obs, method)
                    expected_width = output_widths(args.dataset, method)[0]
                    if embedding.shape[1] != expected_width:
                        raise ValueError(f"GraphST width {embedding.shape[1]}, expected {expected_width}")
            else:
                raise ValueError(parameters["fit_scope"])
            with Phase(receipt, "save", torch):
                atomic_save_npy(outputs[0], embedding)
            synchronize_cuda(torch); pipeline_seconds = time.perf_counter() - pipeline_started
            receipt.update(
                packages=package_versions(("anndata", "GraphST", "numpy", "scanpy", "torch")),
                implementation_module=str(graphst_source),
                graph={
                    "directed_edges": directed_edges,
                    "cross_graph_batch_edges": cross_edges,
                    "n_graph_batches": len(levels),
                    "coordinate_transform": coordinate_detail,
                    "fit_scope": parameters["fit_scope"],
                },
                hvg_materialization={
                    "n_top": parameters["highly_variable_n_top"],
                    "hvg_subset_before_model": parameters["hvg_subset_before_model"],
                    "pre_hvg_n_vars": pre_hvg_n_vars,
                    "post_hvg_n_vars": post_hvg_n_vars,
                },
            )
        except BaseException as caught:
            error = caught; traceback.print_exc()
    complete_receipt(receipt, destination, outputs, monitor=monitor, process_started=PROCESS_STARTED, pipeline_seconds=pipeline_seconds, error=error, torch_module=torch_module)
    if error is not None: raise SystemExit(1)


if __name__ == "__main__": main()
