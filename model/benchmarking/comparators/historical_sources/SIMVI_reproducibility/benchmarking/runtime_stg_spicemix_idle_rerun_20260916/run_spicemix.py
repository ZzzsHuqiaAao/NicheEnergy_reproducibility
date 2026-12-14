#!/usr/bin/env python
"""Fresh-process native SpiceMix runtime replicate."""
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

from benchmark_definitions import DATASETS, METHODS_BY_DATASET, REPRO, frozen_parameters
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
    parser.add_argument("--dataset", required=True, choices=tuple(ds for ds in DATASETS if "SpiceMix" in METHODS_BY_DATASET[ds]))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--gpu", required=True, type=int, choices=(2, 3, 4))
    parser.add_argument("--evidence-tier", choices=("formal", "observed"), default="formal")
    parser.add_argument("--allow-contended", action="store_true")
    parser.add_argument("--contract-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = arguments(); method = "SpiceMix"; parameters = frozen_parameters(args.dataset, method, args.seed)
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
                sys.path.insert(0, str(REPRO / "benchmarking/spicemix"))
                import numpy as np
                import scanpy as sc
                import torch
                from model import SpiceMix
                from pytorch_lightning.utilities.seed import seed_everything
                from sklearn.neighbors import kneighbors_graph
                from data_loader import describe_loaded, load_dataset
                torch_module = torch
                configure_torch_threads(torch)
                freeze_implementation_sources(
                    receipt, (REPRO / "benchmarking/spicemix",)
                )
            with Phase(receipt, "input_load"):
                adata = load_dataset(args.dataset)
            receipt["input_loaded"] = describe_loaded(adata, args.dataset)
            synchronize_cuda(torch); pipeline_started = time.perf_counter()
            seed_everything(args.seed, workers=True); torch.cuda.reset_peak_memory_stats()
            with Phase(receipt, "preprocessing_and_replicate_split", torch):
                if parameters["input_layer"] is not None:
                    adata.X = adata.layers[parameters["input_layer"]].copy()
                if parameters["normalize_total"]:
                    normalize_kwargs = {}
                    if parameters["normalize_total_target_sum"] is not None:
                        normalize_kwargs["target_sum"] = parameters["normalize_total_target_sum"]
                    sc.pp.normalize_total(adata, **normalize_kwargs)
                    sc.pp.log1p(adata)
                groups = adata.obs[parameters["graph_batch_key"]].astype(str).to_numpy()
                replicates = sorted(set(groups))
                if parameters["coordinate_transform"].startswith("batch_unique"):
                    ordered = list(adata.obs[parameters["graph_batch_key"]].astype(str).unique())
                    if len(ordered) != 3:
                        raise RuntimeError(f"historical MTG transform expects three batches, got {ordered}")
                    transformed = np.asarray(adata.obsm["spatial"], dtype=np.float64).copy()
                    transformed[groups == ordered[0]] -= 5_000.0
                    transformed[groups == ordered[2]] += 5_000.0
                    adata.obsm["spatial"] = transformed
                indices = [np.flatnonzero(groups == replicate) for replicate in replicates]
                concatenated = np.concatenate(indices)
                if not np.array_equal(np.sort(concatenated), np.arange(adata.n_obs)):
                    raise RuntimeError("SpiceMix replicates do not partition rows")
                spatial = np.asarray(adata.obsm["spatial"], dtype=np.float64)
                matrix = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
                matrix = np.asarray(matrix, dtype=np.float32)
                Ys = [matrix[index].copy() for index in indices]
            with Phase(receipt, "graph_construction", torch):
                edge_lists = []
                directed_edges = 0
                for index in indices:
                    graph = kneighbors_graph(
                        spatial[index], n_neighbors=parameters["n_neighbors"],
                        mode="connectivity", include_self=False,
                    ).tocsr()
                    edges = [graph[row].indices.astype(np.int64) for row in range(graph.shape[0])]
                    edge_lists.append(edges); directed_edges += int(graph.nnz)
            context = {"device": "cuda:0", "dtype": torch.float32}
            with Phase(receipt, "model_initialization", torch):
                obj = SpiceMix(
                    K=parameters["K"],
                    lambda_Sigma_x_inv=parameters["lambda_Sigma_x_inv"],
                    power_Sigma_x_inv=parameters["power_Sigma_x_inv"],
                    repli_list=replicates,
                    context=context,
                    context_Y=context,
                )
                row_means = [float(value.sum(1).mean()) for value in Ys]
                if any(not np.isfinite(value) or value <= 0 for value in row_means):
                    raise ValueError(f"invalid SpiceMix replicate row means: {row_means}")
                obj.Ys = [parameters["K"] * value / mean for value, mean in zip(Ys, row_means)]
                obj.Gs = [adata.n_vars for _ in replicates]; obj.GG = adata.n_vars
                obj.Ys = [torch.tensor(value, **context) for value in obj.Ys]
                obj.Es = edge_lists
                if parameters["Es_isempty_rule"] != "derive_from_actual_edge_lists":
                    raise RuntimeError(f"unexpected primary SpiceMix rule: {parameters['Es_isempty_rule']}")
                obj.Es_isempty = [sum(map(len, edges)) == 0 for edges in edge_lists]
                if any(obj.Es_isempty):
                    raise RuntimeError("corrected-current SpiceMix found an empty spatial edge list")
                obj.initialize(method=parameters["initialization"], random_state=args.seed)
            with Phase(receipt, "fit", torch):
                for iteration in range(parameters["nonspatial_iterations"]):
                    obj.estimate_weights(iteration, use_spatial=[False] * obj.num_repli)
                    obj.estimate_parameters(iteration, use_spatial=[False] * obj.num_repli)
                obj.initialize_Sigma_x_inv()
                for iteration in range(1, parameters["spatial_iterations"] + 1):
                    obj.estimate_parameters(iteration, use_spatial=[True] * obj.num_repli)
                    obj.estimate_weights(iteration, use_spatial=[True] * obj.num_repli)
            with Phase(receipt, "inference_and_row_handling", torch):
                grouped = torch.cat(obj.Xs).detach().cpu().numpy()
                grouped_order_matches_frozen = bool(
                    np.array_equal(concatenated, np.arange(adata.n_obs))
                )
                if parameters["output_row_semantics"] == "scatter_grouped_output_to_frozen_rows":
                    embedding = np.empty((adata.n_obs, parameters["K"]), dtype=np.float32)
                    embedding[concatenated] = grouped
                else:
                    raise ValueError(parameters["output_row_semantics"])
                embedding = validate_embedding(embedding, adata.n_obs, method)
            with Phase(receipt, "save", torch):
                atomic_save_npy(outputs[0], embedding)
            synchronize_cuda(torch); pipeline_seconds = time.perf_counter() - pipeline_started
            receipt.update(
                packages=package_versions(("anndata", "numpy", "scanpy", "scikit-learn", "torch")),
                implementation_module=sys.modules[SpiceMix.__module__].__file__,
                graph={
                    "directed_edges": directed_edges,
                    "cross_graph_batch_edges": 0,
                    "n_graph_batches": len(replicates),
                    "coordinate_transform": parameters["coordinate_transform"],
                },
                spatial_neighbour_term_active=True,
                output_row_semantics=parameters["output_row_semantics"],
                grouped_order_matches_frozen_order=grouped_order_matches_frozen,
                historical_benchmark_limitation=parameters["historical_limitation"],
            )
        except BaseException as caught:
            error = caught; traceback.print_exc()
    complete_receipt(receipt, destination, outputs, monitor=monitor, process_started=PROCESS_STARTED, pipeline_seconds=pipeline_seconds, error=error, torch_module=torch_module)
    if error is not None: raise SystemExit(1)


if __name__ == "__main__": main()
