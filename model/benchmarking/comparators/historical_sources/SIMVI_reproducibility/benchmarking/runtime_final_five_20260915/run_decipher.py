#!/usr/bin/env python
"""Fresh-process DECIPHER runtime replicate with frozen row scatter."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path


PROCESS_STARTED = time.perf_counter(); HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "4"

from benchmark_definitions import DATASETS, RESULT_ROOT, frozen_parameters
from common import (
    ContentionMonitor, Phase, atomic_save_npy, base_receipt, complete_receipt,
    completed_output_is_valid, configure_cpu_affinity, configure_torch_threads,
    embedding_paths, ensure_result_dirs, freeze_implementation_sources,
    implementation_code_manifest, package_versions,
    preflight_gpu, receipt_path, refuse_existing_partial, set_thread_environment,
    synchronize_cuda, validate_embedding,
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--gpu", required=True, type=int, choices=(2, 3, 4))
    parser.add_argument("--evidence-tier", choices=("formal", "observed"), default="formal")
    parser.add_argument("--allow-contended", action="store_true")
    parser.add_argument("--contract-only", action="store_true")
    return parser.parse_args()


def main():
    args = arguments(); method = "DECIPHER"; parameters = frozen_parameters(args.dataset, method, args.seed)
    if args.contract_only: print(json.dumps(parameters, indent=2, sort_keys=True)); return
    if args.allow_contended != (args.evidence_tier == "observed"):
        raise ValueError("observed mode requires both --allow-contended and --evidence-tier observed")
    configure_cpu_affinity(args.evidence_tier)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu); set_thread_environment(); ensure_result_dirs()
    if completed_output_is_valid(args.dataset, method, args.seed, args.evidence_tier): print("complete; skip", flush=True); return
    refuse_existing_partial(args.dataset, method, args.seed, args.evidence_tier)
    outputs = embedding_paths(args.dataset, method, args.seed, args.evidence_tier); destination = receipt_path(args.dataset, method, args.seed, args.evidence_tier)
    receipt = base_receipt(args.dataset, method, args.seed, sys.argv, args.gpu, args.evidence_tier, args.allow_contended, Path(__file__).resolve())
    preflight_gpu(receipt); monitor = ContentionMonitor(args.gpu); error = None; pipeline_seconds = None; torch_module = None
    with monitor:
        try:
            with Phase(receipt, "imports"):
                import numpy as np
                import torch
                from decipher import DECIPHER
                from data_loader import describe_loaded, load_dataset
                torch_module = torch
                configure_torch_threads(torch)
                decipher_source = Path(sys.modules[DECIPHER.__module__].__file__).resolve()
                freeze_implementation_sources(receipt, (decipher_source.parent,))
            with Phase(receipt, "input_load"):
                adata = load_dataset(args.dataset)
            receipt["input_loaded"] = describe_loaded(adata, args.dataset)
            synchronize_cuda(torch); started = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
            work_dir = RESULT_ROOT / "work" / args.evidence_tier / "decipher" / args.dataset / f"seed_{args.seed}"
            work_dir.mkdir(parents=True, exist_ok=False)
            with Phase(receipt, "frozen_input_layer", torch):
                if parameters["input_layer"] is not None:
                    adata.X = adata.layers[parameters["input_layer"]].copy()
            with Phase(receipt, "model_initialization", torch):
                model = DECIPHER(work_dir=str(work_dir), user_cfg={"seed": int(args.seed)})
                model.cfg.omics.loader.num_workers = int(parameters["loader_num_workers"])
                if int(model.cfg.omics.loader.num_workers) != int(parameters["loader_num_workers"]):
                    raise RuntimeError("DECIPHER loader worker contract was not applied")
                graph_cfg = dict(model.cfg.omics.spatial_graph)
                if graph_cfg.get("mode") != parameters["spatial_graph_mode"] or int(graph_cfg.get("k")) != parameters["spatial_graph_k"]:
                    raise RuntimeError(f"DECIPHER graph config drifted: {graph_cfg}")
            with Phase(receipt, "register_preprocess_and_graph", torch):
                adata.obs["__runtime_frozen_row"] = np.arange(adata.n_obs, dtype=np.int64)
                model.register_data(
                    adata.copy(), split_by=parameters["split_by"],
                    cell_type=parameters["cell_type_key"],
                )
                edge_array = model.edge_index.detach().cpu().numpy()
                if parameters["spatial_graph_batch"] is None:
                    cross_edges = None
                    if model.batch is not None:
                        raise RuntimeError("CosMx DECIPHER should use a global graph without batch codes")
                else:
                    if model.batch is None:
                        raise RuntimeError("DECIPHER lost the frozen split_by batch codes")
                    graph_codes = np.asarray(model.batch)
                    cross_edges = int(np.sum(graph_codes[edge_array[0]] != graph_codes[edge_array[1]]))
                    if cross_edges:
                        raise RuntimeError(f"DECIPHER graph contains {cross_edges} cross-batch edges")
            with Phase(receipt, "fit", torch):
                model.fit_omics()
            with Phase(receipt, "inference_and_scatter", torch):
                center_processed = validate_embedding(model.center_emb, adata.n_obs, "DECIPHER center")
                neighbour_processed = validate_embedding(model.nbr_emb, adata.n_obs, "DECIPHER neighbourhood")
                row_id = model.meta["__runtime_frozen_row"].astype(int).to_numpy()
                if not np.array_equal(np.sort(row_id), np.arange(adata.n_obs)): raise RuntimeError("DECIPHER changed frozen rows")
                center = np.empty_like(center_processed, dtype=np.float32); neighbour = np.empty_like(neighbour_processed, dtype=np.float32)
                center[row_id] = center_processed; neighbour[row_id] = neighbour_processed
                if center.shape[1] != parameters["center_embedding_width"] or neighbour.shape[1] != parameters["neighbour_embedding_width"]:
                    raise ValueError(f"DECIPHER widths {center.shape}, {neighbour.shape}")
            with Phase(receipt, "save", torch):
                atomic_save_npy(outputs[0], center); atomic_save_npy(outputs[1], neighbour)
            synchronize_cuda(torch); pipeline_seconds = time.perf_counter() - started
            receipt.update(
                packages=package_versions(("anndata", "cell-decipher", "numpy", "torch")),
                implementation_module=str(decipher_source),
                work_dir=str(work_dir),
                input_layer_applied=parameters["input_layer"],
                graph={
                    "directed_edges": int(edge_array.shape[1]),
                    "cross_split_by_edges": cross_edges,
                    "scope": parameters["spatial_graph_scope"],
                    "split_by": parameters["split_by"],
                    "config": graph_cfg,
                },
                loader_num_workers=int(model.cfg.omics.loader.num_workers),
                output_scattered_to_frozen_row_order=True,
                output_row_semantics=parameters["output_row_semantics"],
            )
        except BaseException as caught:
            error = caught; traceback.print_exc()
    complete_receipt(receipt, destination, outputs, monitor=monitor, process_started=PROCESS_STARTED, pipeline_seconds=pipeline_seconds, error=error, torch_module=torch_module)
    if error is not None: raise SystemExit(1)


if __name__ == "__main__": main()
