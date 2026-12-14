#!/usr/bin/env python
"""Fresh-process CRC STARLING runtime replicate."""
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

from benchmark_definitions import frozen_parameters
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
    parser.add_argument("--dataset", required=True, choices=("CRC",))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--gpu", required=True, type=int, choices=(2, 3, 4))
    parser.add_argument("--evidence-tier", choices=("formal", "observed"), default="formal")
    parser.add_argument("--allow-contended", action="store_true")
    parser.add_argument("--contract-only", action="store_true")
    return parser.parse_args()


def main():
    args = arguments(); method = "STARLING"; parameters = frozen_parameters(args.dataset, method, args.seed)
    if args.contract_only:
        print(json.dumps(parameters, indent=2, sort_keys=True)); return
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
                from pytorch_lightning import seed_everything
                from starling import starling as st
                from starling import utility
                from data_loader import describe_loaded, load_dataset
                torch_module = torch
                configure_torch_threads(torch)
                starling_root = Path(st.__file__).resolve().parent
                freeze_implementation_sources(receipt, (starling_root,))
            with Phase(receipt, "input_load"):
                adata = load_dataset("CRC")
            receipt["input_loaded"] = describe_loaded(adata, "CRC")
            synchronize_cuda(torch); started = time.perf_counter(); seed_everything(args.seed, workers=True); torch.cuda.reset_peak_memory_stats()
            with Phase(receipt, "dense_validation", torch):
                matrix = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
                matrix = np.asarray(matrix, dtype=np.float32)
                if not np.isfinite(matrix).all() or float(matrix.min()) < 0: raise ValueError("STARLING requires finite nonnegative input")
                adata.X = matrix
            with Phase(receipt, "initial_clustering", torch):
                adata = utility.init_clustering(parameters["initial_clustering"], adata, k=parameters["K"])
            with Phase(receipt, "model_initialization", torch):
                model = st.ST(
                    adata, dist_option=parameters["dist_option"], singlet_prop=parameters["singlet_prop"],
                    model_cell_size=parameters["model_cell_size"], model_zplane_overlap=parameters["model_zplane_overlap"],
                    model_regularizer=parameters["model_regularizer"],
                )
            with Phase(receipt, "fit", torch):
                model.train_and_fit(max_epochs=parameters["max_epochs"], accelerator="gpu", devices=1, enable_progress_bar=False, logger=False, enable_checkpointing=False)
            with Phase(receipt, "inference", torch):
                embedding = validate_embedding(model.result().obsm["assignment_prob_matrix"], adata.n_obs, method)
                if embedding.shape[1] != parameters["K"]: raise ValueError(f"STARLING width {embedding.shape[1]}")
            with Phase(receipt, "save", torch): atomic_save_npy(outputs[0], embedding)
            synchronize_cuda(torch); pipeline_seconds = time.perf_counter() - started
            row_sums = embedding.sum(1)
            receipt.update(
                packages=package_versions(("anndata", "numpy", "pytorch-lightning", "scikit-learn", "starling", "torch")),
                implementation_modules={"starling": st.__file__, "utility": utility.__file__},
                assignment_probability_row_sum_range=[float(row_sums.min()), float(row_sums.max())],
            )
        except BaseException as caught:
            error = caught; traceback.print_exc()
    complete_receipt(receipt, destination, outputs, monitor=monitor, process_started=PROCESS_STARTED, pipeline_seconds=pipeline_seconds, error=error, torch_module=torch_module)
    if error is not None: raise SystemExit(1)


if __name__ == "__main__": main()
