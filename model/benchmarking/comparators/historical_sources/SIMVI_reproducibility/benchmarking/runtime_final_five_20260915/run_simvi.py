#!/usr/bin/env python
"""One fresh-process official-SIMVI runtime replicate."""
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

from benchmark_definitions import DATASETS, PROJECT, frozen_parameters
from common import (
    ContentionMonitor,
    Phase,
    atomic_save_npy,
    base_receipt,
    complete_receipt,
    configure_cpu_affinity,
    completed_output_is_valid,
    configure_torch_threads,
    embedding_paths,
    ensure_result_dirs,
    freeze_implementation_sources,
    implementation_code_manifest,
    package_versions,
    preflight_gpu,
    receipt_path,
    refuse_existing_partial,
    set_thread_environment,
    synchronize_cuda,
    validate_embedding,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--gpu", required=True, type=int, choices=(2, 3, 4))
    parser.add_argument("--evidence-tier", choices=("formal", "observed"), default="formal")
    parser.add_argument("--allow-contended", action="store_true")
    parser.add_argument("--contract-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    parameters = frozen_parameters(args.dataset, "SIMVI", args.seed)
    if args.contract_only:
        print(json.dumps(parameters, indent=2, sort_keys=True))
        return
    if args.allow_contended != (args.evidence_tier == "observed"):
        raise ValueError("observed mode requires both --allow-contended and --evidence-tier observed")
    configure_cpu_affinity(args.evidence_tier)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    set_thread_environment()
    ensure_result_dirs()
    if completed_output_is_valid(args.dataset, "SIMVI", args.seed, args.evidence_tier):
        print(f"complete SIMVI {args.dataset} seed {args.seed}; skip", flush=True)
        return
    refuse_existing_partial(args.dataset, "SIMVI", args.seed, args.evidence_tier)

    receipt_file = receipt_path(args.dataset, "SIMVI", args.seed, args.evidence_tier)
    outputs = embedding_paths(args.dataset, "SIMVI", args.seed, args.evidence_tier)
    receipt = base_receipt(
        args.dataset, "SIMVI", args.seed, sys.argv, args.gpu,
        args.evidence_tier, args.allow_contended, Path(__file__).resolve()
    )
    preflight_gpu(receipt)
    monitor = ContentionMonitor(args.gpu)
    error: BaseException | None = None
    pipeline_seconds: float | None = None
    torch_module = None
    with monitor:
        try:
            with Phase(receipt, "imports"):
                # Official SIMVI is intentionally first; never import the
                # NicheEnergy fork for this baseline.
                sys.path.insert(0, str(PROJECT / "SIMVI"))
                import numpy as np
                import torch
                from pytorch_lightning.utilities.seed import seed_everything
                import scvi
                import simvi
                from simvi.model import SimVI

                from data_loader import describe_loaded, load_dataset

                torch_module = torch
                configure_torch_threads(torch)
                if not Path(simvi.__file__).resolve().is_relative_to((PROJECT / "SIMVI").resolve()):
                    raise RuntimeError(f"not official SIMVI package: {simvi.__file__}")
                freeze_implementation_sources(
                    receipt,
                    (PROJECT / "SIMVI/simvi", Path(scvi.__file__).resolve().parent),
                )
            with Phase(receipt, "input_load"):
                adata = load_dataset(args.dataset)
            receipt["input_loaded"] = describe_loaded(adata, args.dataset)

            synchronize_cuda(torch)
            pipeline_started = time.perf_counter()
            if parameters["protein_nonnegative_shift"]:
                with Phase(receipt, "protein_nonnegative_shift", torch):
                    matrix = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
                    matrix = np.asarray(matrix, dtype=np.float32)
                    if not np.isfinite(matrix).all():
                        raise ValueError("CRC protein input contains non-finite values")
                    feature_min = matrix.min(axis=0, keepdims=True)
                    input_min = float(matrix.min())
                    matrix = matrix - feature_min
                    if not np.allclose(matrix.min(axis=0), 0.0):
                        raise RuntimeError("per-feature nonnegative shift failed")
                    adata.X = matrix
                    receipt["protein_nonnegative_shift"] = {
                        "rule": "X - X.min(axis=0)",
                        "input_min": input_min,
                        "input_already_nonnegative": bool(input_min >= 0.0),
                        "max_abs_feature_shift": float(np.abs(feature_min).max()),
                        "post_min": float(matrix.min()),
                        "post_max": float(matrix.max()),
                    }
            with Phase(receipt, "setup_anndata", torch):
                setup = {"batch_key": parameters["batch_key"]}
                if args.dataset == "CosMx":
                    adata.layers["counts"] = adata.X.copy()
                    setup["layer"] = "counts"
                elif parameters["count_layer"] is not None:
                    setup["layer"] = parameters["count_layer"]
                SimVI.setup_anndata(adata, **setup)
            with Phase(receipt, "graph_construction", torch):
                edge_index = SimVI.extract_edge_index(
                    adata,
                    n_neighbors=parameters["n_neighbors"],
                    batch_key=parameters["graph_batch_key"],
                    spatial_key="spatial",
                    method=parameters["graph_method"],
                )
                groups = adata.obs[parameters["graph_batch_key"]].astype(str).to_numpy()
                edges = edge_index.detach().cpu().numpy()
                cross_edges = int(np.sum(groups[edges[0]] != groups[edges[1]]))
                if cross_edges:
                    raise RuntimeError(f"graph contains {cross_edges} cross-batch edges")
            seed_everything(args.seed, workers=True)
            torch.cuda.reset_peak_memory_stats()
            with Phase(receipt, "model_initialization", torch):
                model_kwargs = dict(parameters["model"])
                model_kwargs["dis_to_use"] = parameters["distribution"]
                model = SimVI(adata, **model_kwargs)
                observed_distribution = getattr(model.module, "dis_to_use", None)
                if observed_distribution != parameters["distribution"]:
                    raise RuntimeError(
                        "SIMVI distribution contract failed: "
                        f"expected {parameters['distribution']!r}, observed {observed_distribution!r}"
                    )
            train_kwargs = dict(parameters["train"])
            train_kwargs["use_gpu"] = True
            with Phase(receipt, "fit", torch):
                model.train(edge_index, **train_kwargs)
            with Phase(receipt, "inference", torch):
                z = validate_embedding(
                    model.get_latent_representation(
                        edge_index, representation_kind="intrinsic", give_mean=True
                    ),
                    adata.n_obs,
                    "SIMVI z",
                )
                s = validate_embedding(
                    model.get_latent_representation(
                        edge_index, representation_kind="interaction", give_mean=True
                    ),
                    adata.n_obs,
                    "SIMVI s",
                )
            with Phase(receipt, "save", torch):
                atomic_save_npy(outputs[0], z)
                atomic_save_npy(outputs[1], s)
            synchronize_cuda(torch)
            pipeline_seconds = time.perf_counter() - pipeline_started
            receipt.update(
                packages=package_versions(
                    ("anndata", "numpy", "pytorch-lightning", "scanpy", "scvi-tools", "torch")
                ),
                simvi_package_path=simvi.__file__,
                implementation_module=sys.modules[SimVI.__module__].__file__,
                distribution={
                    "requested_dis_to_use": parameters["distribution"],
                    "observed_module_dis_to_use": observed_distribution,
                },
                graph={"n_edges": int(edge_index.shape[1]), "cross_graph_batch_edges": 0},
            )
        except BaseException as caught:
            error = caught
            traceback.print_exc()
    complete_receipt(
        receipt, receipt_file, outputs, monitor=monitor,
        process_started=PROCESS_STARTED, pipeline_seconds=pipeline_seconds,
        error=error, torch_module=torch_module,
    )
    if error is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
