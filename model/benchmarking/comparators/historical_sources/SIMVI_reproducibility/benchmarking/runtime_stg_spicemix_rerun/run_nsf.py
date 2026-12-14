#!/usr/bin/env python
"""Fresh-process CPU NSF runtime replicate for the MTG final roster."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path


PROCESS_STARTED = time.perf_counter(); HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "4"

from benchmark_definitions import PROJECT, REPRO, frozen_parameters
from common import (
    ContentionMonitor, Phase, atomic_save_npy, base_receipt, complete_receipt,
    completed_output_is_valid, configure_cpu_affinity, embedding_paths, ensure_result_dirs,
    freeze_implementation_sources, implementation_code_manifest, package_versions,
    preflight_gpu, receipt_path, refuse_existing_partial, set_thread_environment,
    validate_embedding,
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("MTG",))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--evidence-tier", choices=("formal", "observed"), default="formal")
    parser.add_argument("--allow-contended", action="store_true")
    parser.add_argument("--contract-only", action="store_true")
    parser.add_argument("--rng-contract-only", action="store_true")
    return parser.parse_args()


def seed_nsf_randomness(seed, np, tf, sf_module, cf_module):
    """Reset every RNG used by the retained NSF wrapper and verify the reset.

    ``misc.kmeans_inducing_pts`` constructs sklearn ``KMeans`` with
    ``random_state=None`` and therefore consumes NumPy's legacy global RNG.
    NSF's spatial/non-spatial model modules also keep independent module-level
    ``default_rng`` objects.  TensorFlow and Python's RNG are seeded explicitly
    as well so that a runtime replicate ID fully determines the stochastic
    execution without changing any model hyperparameter.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    sf_module.rng = np.random.default_rng(seed)
    cf_module.rng = np.random.default_rng(seed)
    tf.random.set_seed(seed)

    python_state_ok = random.getstate() == random.Random(seed).getstate()
    legacy_state = np.random.get_state()
    expected_legacy_state = np.random.RandomState(seed).get_state()
    numpy_legacy_state_ok = (
        legacy_state[0] == expected_legacy_state[0]
        and np.array_equal(legacy_state[1], expected_legacy_state[1])
        and legacy_state[2:] == expected_legacy_state[2:]
    )
    expected_generator_state = np.random.default_rng(seed).bit_generator.state
    sf_generator_state_ok = sf_module.rng.bit_generator.state == expected_generator_state
    cf_generator_state_ok = cf_module.rng.bit_generator.state == expected_generator_state

    # A small same-seed smoke checks the TensorFlow global stream, then restores
    # it so the check itself does not consume training randomness.
    tf.random.set_seed(seed)
    tf_draw_1 = tf.random.uniform((8,), dtype=tf.float32).numpy()
    tf.random.set_seed(seed)
    tf_draw_2 = tf.random.uniform((8,), dtype=tf.float32).numpy()
    tensorflow_same_seed_smoke_ok = bool(np.array_equal(tf_draw_1, tf_draw_2))
    tf.random.set_seed(seed)

    checks = {
        "python_random_state": bool(python_state_ok),
        "numpy_legacy_global_state_for_sklearn_kmeans": bool(numpy_legacy_state_ok),
        "nsf_models_sf_default_rng_state": bool(sf_generator_state_ok),
        "nsf_models_cf_default_rng_state": bool(cf_generator_state_ok),
        "tensorflow_same_seed_smoke": tensorflow_same_seed_smoke_ok,
    }
    if not all(checks.values()):
        raise RuntimeError(f"NSF RNG seeding contract failed: {checks}")
    return {
        "replicate_seed": seed,
        "python_random_seed": seed,
        "numpy_legacy_seed_for_sklearn_kmeans": seed,
        "nsf_models_sf_default_rng_seed": seed,
        "nsf_models_cf_default_rng_seed": seed,
        "tensorflow_global_seed": seed,
        "checks": checks,
    }


def main():
    args = arguments(); method = "NSF"; parameters = frozen_parameters("MTG", method, args.seed)
    if args.contract_only: print(json.dumps(parameters, indent=2, sort_keys=True)); return
    if args.rng_contract_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        sys.path.insert(0, str(PROJECT / "nsf-paper"))
        import numpy as np
        import tensorflow as tf
        from models import cf as nsf_cf
        from models import sf as nsf_sf

        first = seed_nsf_randomness(args.seed, np, tf, nsf_sf, nsf_cf)
        second = seed_nsf_randomness(args.seed, np, tf, nsf_sf, nsf_cf)
        if first != second:
            raise RuntimeError("same-seed NSF RNG contract is not stable")
        print(json.dumps(first, indent=2, sort_keys=True))
        return
    if args.allow_contended != (args.evidence_tier == "observed"):
        raise ValueError("observed mode requires both --allow-contended and --evidence-tier observed")
    configure_cpu_affinity(args.evidence_tier)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; set_thread_environment(); ensure_result_dirs()
    if completed_output_is_valid("MTG", method, args.seed, args.evidence_tier): print("complete; skip", flush=True); return
    refuse_existing_partial("MTG", method, args.seed, args.evidence_tier)
    outputs = embedding_paths("MTG", method, args.seed, args.evidence_tier); destination = receipt_path("MTG", method, args.seed, args.evidence_tier)
    receipt = base_receipt("MTG", method, args.seed, sys.argv, None, args.evidence_tier, args.allow_contended, Path(__file__).resolve())
    preflight_gpu(receipt); monitor = ContentionMonitor(None); error = None; pipeline_seconds = None
    with monitor:
        try:
            with Phase(receipt, "imports"):
                sys.path.insert(0, str(PROJECT / "nsf-paper"))
                sys.path.insert(0, str(REPRO / "benchmarking"))
                import numpy as np
                import scanpy as sc
                import tensorflow as tf
                tf.config.threading.set_intra_op_parallelism_threads(
                    parameters["tensorflow_intra_op_threads"]
                )
                tf.config.threading.set_inter_op_parallelism_threads(
                    parameters["tensorflow_inter_op_threads"]
                )
                from nsf_run import nsf_getfactors
                from models import cf as nsf_cf
                from models import sf as nsf_sf
                from data_loader import describe_loaded, load_dataset
                freeze_implementation_sources(
                    receipt,
                    (
                        REPRO / "benchmarking/nsf_run.py",
                        PROJECT / "nsf-paper/models",
                        PROJECT / "nsf-paper/utils",
                    ),
                )
            with Phase(receipt, "input_load"):
                adata = load_dataset("MTG")
            receipt["input_loaded"] = describe_loaded(adata, "MTG")
            started = time.perf_counter()
            rng_seeding = seed_nsf_randomness(args.seed, np, tf, nsf_sf, nsf_cf)
            with Phase(receipt, "preprocessing"):
                sc.experimental.pp.recipe_pearson_residuals(adata, inplace=True, batch_key="batch")
                adata = adata[:, adata.var["highly_variable"]].copy()
                adata = adata[:, np.argsort(adata.var["highly_variable_rank"])].copy()
                normalize_kwargs = {}
                if parameters["normalize_total_target_sum"] is not None:
                    normalize_kwargs["target_sum"] = parameters["normalize_total_target_sum"]
                sc.pp.normalize_total(adata, **normalize_kwargs)
                sc.pp.log1p(adata)
                spatial = np.asarray(adata.obsm["spatial"], dtype=np.float64).copy()
                batches = list(adata.obs["batch"].astype(str).unique())
                spatial[adata.obs["batch"].astype(str).to_numpy() == batches[0]] -= 5_000
                spatial[adata.obs["batch"].astype(str).to_numpy() == batches[2]] += 5_000
                adata.obsm["spatial"] = spatial
            with Phase(receipt, "fit"):
                z, s = nsf_getfactors(
                    adata,
                    num_epochs=parameters["num_epochs"],
                    lik=parameters["likelihood"],
                    inducing_pts=parameters["inducing_points"],
                    n_factors=parameters["n_factors"],
                    batch_size=parameters["batch_size"],
                )
            with Phase(receipt, "inference"):
                z = validate_embedding(z, adata.n_obs, "NSF nonspatial")
                s = validate_embedding(s, adata.n_obs, "NSF spatial")
                if z.shape[1] != 8 or s.shape[1] != 8: raise ValueError(f"NSF widths {z.shape}, {s.shape}")
            with Phase(receipt, "save"):
                atomic_save_npy(outputs[0], z); atomic_save_npy(outputs[1], s)
            pipeline_seconds = time.perf_counter() - started
            receipt.update(
                packages=package_versions(("anndata", "numpy", "scanpy", "tensorflow")),
                implementation_modules={"nsf_wrapper": str(REPRO / "benchmarking/nsf_run.py"), "nsf_source": str(PROJECT / "nsf-paper")},
                post_hvg_shape=list(adata.shape),
                tensorflow_threading={
                    "intra_op": parameters["tensorflow_intra_op_threads"],
                    "inter_op": parameters["tensorflow_inter_op_threads"],
                },
                rng_seeding=rng_seeding,
            )
        except BaseException as caught:
            error = caught; traceback.print_exc()
    complete_receipt(receipt, destination, outputs, monitor=monitor, process_started=PROCESS_STARTED, pipeline_seconds=pipeline_seconds, error=error)
    if error is not None: raise SystemExit(1)


if __name__ == "__main__": main()
