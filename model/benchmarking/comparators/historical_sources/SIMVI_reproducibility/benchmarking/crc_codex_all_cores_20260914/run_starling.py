"""Run the frozen CRC CODEX all-core STARLING baseline.

This is the direct all-core counterpart of ``crc_codex/starling_crc.py``:
56 already transformed, non-negative proteins; K=20; Student-t distance;
singlet proportion 0.6; 100 epochs; and assignment probabilities as the
benchmark embedding.

Environment example::

    micromamba run -n starling python run_starling.py --gpu 2 --seeds 0-9
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--seeds", default="0-9", help="inclusive range, e.g. 0-9")
    return parser.parse_args()


ARGS = parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = ARGS.gpu

import numpy as np
import scanpy as sc
import torch
from pytorch_lightning import seed_everything
from starling import starling as st
from starling import utility

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DATA_H5AD,
    EMB_DIR,
    TIMING_DIR,
    Phase,
    base_receipt,
    finish_receipt,
    package_versions,
    parse_seed_range,
    sha256_file,
    validate_embedding,
)
from benchmark_definitions import RUNNER_PROTOCOL_VERSION, frozen_parameters  # noqa: E402


METHOD = "STARLING"
N_OBS = 253_819
N_VARS = 56
N_CORES = 140
K = 20
EPOCHS = 100


def atomic_save_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.save(handle, value)
    os.replace(temporary, path)


def output_is_complete(output: Path, receipt_path: Path, seed: int) -> bool:
    if not output.is_file() or not receipt_path.is_file():
        return False
    try:
        receipt = json.loads(receipt_path.read_text())
        parameters = receipt.get("parameters", {})
        if receipt.get("status") != "complete" or receipt.get("method") != METHOD:
            return False
        if receipt.get("runner_protocol_version") != RUNNER_PROTOCOL_VERSION:
            return False
        if receipt.get("input_h5ad_sha256") != sha256_file(DATA_H5AD):
            return False
        if receipt.get("seed") != seed:
            return False
        if parameters != frozen_parameters(METHOD, seed):
            return False
        value = np.load(output, mmap_mode="r")
        if value.shape != (N_OBS, K) or value.dtype != np.float32 or not np.isfinite(value).all():
            return False
        recorded = next(
            item.get("sha256")
            for item in receipt.get("outputs", [])
            if item.get("path") == str(output)
        )
        return recorded == sha256_file(output)
    except Exception:
        return False


def run_seed(seed: int) -> None:
    output = EMB_DIR / f"starling{seed}.npy"
    receipt_path = TIMING_DIR / f"starling_seed{seed}.json"
    if output_is_complete(output, receipt_path, seed):
        print(f"STARLING seed {seed}: complete output exists; skip", flush=True)
        return

    started = time.perf_counter()
    receipt = base_receipt(METHOD, seed, sys.argv)
    receipt.update(
        parameters=frozen_parameters(METHOD, seed),
        packages=package_versions(
            ["anndata", "scanpy", "numpy", "scikit-learn", "torch", "pytorch-lightning", "starling"]
        ),
        module_files={
            "starling": str(Path(st.__file__).resolve()),
            "starling.utility": str(Path(utility.__file__).resolve()),
        },
        expected_input_shape=[N_OBS, N_VARS],
        graph_policy="not applicable: STARLING does not consume spatial coordinates",
        cross_core_edges=None,
    )
    outputs = [output]
    error: BaseException | None = None

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("STARLING requires CUDA for this benchmark")
        torch.cuda.reset_peak_memory_stats()
        seed_everything(seed)

        with Phase(receipt, "input_load"):
            adata = sc.read_h5ad(DATA_H5AD)
        with Phase(receipt, "input_validation_and_dense_conversion"):
            if adata.shape != (N_OBS, N_VARS):
                raise ValueError(f"unexpected input shape {adata.shape}")
            if adata.obs["graph_batch"].nunique() != N_CORES:
                raise ValueError(f"expected {N_CORES} graph batches")
            expression = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
            expression = np.asarray(expression, dtype=np.float32)
            if not np.isfinite(expression).all() or float(expression.min()) < 0:
                raise ValueError("CRC STARLING input must be finite and non-negative")
            adata.X = expression

        with Phase(receipt, "kmeans_initialization"):
            adata = utility.init_clustering("KM", adata, k=K)

        with Phase(receipt, "model_construction"):
            model = st.ST(
                adata,
                dist_option="T",
                singlet_prop=0.6,
                model_cell_size=False,
                model_zplane_overlap=False,
                model_regularizer=1.0,
            )

        torch.cuda.synchronize()
        with Phase(receipt, "fit"):
            model.train_and_fit(
                max_epochs=EPOCHS,
                accelerator="gpu",
                devices=1,
                enable_progress_bar=False,
                logger=False,
                enable_checkpointing=False,
            )
            torch.cuda.synchronize()

        with Phase(receipt, "inference"):
            result = model.result()
            embedding = np.asarray(result.obsm["assignment_prob_matrix"], dtype=np.float32)

        with Phase(receipt, "validation_and_output_write"):
            embedding = validate_embedding(embedding, N_OBS, METHOD)
            if embedding.shape[1] != K:
                raise ValueError(f"unexpected STARLING width {embedding.shape[1]}")
            atomic_save_npy(output, embedding)

        row_sums = embedding.sum(axis=1)
        receipt.update(
            n_cores=N_CORES,
            output_shape=list(embedding.shape),
            assignment_probability_min=float(embedding.min()),
            assignment_probability_max=float(embedding.max()),
            assignment_probability_row_sum_min=float(row_sums.min()),
            assignment_probability_row_sum_max=float(row_sums.max()),
        )
    except BaseException as caught:
        error = caught
    finally:
        finish_receipt(receipt, receipt_path, started, outputs, error=error, torch_module=torch)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if error is not None:
        raise error


def main() -> None:
    seeds = list(parse_seed_range(ARGS.seeds))
    if any(seed > 9 for seed in seeds):
        raise ValueError("the frozen primary seed set is 0-9")
    for seed in seeds:
        run_seed(seed)


if __name__ == "__main__":
    main()
