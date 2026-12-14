from __future__ import annotations

import argparse
import gc
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", required=True)
parser.add_argument("--seeds", default="0-9")
args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(variable, "4")

import numpy as np
import pandas as pd
import scanpy as sc
import torch

from common import (
    DATA_H5AD,
    EMB_DIR,
    RESULT_ROOT,
    TIMING_DIR,
    Phase,
    atomic_save_npy,
    base_receipt,
    finish_receipt,
    package_versions,
    parse_seed_range,
    receipt_outputs_complete,
    validate_embedding,
)
from decipher import DECIPHER
from decipher.graphic.build import build_graph
from benchmark_definitions import frozen_parameters


N_OBS = 253_819


def main() -> None:
    failures = []
    seeds = list(parse_seed_range(args.seeds))
    if any(seed > 9 for seed in seeds):
        raise ValueError("the frozen primary seed set is 0-9")
    for seed in seeds:
        parameters = frozen_parameters("DECIPHER", seed)
        center_path = EMB_DIR / f"decipher_center{seed}.npy"
        nbr_path = EMB_DIR / f"decipher_nbr{seed}.npy"
        timing_path = TIMING_DIR / f"decipher_seed{seed}.json"
        if receipt_outputs_complete(
            timing_path,
            method="DECIPHER",
            seed=seed,
            outputs=[
                (center_path, (N_OBS, 128)),
                (nbr_path, (N_OBS, 32)),
            ],
            required_parameters=parameters,
        ):
            continue
        started = time.perf_counter()
        receipt = base_receipt("DECIPHER", seed, sys.argv)
        receipt.update(
            packages=package_versions(["anndata", "cell-decipher", "numpy", "scanpy", "torch"]),
            parameters=parameters,
            split_by="batch (35 patients) for MNN/batch handling",
            spatial_graph_batch="graph_batch (140 TMA cores), explicit KNN20 edge_index",
            cell_type_key="cell_type",
        )
        error = None
        base = None
        model = None
        try:
            torch.cuda.reset_peak_memory_stats()
            with Phase(receipt, "load_input"):
                base = sc.read_h5ad(DATA_H5AD)
                if base.n_obs != N_OBS:
                    raise ValueError(f"unexpected input row count {base.n_obs}")
                for column in ("batch", "graph_batch", "cell_type"):
                    base.obs[column] = base.obs[column].astype(str)
                base.obs["__frozen_row_id"] = np.arange(base.n_obs, dtype=np.int64)
            attempt_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_pid{os.getpid()}"
            work_dir = RESULT_ROOT / "work" / f"decipher_seed{seed}" / attempt_id
            work_dir.mkdir(parents=True, exist_ok=True)
            with Phase(receipt, "model_initialization"):
                model = DECIPHER(work_dir=str(work_dir), user_cfg={"seed": int(seed)})
            with Phase(receipt, "register_data_and_patient_mnn"):
                # Pass a temporary edge to prevent DECIPHER from constructing a
                # patient-blocked graph on overlapping local core coordinates.
                placeholder = torch.zeros((2, 1), dtype=torch.long)
                model.register_data(
                    base.copy(),
                    split_by="batch",
                    cell_type="cell_type",
                    edge_index=placeholder,
                )
            with Phase(receipt, "within_core_graph"):
                core_codes = pd.Categorical(model.meta["graph_batch"].astype(str)).codes
                model.edge_index = build_graph(
                    np.asarray(model.coords),
                    batch=core_codes,
                    **model.cfg.omics.spatial_graph,
                )
                graph_numpy = model.edge_index.detach().cpu().numpy()
                cross_edges = int(np.sum(core_codes[graph_numpy[0]] != core_codes[graph_numpy[1]]))
                if cross_edges:
                    raise RuntimeError(f"DECIPHER graph has {cross_edges} cross-core edges")
                np.save(work_dir / "edge_index.npy", graph_numpy)
            with Phase(receipt, "fit_and_inference"):
                model.fit_omics()
                center_processed = validate_embedding(model.center_emb, base.n_obs, "DECIPHER center")
                nbr_processed = validate_embedding(model.nbr_emb, base.n_obs, "DECIPHER neighbourhood")
                if center_processed.shape[1] != 128 or nbr_processed.shape[1] != 32:
                    raise ValueError(
                        "unexpected DECIPHER widths: "
                        f"center={center_processed.shape[1]}, nbr={nbr_processed.shape[1]}"
                    )
                row_id = model.meta["__frozen_row_id"].astype(int).to_numpy()
                if not np.array_equal(np.sort(row_id), np.arange(base.n_obs)):
                    raise RuntimeError("DECIPHER preprocessing lost or duplicated frozen rows")
                center = np.empty_like(center_processed)
                nbr = np.empty_like(nbr_processed)
                center[row_id] = center_processed
                nbr[row_id] = nbr_processed
            with Phase(receipt, "save"):
                atomic_save_npy(center_path, center)
                atomic_save_npy(nbr_path, nbr)
            receipt["representation"] = {
                "center_shape": list(center.shape),
                "nbr_shape": list(nbr.shape),
                "work_dir": str(work_dir),
                "n_edges": int(graph_numpy.shape[1]),
                "cross_core_edges": 0,
                "output_scattered_to_frozen_input_order": True,
            }
        except Exception as caught:
            import traceback

            traceback.print_exc()
            error = caught
            failures.append(seed)
        finish_receipt(
            receipt,
            timing_path,
            started,
            [center_path, nbr_path],
            error=error,
            torch_module=torch,
        )
        if model is not None:
            del model
        if base is not None:
            del base
        gc.collect()
        torch.cuda.empty_cache()
    if failures:
        raise SystemExit(f"DECIPHER failed seeds: {failures}")


if __name__ == "__main__":
    main()
