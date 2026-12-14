from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", required=True)
parser.add_argument("--seeds", default="0-9")
parser.add_argument("--methods", default="harmony,scvi")
args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(variable, "4")

import harmonypy as hm
import numpy as np
import scanpy as sc
import scipy.sparse as sp
import torch
from sklearn.neighbors import kneighbors_graph
from pytorch_lightning.utilities.seed import seed_everything

import scvi
from common import (
    DATA_H5AD,
    EMB_DIR,
    MANIFEST_DIR,
    TIMING_DIR,
    Phase,
    atomic_json,
    atomic_save_npy,
    base_receipt,
    finish_receipt,
    package_versions,
    parse_seed_range,
    receipt_outputs_complete,
    sha256_array,
    sha256_file,
    validate_embedding,
)
from benchmark_definitions import frozen_parameters


def orient_harmony(value: np.ndarray, n_obs: int) -> np.ndarray:
    result = np.asarray(value)
    if result.shape[0] != n_obs and result.shape[1] == n_obs:
        result = result.T
    return validate_embedding(result, n_obs, "Harmony")


def within_core_adjacency(adata) -> sp.csr_matrix:
    groups = adata.obs["graph_batch"].astype(str).to_numpy()
    xy = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    rows, cols = [], []
    for group in sorted(set(groups)):
        index = np.flatnonzero(groups == group)
        graph = kneighbors_graph(xy[index], n_neighbors=min(10, len(index) - 1)).tocoo()
        rows.extend(index[graph.row])
        cols.extend(index[graph.col])
    adjacency = sp.coo_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(adata.n_obs, adata.n_obs)
    ).tocsr()
    source, target = adjacency.nonzero()
    if np.any(groups[source] != groups[target]):
        raise RuntimeError("CellCharter adjacency has cross-core edges")
    return adjacency


def main() -> None:
    methods = {item.strip() for item in args.methods.split(",") if item.strip()}
    unknown = methods - {"harmony", "scvi"}
    if unknown:
        raise ValueError(f"unknown methods: {sorted(unknown)}")
    shared_started = time.perf_counter()
    shared = base_receipt("scVI_Harmony_CellCharter_shared", None, sys.argv)
    with Phase(shared, "load_input"):
        adata = sc.read_h5ad(DATA_H5AD)
        for column in ("batch", "graph_batch"):
            adata.obs[column] = adata.obs[column].astype(str).astype("category")
    adjacency = None
    if "scvi" in methods:
        with Phase(shared, "cellcharter_graph"):
            adjacency = within_core_adjacency(adata)
    shared.update(
        packages=package_versions(
            ["anndata", "harmonypy", "numpy", "scanpy", "scikit-learn", "scipy", "scvi-tools", "torch"]
        ),
        adjacency_nnz=int(adjacency.nnz) if adjacency is not None else None,
        cross_core_edges=0 if adjacency is not None else None,
        cellcharter_definition="historical proxy: concatenate scVI z and 0.1 * directed kNN(10) adjacency @ z",
        scvi_config={
            "n_layers": 2,
            "n_latent": 20,
            "gene_likelihood": "default_zinb",
            "epochs": 100,
            "batch_size": 500,
            "enable_progress_bar": False,
            "simple_progress_bar": False,
        },
    )
    shared["status"] = "complete"
    shared["total_seconds"] = time.perf_counter() - shared_started
    method_label = "_".join(sorted(methods))
    seed_label = args.seeds.replace("-", "_to_")
    shared_path = (
        TIMING_DIR
        / "shared"
        / f"scvi_harmony_cellcharter_{method_label}_seeds_{seed_label}_pid{os.getpid()}.json"
    )
    atomic_json(shared_path, shared)
    atomic_json(TIMING_DIR / "scvi_harmony_cellcharter_shared.json", shared)
    if adjacency is not None:
        atomic_json(
            MANIFEST_DIR / "cellcharter_graph.json",
            {
                "nnz": int(adjacency.nnz),
                "cross_core_edges": 0,
                "indices_sha256": sha256_array(adjacency.indices),
                "indptr_sha256": sha256_array(adjacency.indptr),
            },
        )

    failures = []
    seeds = list(parse_seed_range(args.seeds))
    if any(seed > 9 for seed in seeds):
        raise ValueError("the frozen primary seed set is 0-9")
    if "harmony" in methods:
        pending_harmony = []
        for seed in seeds:
            out = EMB_DIR / f"harmony{seed}.npy"
            receipt_path = TIMING_DIR / f"harmony_seed{seed}.json"
            if not receipt_outputs_complete(
                receipt_path,
                method="Harmony",
                seed=seed,
                outputs=[(out, (adata.n_obs, 20))],
                required_parameters=frozen_parameters("Harmony", seed),
            ):
                pending_harmony.append(seed)
        if not pending_harmony:
            print("all requested Harmony outputs are complete; skip PCA and Harmony", flush=True)

    if "harmony" in methods and pending_harmony:
        pca_receipt = base_receipt("Harmony_PCA_shared", None, sys.argv)
        pca_started = time.perf_counter()
        try:
            with Phase(pca_receipt, "scale_and_pca"):
                pca_data = adata.copy()
                sc.pp.scale(pca_data, max_value=10)
                sc.pp.pca(pca_data, n_comps=20, random_state=0)
                pca = np.asarray(pca_data.obsm["X_pca"], dtype=np.float32)
            finish_receipt(
                pca_receipt,
                TIMING_DIR / "harmony_pca_shared.json",
                pca_started,
                [],
            )
            for seed in pending_harmony:
                out = EMB_DIR / f"harmony{seed}.npy"
                receipt_path = TIMING_DIR / f"harmony_seed{seed}.json"
                started = time.perf_counter()
                receipt = base_receipt("Harmony", seed, sys.argv)
                receipt.update(
                    parameters=frozen_parameters("Harmony", seed),
                    packages=shared.get("packages", {}),
                    shared_setup_snapshot={
                        "common_receipt_path": str(shared_path),
                        "common_receipt_sha256": sha256_file(shared_path),
                        "common_status": shared.get("status"),
                        "common_input_h5ad_sha256": shared.get("input_h5ad_sha256"),
                        "common_load_seconds": shared.get("phases_seconds", {}).get("load_input", 0.0),
                        "pca_receipt_path": str(TIMING_DIR / "harmony_pca_shared.json"),
                        "pca_receipt_sha256": sha256_file(TIMING_DIR / "harmony_pca_shared.json"),
                        "pca_status": pca_receipt.get("status"),
                        "pca_input_h5ad_sha256": pca_receipt.get("input_h5ad_sha256"),
                        "pca_total_seconds": pca_receipt.get("total_seconds"),
                    },
                )
                error = None
                try:
                    with Phase(receipt, "fit_transform"):
                        harmony = hm.run_harmony(pca, adata.obs, ["batch"], random_state=seed)
                        embedding = orient_harmony(harmony.Z_corr, adata.n_obs)
                    with Phase(receipt, "save"):
                        atomic_save_npy(out, embedding)
                except Exception as caught:
                    import traceback

                    traceback.print_exc()
                    error = caught
                    failures.append(("Harmony", seed))
                finish_receipt(receipt, receipt_path, started, [out], error=error)
        except Exception as caught:
            finish_receipt(
                pca_receipt,
                TIMING_DIR / "harmony_pca_shared.json",
                pca_started,
                [],
                error=caught,
            )
            raise

    if "scvi" in methods:
        setup_started = time.perf_counter()
        setup_receipt = base_receipt("scVI_setup_shared", None, sys.argv)
        setup_error = None
        try:
            with Phase(setup_receipt, "setup_anndata"):
                scvi.model.SCVI.setup_anndata(adata, batch_key="batch")
        except Exception as caught:
            setup_error = caught
        finish_receipt(
            setup_receipt,
            TIMING_DIR / "scvi_setup_shared.json",
            setup_started,
            [],
            error=setup_error,
        )
        if setup_error is not None:
            raise setup_error
        setup_path = (
            TIMING_DIR / "shared" / f"scvi_setup_seeds_{seed_label}_pid{os.getpid()}.json"
        )
        atomic_json(setup_path, setup_receipt)
        atomic_json(TIMING_DIR / "scvi_setup_shared.json", setup_receipt)

        for seed in seeds:
            scvi_parameters = frozen_parameters("scVI", seed)
            cc_parameters = frozen_parameters("CellCharter", seed)
            z_path = EMB_DIR / f"scvi{seed}.npy"
            cc_path = EMB_DIR / f"cellcharter{seed}.npy"
            timing_path = TIMING_DIR / f"scvi_seed{seed}.json"
            cc_timing_path = TIMING_DIR / f"cellcharter_seed{seed}.json"
            scvi_complete = receipt_outputs_complete(
                timing_path,
                method="scVI",
                seed=seed,
                outputs=[(z_path, (adata.n_obs, 20))],
                required_parameters=scvi_parameters,
            )
            source_scvi_sha256 = sha256_file(z_path) if scvi_complete else None
            cc_complete = bool(
                source_scvi_sha256
                and receipt_outputs_complete(
                    cc_timing_path,
                    method="CellCharter",
                    seed=seed,
                    outputs=[(cc_path, (adata.n_obs, 40))],
                    required_top_level={"source_scvi_sha256": source_scvi_sha256},
                    required_parameters=cc_parameters,
                )
            )
            if scvi_complete and cc_complete:
                continue

            error = None
            if scvi_complete:
                z = validate_embedding(np.load(z_path, allow_pickle=False), adata.n_obs, "scVI")
            else:
                started = time.perf_counter()
                receipt = base_receipt("scVI", seed, sys.argv)
                receipt.update(
                    parameters=scvi_parameters,
                    packages=shared.get("packages", {}),
                    shared_setup_snapshot={
                        "common_receipt_path": str(shared_path),
                        "common_receipt_sha256": sha256_file(shared_path),
                        "common_status": shared.get("status"),
                        "common_input_h5ad_sha256": shared.get("input_h5ad_sha256"),
                        "common_load_seconds": shared.get("phases_seconds", {}).get("load_input", 0.0),
                        "cellcharter_graph_seconds": shared.get("phases_seconds", {}).get(
                            "cellcharter_graph", 0.0
                        ),
                        "setup_receipt_path": str(setup_path),
                        "setup_receipt_sha256": sha256_file(setup_path),
                        "setup_status": setup_receipt.get("status"),
                        "setup_input_h5ad_sha256": setup_receipt.get("input_h5ad_sha256"),
                        "setup_total_seconds": setup_receipt.get("total_seconds"),
                    },
                )
                try:
                    seed_everything(seed)
                    scvi.settings.seed = seed
                    torch.cuda.reset_peak_memory_stats()
                    with Phase(receipt, "model_initialization"):
                        model = scvi.model.SCVI(adata, n_layers=2, n_latent=20)
                    with Phase(receipt, "fit"):
                        model.train(
                            max_epochs=100,
                            use_gpu=True,
                            batch_size=500,
                            enable_progress_bar=False,
                            simple_progress_bar=False,
                        )
                    with Phase(receipt, "inference"):
                        z = validate_embedding(model.get_latent_representation(adata), adata.n_obs, "scVI")
                    with Phase(receipt, "save"):
                        atomic_save_npy(z_path, z)
                except Exception as caught:
                    import traceback

                    traceback.print_exc()
                    error = caught
                    failures.append(("scVI", seed))
                finish_receipt(receipt, timing_path, started, [z_path], error=error, torch_module=torch)
                if error is None:
                    source_scvi_sha256 = sha256_file(z_path)
                    # A newly fitted parent always invalidates any pre-existing
                    # derived CellCharter cache, even if its own file is intact.
                    cc_complete = False

            if error is None and not cc_complete:
                cc_started = time.perf_counter()
                cc_receipt = base_receipt("CellCharter", seed, sys.argv)
                cc_receipt.update(
                    parameters=cc_parameters,
                    packages=shared.get("packages", {}),
                    parent_method="scVI",
                    parent_receipt=str(timing_path),
                    source_scvi_sha256=source_scvi_sha256,
                    shared_setup_snapshot={
                        "common_receipt_path": str(shared_path),
                        "common_receipt_sha256": sha256_file(shared_path),
                        "common_status": shared.get("status"),
                        "common_input_h5ad_sha256": shared.get("input_h5ad_sha256"),
                        "common_total_seconds": shared.get("total_seconds"),
                        "setup_receipt_path": str(setup_path),
                        "setup_receipt_sha256": sha256_file(setup_path),
                        "setup_status": setup_receipt.get("status"),
                        "setup_input_h5ad_sha256": setup_receipt.get("input_h5ad_sha256"),
                        "setup_total_seconds": setup_receipt.get("total_seconds"),
                    },
                    runtime_semantics="incremental aggregation; end-to-end adds parent scVI total",
                )
                cc_error = None
                try:
                    with Phase(cc_receipt, "one_hop_aggregation"):
                        context = np.asarray(0.1 * (adjacency @ z), dtype=np.float32)
                        cc = validate_embedding(np.hstack((z, context)), adata.n_obs, "CellCharter")
                    with Phase(cc_receipt, "save"):
                        atomic_save_npy(cc_path, cc)
                except Exception as caught:
                    import traceback

                    traceback.print_exc()
                    cc_error = caught
                    failures.append(("CellCharter", seed))
                finish_receipt(cc_receipt, cc_timing_path, cc_started, [cc_path], error=cc_error)
                cc_payload = json.loads(cc_timing_path.read_text())
                parent_payload = json.loads(timing_path.read_text())
                cc_payload["incremental_seconds"] = cc_payload["total_seconds"]
                cc_payload["parent_scvi_seconds"] = parent_payload.get("total_seconds")
                cc_payload["end_to_end_seconds"] = (
                    cc_payload["incremental_seconds"] + cc_payload["parent_scvi_seconds"]
                    if isinstance(cc_payload["parent_scvi_seconds"], (int, float))
                    else None
                )
                atomic_json(cc_timing_path, cc_payload)
            if "model" in locals():
                del model
            gc.collect()
            torch.cuda.empty_cache()
    if failures:
        raise SystemExit(f"baseline failures: {failures}")


if __name__ == "__main__":
    main()
