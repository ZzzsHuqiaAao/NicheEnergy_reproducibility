"""Run the frozen CRC CODEX all-core SpiceMix baseline.

The primary run treats all 140 TMA cores as independent SpiceMix replicates,
constructs 10-NN graphs inside each replicate, and scatters the concatenated
latent states back to the frozen h5ad row order.

The historical notebook accidentally set ``Es_isempty=True`` after constructing
non-empty graphs, disabling the neighbour term.  The all-core primary derives
that flag from the actual edge lists, so the neighbour term remains active.

Environment example::

    micromamba run -n spicemix python run_spicemix.py --gpu 4 --seeds 0-9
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

SCRIPT_DIR = Path(__file__).resolve().parent
SPICEMIX_SOURCE = SCRIPT_DIR.parent / "spicemix"
sys.path.insert(0, str(SPICEMIX_SOURCE))
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import scanpy as sc
import torch
from model import SpiceMix
from pytorch_lightning.utilities.seed import seed_everything
from sklearn.neighbors import kneighbors_graph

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


N_OBS = 253_819
N_VARS = 56
N_CORES = 140
K = 20
N_NEIGHBORS = 10
N_WARMUP = 10
N_SPATIAL = 100


def atomic_save_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.save(handle, value)
    os.replace(temporary, path)


def output_is_complete(output: Path, receipt_path: Path, seed: int, method: str) -> bool:
    if not output.is_file() or not receipt_path.is_file():
        return False
    try:
        receipt = json.loads(receipt_path.read_text())
        parameters = receipt.get("parameters", {})
        if receipt.get("status") != "complete" or receipt.get("method") != method:
            return False
        if receipt.get("runner_protocol_version") != RUNNER_PROTOCOL_VERSION:
            return False
        if receipt.get("input_h5ad_sha256") != sha256_file(DATA_H5AD):
            return False
        if receipt.get("seed") != seed:
            return False
        if parameters != frozen_parameters(method, seed):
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
    output = EMB_DIR / f"spicemix{seed}.npy"
    receipt_path = TIMING_DIR / f"spicemix_seed{seed}.json"
    method = "SpiceMix"
    if output_is_complete(output, receipt_path, seed, method):
        print(f"{method} seed {seed}: complete output exists; skip", flush=True)
        return

    started = time.perf_counter()
    receipt = base_receipt(method, seed, sys.argv)
    receipt.update(
        parameters=frozen_parameters(method, seed),
        packages=package_versions(
            [
                "anndata",
                "scanpy",
                "numpy",
                "scipy",
                "scikit-learn",
                "torch",
                "pytorch-lightning",
            ]
        ),
        module_files={"SpiceMix": str((SPICEMIX_SOURCE / "model.py").resolve())},
        expected_input_shape=[N_OBS, N_VARS],
        graph_policy="140 independent graph_batch replicates with local 10-NN indices",
        cross_core_edges=0,
        historical_bug_fix=(
            "Es_isempty is derived from each actual E list; the historical forced-True "
            "flag is not available in this primary runner"
        ),
    )
    outputs = [output]
    error: BaseException | None = None

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("SpiceMix requires CUDA for this benchmark")
        torch.cuda.reset_peak_memory_stats()
        seed_everything(seed)

        with Phase(receipt, "input_load"):
            adata = sc.read_h5ad(DATA_H5AD)
        with Phase(receipt, "input_validation_and_replicate_split"):
            if adata.shape != (N_OBS, N_VARS):
                raise ValueError(f"unexpected input shape {adata.shape}")
            if "graph_batch" not in adata.obs or "spatial" not in adata.obsm:
                raise KeyError("input must contain graph_batch and spatial coordinates")
            groups = adata.obs["graph_batch"].astype(str).to_numpy()
            replicates = sorted(np.unique(groups).tolist())
            if len(replicates) != N_CORES:
                raise ValueError(f"expected {N_CORES} graph batches, found {len(replicates)}")
            replicate_indices = [np.flatnonzero(groups == replicate) for replicate in replicates]
            if min(map(len, replicate_indices)) <= N_NEIGHBORS:
                raise ValueError("a graph_batch has too few cells for 10-NN")
            concatenated_indices = np.concatenate(replicate_indices)
            if not np.array_equal(np.sort(concatenated_indices), np.arange(N_OBS)):
                raise RuntimeError("replicate indices do not partition the frozen row order")
            expression = (
                adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
            )
            expression = np.asarray(expression, dtype=np.float32)
            if not np.isfinite(expression).all() or float(expression.min()) < 0:
                raise ValueError("CRC SpiceMix input must be finite and non-negative")
            spatial = np.asarray(adata.obsm["spatial"], dtype=np.float64)
            Ys = [expression[index].copy() for index in replicate_indices]

        with Phase(receipt, "within_core_graph"):
            edge_lists = []
            directed_edges = 0
            for index in replicate_indices:
                adjacency = kneighbors_graph(
                    spatial[index],
                    n_neighbors=N_NEIGHBORS,
                    mode="connectivity",
                    include_self=False,
                ).tocsr()
                edges = [adjacency[row].indices.astype(np.int64) for row in range(adjacency.shape[0])]
                if any((edge < 0).any() or (edge >= len(index)).any() for edge in edges):
                    raise RuntimeError("SpiceMix graph has a non-local neighbour index")
                edge_lists.append(edges)
                directed_edges += int(adjacency.nnz)

        context = {"device": "cuda:0", "dtype": torch.float32}
        with Phase(receipt, "model_initialization"):
            obj = SpiceMix(
                K=K,
                lambda_Sigma_x_inv=1e-6,
                power_Sigma_x_inv=2,
                repli_list=replicates,
                context=context,
                context_Y=context,
            )
            row_sum_means = [float(Y.sum(1).mean()) for Y in Ys]
            if min(row_sum_means) <= 0 or not np.isfinite(row_sum_means).all():
                raise ValueError(f"invalid replicate row-sum means: {row_sum_means}")
            obj.Ys = [K * Y / row_mean for Y, row_mean in zip(Ys, row_sum_means)]
            obj.Gs = [N_VARS for _ in replicates]
            obj.GG = N_VARS
            obj.Ys = [torch.tensor(Y, **context) for Y in obj.Ys]
            obj.Es = edge_lists
            graph_empty = [sum(map(len, edges)) == 0 for edges in edge_lists]
            if any(graph_empty):
                raise RuntimeError("at least one within-core SpiceMix graph is empty")
            obj.Es_isempty = graph_empty
            if any(obj.Es_isempty):
                raise RuntimeError("SpiceMix Es_isempty unexpectedly contains True")
            obj.initialize(method="kmeans", random_state=seed)

        torch.cuda.synchronize()
        with Phase(receipt, "nonspatial_warmup"):
            for iteration in range(N_WARMUP):
                obj.estimate_weights(iteration, use_spatial=[False] * obj.num_repli)
                obj.estimate_parameters(iteration, use_spatial=[False] * obj.num_repli)
            obj.initialize_Sigma_x_inv()
            torch.cuda.synchronize()

        torch.cuda.synchronize()
        with Phase(receipt, "spatial_fit"):
            for iteration in range(1, N_SPATIAL + 1):
                obj.estimate_parameters(iteration, use_spatial=[True] * obj.num_repli)
                obj.estimate_weights(iteration, use_spatial=[True] * obj.num_repli)
            torch.cuda.synchronize()

        with Phase(receipt, "scatter_validation_and_output_write"):
            embedding_concatenated = torch.cat(obj.Xs).detach().cpu().numpy()
            embedding = np.empty((N_OBS, K), dtype=np.float32)
            embedding[concatenated_indices] = embedding_concatenated
            embedding = validate_embedding(embedding, N_OBS, method)
            if embedding.shape[1] != K:
                raise ValueError(f"unexpected SpiceMix width {embedding.shape[1]}")
            atomic_save_npy(output, embedding)

        receipt.update(
            n_cores=len(replicates),
            min_core_cells=min(map(len, replicate_indices)),
            max_core_cells=max(map(len, replicate_indices)),
            directed_within_core_edges=directed_edges,
            graph_empty_flags=obj.Es_isempty,
            es_isempty_derived_from_actual_edges=True,
            spatial_neighbour_term_active=True,
            output_shape=list(embedding.shape),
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
