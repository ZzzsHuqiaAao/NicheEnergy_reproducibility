"""Run STAGATE and STAGATE+Harmony on all CRC CODEX cores.

The historical hidden dimensions were ``[512, 30]`` and remain the primary
configuration.  If the seed-0 smoke run produces a recorded CUDA OOM, the
predeclared large-data fallback is ``[256, 30]``; the selected width is exposed
on the command line and recorded in every receipt.

Environment example::

    micromamba run -n graphst python run_stagate_harmony.py \
        --gpu 3 --seeds 0-9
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
    parser.add_argument(
        "--hidden-dims",
        default=512,
        type=int,
        choices=(512, 256),
        help="first hidden width (512 primary; 256 only after a recorded seed-0 OOM)",
    )
    return parser.parse_args()


ARGS = parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = ARGS.gpu

import harmonypy
import numpy as np
import scanpy as sc
import torch
import STAGATE_pyG

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DATA_H5AD,
    EMB_DIR,
    TIMING_DIR,
    Phase,
    atomic_json,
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
OUTPUT_DIM = 30
N_NEIGHBORS = 10
EPOCHS = 1_000


def atomic_save_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.save(handle, value)
    os.replace(temporary, path)


def output_is_complete(
    output: Path,
    receipt_path: Path,
    *,
    seed: int,
    method: str,
    hidden: int,
    source_sha256: str | None = None,
) -> bool:
    if not output.is_file() or not receipt_path.is_file():
        return False
    try:
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("status") != "complete":
            return False
        if receipt.get("method") != method or receipt.get("seed") != seed:
            return False
        if receipt.get("runner_protocol_version") != RUNNER_PROTOCOL_VERSION:
            return False
        if receipt.get("input_h5ad_sha256") != sha256_file(DATA_H5AD):
            return False
        if receipt.get("parameters", {}) != frozen_parameters(
            method, seed, stagate_hidden=hidden
        ):
            return False
        if source_sha256 is not None and receipt.get("source_stagate_sha256") != source_sha256:
            return False
        value = np.load(output, mmap_mode="r")
        if value.shape != (N_OBS, OUTPUT_DIM) or value.dtype != np.float32 or not np.isfinite(value).all():
            return False
        recorded = next(
            item.get("sha256")
            for item in receipt.get("outputs", [])
            if item.get("path") == str(output)
        )
        return recorded == sha256_file(output)
    except Exception:
        return False


def offset_core_coordinates(adata) -> tuple[float, list[str]]:
    """Tile each core on x with a gap larger than any within-core diameter."""
    adata.obs["graph_batch"] = adata.obs["graph_batch"].astype(str).astype("category")
    groups = adata.obs["graph_batch"].astype(str).to_numpy()
    cores = sorted(np.unique(groups).tolist())
    if len(cores) != N_CORES:
        raise ValueError(f"expected {N_CORES} graph batches, found {len(cores)}")
    if min(np.count_nonzero(groups == core) for core in cores) <= N_NEIGHBORS:
        raise ValueError("a graph_batch has too few cells for 10-NN")

    spatial = np.asarray(adata.obsm["spatial"], dtype=np.float64).copy()
    if spatial.shape != (N_OBS, 2) or not np.isfinite(spatial).all():
        raise ValueError(f"invalid spatial coordinates {spatial.shape}")
    global_span = float(np.ptp(spatial, axis=0).max())
    tile_span = global_span * 3.0 + 1_000.0
    for number, core in enumerate(cores):
        mask = groups == core
        spatial[mask, 0] = spatial[mask, 0] - spatial[mask, 0].min() + number * tile_span
    adata.obsm["spatial"] = spatial
    return tile_span, cores


def verify_disconnected_graph(adata) -> tuple[int, int]:
    network = adata.uns["Spatial_Net"]
    core_by_cell = adata.obs["graph_batch"].astype(str).to_dict()
    left = network["Cell1"].map(core_by_cell)
    right = network["Cell2"].map(core_by_cell)
    if left.isna().any() or right.isna().any():
        raise RuntimeError("STAGATE graph contains an unresolvable cell identifier")
    cross_core = int(np.count_nonzero(left.to_numpy() != right.to_numpy()))
    if cross_core:
        raise RuntimeError(f"STAGATE graph has {cross_core} cross-core edges")
    return int(len(network)), cross_core


def run_stagate(seed: int) -> dict:
    output = EMB_DIR / f"STAGATE{seed}.npy"
    receipt_path = TIMING_DIR / f"stagate_seed{seed}.json"
    if output_is_complete(
        output,
        receipt_path,
        seed=seed,
        method="STAGATE",
        hidden=ARGS.hidden_dims,
    ):
        print(f"STAGATE seed {seed}: complete output exists; skip", flush=True)
        return json.loads(receipt_path.read_text())

    started = time.perf_counter()
    receipt = base_receipt("STAGATE", seed, sys.argv)
    receipt.update(
        parameters=frozen_parameters("STAGATE", seed, stagate_hidden=ARGS.hidden_dims),
        packages=package_versions(
            ["anndata", "scanpy", "numpy", "pandas", "scikit-learn", "torch", "torch-geometric"]
        ),
        module_files={"STAGATE_pyG": str(Path(STAGATE_pyG.__file__).resolve())},
        expected_input_shape=[N_OBS, N_VARS],
        graph_policy="one global disconnected graph after deterministic core tiling",
        large_data_adaptation=(
            "predeclared CUDA-OOM fallback: hidden_dims [256, 30] instead of "
            "the historical [512, 30]"
            if ARGS.hidden_dims == 256
            else None
        ),
    )
    outputs = [output]
    error: BaseException | None = None

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("STAGATE requires CUDA for this benchmark")
        torch.cuda.reset_peak_memory_stats()

        with Phase(receipt, "input_load"):
            adata = sc.read_h5ad(DATA_H5AD)
        with Phase(receipt, "coordinate_tiling_and_validation"):
            if adata.shape != (N_OBS, N_VARS):
                raise ValueError(f"unexpected input shape {adata.shape}")
            if "graph_batch" not in adata.obs or "spatial" not in adata.obsm:
                raise KeyError("input must contain graph_batch and spatial coordinates")
            tile_span, cores = offset_core_coordinates(adata)

        with Phase(receipt, "within_core_graph"):
            STAGATE_pyG.Cal_Spatial_Net(
                adata,
                k_cutoff=N_NEIGHBORS,
                model="KNN",
            )
            n_edges, cross_core_edges = verify_disconnected_graph(adata)

        torch.cuda.synchronize()
        with Phase(receipt, "fit_and_inference"):
            trained = STAGATE_pyG.train_STAGATE(
                adata,
                hidden_dims=[ARGS.hidden_dims, OUTPUT_DIM],
                n_epochs=EPOCHS,
                key_added=f"STAGATE_{seed}",
                random_seed=seed,
                device=torch.device("cuda:0"),
            )
            torch.cuda.synchronize()
            embedding = np.asarray(trained.obsm[f"STAGATE_{seed}"], dtype=np.float32)

        with Phase(receipt, "validation_and_output_write"):
            embedding = validate_embedding(embedding, N_OBS, "STAGATE")
            if embedding.shape[1] != OUTPUT_DIM:
                raise ValueError(f"unexpected STAGATE width {embedding.shape[1]}")
            atomic_save_npy(output, embedding)

        receipt.update(
            n_cores=len(cores),
            coordinate_tile_span=tile_span,
            directed_within_core_edges=n_edges,
            cross_core_edges=cross_core_edges,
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
    return json.loads(receipt_path.read_text())


def run_harmony(seed: int, parent_receipt: dict) -> None:
    source = EMB_DIR / f"STAGATE{seed}.npy"
    output = EMB_DIR / f"STAGATE_harmony{seed}.npy"
    receipt_path = TIMING_DIR / f"stagate_harmony_seed{seed}.json"
    source_sha256 = sha256_file(source)
    if output_is_complete(
        output,
        receipt_path,
        seed=seed,
        method="STAGATE+Harmony",
        hidden=ARGS.hidden_dims,
        source_sha256=source_sha256,
    ):
        print(f"STAGATE+Harmony seed {seed}: complete output exists; skip", flush=True)
        return

    started = time.perf_counter()
    receipt = base_receipt("STAGATE+Harmony", seed, sys.argv)
    receipt.update(
        parameters=frozen_parameters(
            "STAGATE+Harmony", seed, stagate_hidden=ARGS.hidden_dims
        ),
        packages=package_versions(["anndata", "scanpy", "numpy", "harmonypy"]),
        source_stagate=str(source),
        source_stagate_sha256=source_sha256,
        parent_method="STAGATE",
        parent_receipt=str(TIMING_DIR / f"stagate_seed{seed}.json"),
        runtime_semantics="incremental Harmony time plus STAGATE-to-Harmony end-to-end time",
    )
    outputs = [output]
    error: BaseException | None = None

    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with Phase(receipt, "input_embedding_and_metadata_load"):
            embedding = np.asarray(np.load(source), dtype=np.float64)
            backed = sc.read_h5ad(DATA_H5AD, backed="r")
            metadata = backed.obs[["batch"]].copy()
            backed.file.close()
            metadata["batch"] = metadata["batch"].astype(str).astype("category")
        with Phase(receipt, "harmony_fit_transform"):
            harmony = harmonypy.run_harmony(
                embedding,
                metadata,
                ["batch"],
                random_state=seed,
            )
            corrected = np.asarray(harmony.Z_corr)
            if corrected.shape[0] != N_OBS and corrected.shape[1] == N_OBS:
                corrected = corrected.T
        with Phase(receipt, "validation_and_output_write"):
            corrected = validate_embedding(corrected, N_OBS, "STAGATE+Harmony")
            if corrected.shape[1] != OUTPUT_DIM:
                raise ValueError(f"unexpected STAGATE+Harmony width {corrected.shape[1]}")
            atomic_save_npy(output, corrected)
        receipt["output_shape"] = list(corrected.shape)
    except BaseException as caught:
        error = caught
    finally:
        finish_receipt(receipt, receipt_path, started, outputs, error=error, torch_module=torch)
        payload = json.loads(receipt_path.read_text())
        payload["incremental_seconds"] = payload["total_seconds"]
        parent_seconds = parent_receipt.get("total_seconds")
        payload["parent_stagate_seconds"] = parent_seconds
        payload["end_to_end_seconds"] = (
            parent_seconds + payload["incremental_seconds"]
            if isinstance(parent_seconds, (int, float))
            else None
        )
        atomic_json(receipt_path, payload)

    if error is not None:
        raise error


def main() -> None:
    seeds = list(parse_seed_range(ARGS.seeds))
    if any(seed > 9 for seed in seeds):
        raise ValueError("the frozen primary seed set is 0-9")
    for seed in seeds:
        parent_receipt = run_stagate(seed)
        run_harmony(seed, parent_receipt)


if __name__ == "__main__":
    main()
