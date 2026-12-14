#!/usr/bin/env python
"""Fresh-process scVI, dataset-native Harmony, or staged CellCharter timing."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any


PROCESS_STARTED = time.perf_counter()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "4"

from benchmark_definitions import (
    CELLCHARTER_WHEEL,
    CELLCHARTER_WHEEL_SHA256,
    DATASETS,
    frozen_parameters,
    runtime_requires_gpu,
)
from common import (
    ContentionMonitor,
    Phase,
    atomic_save_npy,
    base_receipt,
    complete_receipt,
    configure_cpu_affinity,
    configure_torch_threads,
    completed_output_is_valid,
    embedding_paths,
    ensure_result_dirs,
    freeze_implementation_sources,
    implementation_code_manifest,
    package_versions,
    preflight_gpu,
    receipt_path,
    refuse_existing_partial,
    set_thread_environment,
    sha256_file,
    synchronize_cuda,
    validate_embedding,
)


METHOD_CHOICES = ("scVI", "Harmony", "CellCharter")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    parser.add_argument("--method", required=True, choices=METHOD_CHOICES)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--gpu", type=int, choices=(2, 3, 4))
    parser.add_argument("--evidence-tier", choices=("formal", "observed"), default="formal")
    parser.add_argument("--allow-contended", action="store_true")
    parser.add_argument("--contract-only", action="store_true")
    return parser.parse_args()


def orient_harmony(value: Any, n_obs: int) -> Any:
    import numpy as np

    result = np.asarray(value)
    if result.shape[0] != n_obs and result.ndim == 2 and result.shape[1] == n_obs:
        result = result.T
    return validate_embedding(result, n_obs, "Harmony")


def within_batch_adjacency(
    adata: Any, batch_key: str, n_neighbors: int, *, symmetrize: bool
) -> Any:
    import numpy as np
    import scipy.sparse as sp
    from sklearn.neighbors import kneighbors_graph

    groups = adata.obs[batch_key].astype(str).to_numpy()
    xy = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    rows: list[int] = []
    columns: list[int] = []
    for group in sorted(set(groups)):
        index = np.flatnonzero(groups == group)
        if len(index) < 2:
            continue
        graph = kneighbors_graph(
            xy[index], n_neighbors=min(n_neighbors, len(index) - 1),
            mode="connectivity", include_self=False,
        ).tocoo()
        rows.extend(index[graph.row])
        columns.extend(index[graph.col])
    adjacency = sp.coo_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, columns)),
        shape=(adata.n_obs, adata.n_obs),
    ).tocsr()
    if symmetrize:
        adjacency = adjacency.maximum(adjacency.T).tocsr()
    source, target = adjacency.nonzero()
    cross_edges = int(np.sum(groups[source] != groups[target]))
    if cross_edges:
        raise RuntimeError(f"CellCharter graph contains {cross_edges} cross-batch edges")
    return adjacency


def normalize_sparse_rows(matrix: Any) -> Any:
    import numpy as np
    import scipy.sparse as sp

    degree = np.asarray(matrix.sum(axis=1)).ravel()
    inverse = np.zeros_like(degree, dtype=np.float64)
    positive = degree > 0
    inverse[positive] = 1.0 / degree[positive]
    return sp.diags(inverse) @ matrix


def cellcharter_ring_embedding(adjacency: Any, z: Any, n_layers: int) -> Any:
    """Exact CellCharter 0.3.5 Boolean-ring mean recursion."""
    import numpy as np

    adjacency = adjacency.astype(bool).tocsr()
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    hop = adjacency.copy()
    visited = adjacency.copy()
    visited.setdiag(True)
    result = [np.asarray(z, dtype=np.float32)]
    for layer in range(1, n_layers + 1):
        if layer > 1:
            # Boolean sparse multiplication is reachability.  Keep this Boolean:
            # multiplying by numeric path counts was the audited historical bug.
            hop = hop @ adjacency
            hop = hop > visited
            visited = visited + hop
        result.append(
            np.asarray(normalize_sparse_rows(hop) @ z, dtype=np.float32)
        )
    return np.hstack(result).astype(np.float32, copy=False)


def load_official_cellcharter_aggregate() -> tuple[Any, dict[str, Any]]:
    """Execute only the dependency-light helper block from a hash-locked wheel."""
    import warnings
    from typing import Optional, Union
    from zipfile import ZipFile

    import numpy as np
    import scipy.sparse as sps
    from scipy.sparse import spdiags
    from tqdm.auto import tqdm

    wheel_hash = sha256_file(CELLCHARTER_WHEEL)
    if wheel_hash != CELLCHARTER_WHEEL_SHA256:
        raise RuntimeError(
            f"CellCharter wheel hash mismatch: {wheel_hash} != {CELLCHARTER_WHEEL_SHA256}"
        )
    member = "cellcharter/gr/_aggr.py"
    with ZipFile(CELLCHARTER_WHEEL) as archive:
        source_bytes = archive.read(member)
    source = source_bytes.decode("utf-8")
    start = source.index("def _aggregate_mean")
    stop = source.index("\n\n@d.dedent")
    helper_source = source[start:stop]
    if "adj_hop = adj_hop > adj_visited" not in helper_source:
        raise RuntimeError("official CellCharter source lacks the Boolean-ring step")
    if ".multiply(adj_hop)" in helper_source:
        raise RuntimeError("official CellCharter source unexpectedly retains path counts")
    namespace: dict[str, Any] = {
        "warnings": warnings,
        "Optional": Optional,
        "Union": Union,
        "np": np,
        "sps": sps,
        "spdiags": spdiags,
        "tqdm": tqdm,
    }
    exec(
        compile(
            "from __future__ import annotations\n" + helper_source,
            f"{CELLCHARTER_WHEEL}!/{member}",
            "exec",
        ),
        namespace,
    )
    return namespace["_aggregate_neighbors"], {
        "wheel": str(CELLCHARTER_WHEEL),
        "wheel_sha256": wheel_hash,
        "wheel_member": member,
        "wheel_member_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "executed_helper_block_sha256": hashlib.sha256(
            helper_source.encode("utf-8")
        ).hexdigest(),
    }


def cellcharter_self_test() -> dict[str, Any]:
    """Compare the local Boolean-ring result with official CellCharter 0.3.5."""
    import numpy as np
    import scipy.sparse as sp

    adjacency = sp.csr_matrix(
        np.asarray(
            [
                [0, 1, 0, 0, 0, 0],
                [1, 0, 1, 1, 0, 0],
                [0, 1, 0, 0, 1, 0],
                [0, 1, 0, 0, 1, 0],
                [0, 0, 1, 1, 0, 1],
                [0, 0, 0, 0, 1, 0],
            ],
            dtype=float,
        )
    )
    z = np.arange(18, dtype=np.float32).reshape(6, 3) / 7.0
    local = cellcharter_ring_embedding(adjacency, z, 2)
    official, source_receipt = load_official_cellcharter_aggregate()
    expected = np.asarray(
        official(
            adj=adjacency,
            X=z,
            nhood_layers=[0, 1, 2],
            aggregations=["mean"],
            disable_tqdm=True,
        ),
        dtype=np.float32,
    )
    maximum = float(np.max(np.abs(local - expected)))
    if maximum > 1e-6:
        raise AssertionError(f"CellCharter 0.3.5 equivalence failed: {maximum}")
    return {
        "passed": True,
        "local_vs_official_0p3p5_max_abs_difference": maximum,
        "source_receipt": source_receipt,
    }


def run_scvi(args: argparse.Namespace, receipt: dict[str, Any], adata: Any, outputs: list[Path]) -> tuple[float, Any]:
    import torch
    import scvi
    from pytorch_lightning.utilities.seed import seed_everything

    parameters = receipt["parameters"]
    configure_torch_threads(torch)
    scvi_root = Path(scvi.__file__).resolve().parent
    freeze_implementation_sources(receipt, (scvi_root,))
    synchronize_cuda(torch)
    started = time.perf_counter()
    if parameters["protein_nonnegative_shift"]:
        import numpy as np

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
        scvi.model.SCVI.setup_anndata(adata, **setup)
    seed_everything(args.seed, workers=True)
    scvi.settings.seed = args.seed
    torch.cuda.reset_peak_memory_stats()
    with Phase(receipt, "model_initialization", torch):
        model = scvi.model.SCVI(
            adata,
            n_layers=parameters["n_layers"],
            n_latent=parameters["n_latent"],
            gene_likelihood=parameters["gene_likelihood"],
        )
    train: dict[str, Any] = {
        "max_epochs": parameters["max_epochs"],
        "use_gpu": True,
        "enable_progress_bar": False,
        "simple_progress_bar": False,
    }
    if parameters["batch_size"] is not None:
        train["batch_size"] = parameters["batch_size"]
    if parameters["train_size"] is not None:
        train["train_size"] = parameters["train_size"]
    with Phase(receipt, "fit", torch):
        model.train(**train)
    with Phase(receipt, "inference", torch):
        z = validate_embedding(model.get_latent_representation(adata), adata.n_obs, "scVI")
    with Phase(receipt, "save", torch):
        atomic_save_npy(outputs[0], z)
    synchronize_cuda(torch)
    receipt.update(
        packages=package_versions(
            ("anndata", "numpy", "pytorch-lightning", "scanpy", "scvi-tools", "torch")
        ),
        implementation_module=scvi.__file__,
    )
    return time.perf_counter() - started, torch


def run_harmony(args: argparse.Namespace, receipt: dict[str, Any], adata: Any, outputs: list[Path]) -> tuple[float, Any]:
    import harmonypy as hm
    import numpy as np
    import scanpy as sc
    import torch

    parameters = receipt["parameters"]
    configure_torch_threads(torch)
    harmony_root = Path(hm.__file__).resolve().parent
    freeze_implementation_sources(receipt, (harmony_root, torch.__file__))
    timing_torch = torch if parameters["harmony_device"] == "cuda" else None
    synchronize_cuda(timing_torch)
    started = time.perf_counter()
    with Phase(receipt, "preprocessing_and_pca", timing_torch):
        work = adata.copy()
        if args.dataset == "WB":
            work.X = work.layers["counts"].copy()
        if parameters["normalize_total"]:
            normalize_kwargs = {}
            if parameters["normalize_total_target_sum"] is not None:
                normalize_kwargs["target_sum"] = parameters["normalize_total_target_sum"]
            sc.pp.normalize_total(work, **normalize_kwargs)
            sc.pp.log1p(work)
        if parameters["scale_max_value"] is not None:
            sc.pp.scale(work, max_value=parameters["scale_max_value"])
        sc.pp.pca(
            work,
            n_comps=parameters["pca_n_components"],
            random_state=parameters["pca_random_state"],
        )
        pca = np.asarray(work.obsm["X_pca"], dtype=np.float32)
    with Phase(receipt, "fit", timing_torch):
        harmony = hm.run_harmony(
            pca,
            work.obs,
            [parameters["batch_key"]],
            random_state=parameters["harmony_random_state"],
            device=parameters["harmony_device"],
        )
        embedding = orient_harmony(harmony.Z_corr, work.n_obs)
    with Phase(receipt, "save", timing_torch):
        atomic_save_npy(outputs[0], embedding)
    synchronize_cuda(timing_torch)
    receipt.update(
        packages=package_versions(
            ("anndata", "harmonypy", "numpy", "scanpy", "scikit-learn", "torch")
        ),
        implementation_module=hm.__file__,
        device_class=parameters["device_class"],
        harmony_device=parameters["harmony_device"],
        cuda_forced_hidden=parameters["harmony_device"] == "cpu",
        harmony_random_state=parameters["harmony_random_state"],
        harmony_seed_semantics=parameters["harmony_seed_semantics"],
    )
    return time.perf_counter() - started, timing_torch


def run_cellcharter(
    args: argparse.Namespace, receipt: dict[str, Any], adata: Any, outputs: list[Path]
) -> tuple[float, None]:
    import numpy as np
    from sklearn.neighbors import kneighbors_graph

    parameters = receipt["parameters"]
    freeze_implementation_sources(
        receipt, (sys.modules[kneighbors_graph.__module__].__file__, CELLCHARTER_WHEEL)
    )
    official_self_test = cellcharter_self_test()
    parent_receipt_path = receipt_path(args.dataset, "scVI", args.seed, args.evidence_tier)
    parent_output = embedding_paths(args.dataset, "scVI", args.seed, args.evidence_tier)[0]
    if not completed_output_is_valid(args.dataset, "scVI", args.seed, args.evidence_tier):
        raise RuntimeError(
            f"CellCharter requires the matching scVI campaign output: {parent_receipt_path}"
        )
    parent = json.loads(parent_receipt_path.read_text())
    started = time.perf_counter()
    with Phase(receipt, "graph_construction"):
        adjacency = within_batch_adjacency(
            adata,
            parameters["graph_batch_key"],
            parameters["n_neighbors"],
            symmetrize=parameters["adjacency_symmetrize"],
        )
    with Phase(receipt, "load_parent_scvi"):
        z = validate_embedding(np.load(parent_output, allow_pickle=False), adata.n_obs, "parent scVI")
    with Phase(receipt, "aggregation"):
        degree = np.asarray(adjacency.sum(axis=1)).ravel()
        if parameters["definition"] == "proper_one_hop_mean":
            if parameters["n_layers"] != 1 or parameters["adjacency_symmetrize"]:
                raise RuntimeError("one-hop CellCharter requires directed KNN10")
            if not np.all(degree == parameters["n_neighbors"]):
                raise RuntimeError(
                    "directed KNN degree drifted from 10: "
                    f"range=({degree.min()}, {degree.max()})"
                )
        elif parameters["definition"] == "official_boolean_ring_means_two_hops":
            if parameters["n_layers"] != 2:
                raise RuntimeError("Boolean-ring CellCharter contract requires two hops")
        else:
            raise ValueError(parameters["definition"])
        embedding = cellcharter_ring_embedding(
            adjacency, z, parameters["n_layers"]
        )
        embedding = validate_embedding(embedding, adata.n_obs, "CellCharter")
    with Phase(receipt, "save"):
        atomic_save_npy(outputs[0], embedding)
    incremental = time.perf_counter() - started
    parent_seconds = parent.get("representation_pipeline_seconds")
    if not isinstance(parent_seconds, (int, float)):
        raise RuntimeError("parent scVI receipt lacks representation_pipeline_seconds")
    parent_fit = parent.get("fit_seconds")
    parent_cold = parent.get("cold_start_plus_pipeline_seconds")
    if not isinstance(parent_fit, (int, float)):
        raise RuntimeError("parent scVI receipt lacks fit_seconds")
    if not isinstance(parent_cold, (int, float)):
        raise RuntimeError("parent scVI receipt lacks cold_start_plus_pipeline_seconds")
    receipt.update(
        device_class="hybrid_gpu_scvi_parent_cpu_aggregation",
        parent_method="scVI",
        parent_receipt=str(parent_receipt_path),
        parent_receipt_sha256=sha256_file(parent_receipt_path),
        parent_output_sha256=sha256_file(parent_output),
        parent_evidence_tier=parent.get("evidence_tier"),
        parent_formal_eligible=bool(parent.get("formal_eligible")),
        parent_scvi_seconds=float(parent_seconds),
        parent_cold_start_plus_pipeline_seconds=float(parent_cold),
        incremental_seconds=incremental,
        end_to_end_seconds=float(parent_seconds) + incremental,
        # CellCharter aggregation is deterministic and has no learned child
        # fit; the end-to-end fit-only value is therefore the parent scVI fit.
        end_to_end_fit_seconds=float(parent_fit),
        graph={
            "n_edges": int(adjacency.nnz),
            "cross_graph_batch_edges": 0,
            "symmetrized": parameters["adjacency_symmetrize"],
            "semantics": parameters["adjacency_semantics"],
            "degree_min": float(degree.min()),
            "degree_max": float(degree.max()),
        },
        official_cellcharter_0p3p5_self_test=official_self_test,
        packages=package_versions(("anndata", "numpy", "scikit-learn", "scipy")),
    )
    return float(parent_seconds) + incremental, None


def main() -> None:
    args = arguments()
    parameters = frozen_parameters(args.dataset, args.method, args.seed)
    if args.contract_only:
        print(json.dumps(parameters, indent=2, sort_keys=True))
        return
    if not runtime_requires_gpu(args.dataset, args.method):
        if args.gpu is not None:
            raise ValueError(f"{args.dataset}/{args.method} child is CPU-only; omit --gpu")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        physical_gpu = None
    else:
        if args.gpu is None:
            raise ValueError(f"{args.method} requires --gpu")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        physical_gpu = args.gpu
    if args.allow_contended != (args.evidence_tier == "observed"):
        raise ValueError("observed mode requires both --allow-contended and --evidence-tier observed")
    configure_cpu_affinity(args.evidence_tier)
    set_thread_environment()
    ensure_result_dirs()
    if completed_output_is_valid(args.dataset, args.method, args.seed, args.evidence_tier):
        print(f"complete {args.method} {args.dataset} seed {args.seed}; skip", flush=True)
        return
    refuse_existing_partial(args.dataset, args.method, args.seed, args.evidence_tier)

    outputs = embedding_paths(args.dataset, args.method, args.seed, args.evidence_tier)
    destination = receipt_path(args.dataset, args.method, args.seed, args.evidence_tier)
    receipt = base_receipt(
        args.dataset, args.method, args.seed, sys.argv, physical_gpu,
        args.evidence_tier, args.allow_contended, Path(__file__).resolve()
    )
    preflight_gpu(receipt)
    monitor = ContentionMonitor(physical_gpu)
    error: BaseException | None = None
    pipeline_seconds: float | None = None
    torch_module = None
    with monitor:
        try:
            with Phase(receipt, "input_load"):
                from data_loader import describe_loaded, load_dataset

                adata = load_dataset(args.dataset)
            receipt["input_loaded"] = describe_loaded(adata, args.dataset)
            if args.method == "scVI":
                pipeline_seconds, torch_module = run_scvi(args, receipt, adata, outputs)
            elif args.method == "Harmony":
                pipeline_seconds, torch_module = run_harmony(args, receipt, adata, outputs)
            else:
                pipeline_seconds, torch_module = run_cellcharter(args, receipt, adata, outputs)
        except BaseException as caught:
            error = caught
            traceback.print_exc()
    complete_receipt(
        receipt, destination, outputs, monitor=monitor,
        process_started=PROCESS_STARTED, pipeline_seconds=pipeline_seconds,
        error=error, torch_module=torch_module,
    )
    if error is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
