"""Dependency-free frozen definitions for the final five-dataset runtime study.

Every runner, launcher, receipt validator, summary and plot imports this file so
that a timing cannot silently use a different input, seed, method roster or
configuration.  Paths deliberately resolve through the active checkout rather
than through external source-code aliases.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any


PROJECT = Path("@WORKSPACE@")
REPRO = PROJECT / "SIMVI_reproducibility"
SCRIPT_ROOT = REPRO / "benchmarking/runtime_stg_spicemix_idle_rerun_20260916"
RESULT_ROOT = PROJECT / "results/runtime_stg_spicemix_idle_rerun_20260916"
FROZEN_INPUT_MANIFEST = RESULT_ROOT / "manifests/frozen_inputs.json"
PROTOCOL_VERSION = "runtime_final_five_20260915_v4_stg_spicemix_idle_gpu_rerun_20260916"
SEEDS = (0, 1, 2)
DEFAULT_GPUS = (2, 3, 4)
THREADS = 4
CELLCHARTER_WHEEL = (
    PROJECT
    / "results/biology_v2_20260819/cottrazm_boundary/baseline_comparison/"
    "software/cellcharter-0.3.5-py3-none-any.whl"
)
CELLCHARTER_WHEEL_SHA256 = "c8fe08da4930704bc10132ca758e7a8c1725e24886f68aaf8f6b968745b2d697"

ENV_ROOT = Path("@ENV_ROOT@")
PYTHONS = {
    "core": ENV_ROOT / "simvi/bin/python",
    "graphst": ENV_ROOT / "graphst/bin/python",
    "spicemix": ENV_ROOT / "spicemix/bin/python",
    "starling": ENV_ROOT / "starling/bin/python",
    "decipher": ENV_ROOT / "pyg_benchmark/bin/python",
    "nsf": ENV_ROOT / "nsf/bin/python",
}


DATASETS: dict[str, dict[str, Any]] = {
    "MTG": {
        "inputs": [
            REPRO / "datasets/mtg_merfish/H18.06.006.MTG.4000.expand.rep1.h5ad",
            REPRO / "datasets/mtg_merfish/H18.06.006.MTG.4000.expand.rep2.h5ad",
            REPRO / "datasets/mtg_merfish/H18.06.006.MTG.4000.expand.rep3.h5ad",
        ],
        "expected_shape": (11_059, 4_000),
        "obs_names_sha256": "d086bcc0a2465c10b0cb9f8d4c8c522b4eb0a5dde0629b0969ac8288af653211",
        "var_names_sha256": "754d08ffe8e9adcd764c21584c09d74e53dddb5ec5dff85135ac23293f13b10b",
        "modality": "transcript",
        "batch_key": "batch",
        "graph_batch_key": "batch",
        "count_layer": None,
        "nicheenergy_distribution": "zinb",
        "nicheenergy_neighbors": 40,
        "nicheenergy_batch_size": 512,
        "nicheenergy_adv_weight": 10.0,
        "scvi_n_layers": 2,
        "scvi_batch_size": 500,
        "scvi_train_size": None,
        "harmony_normalize": True,
        "harmony_target_sum": None,
        "harmony_scale_max": None,
        "harmony_n_pcs": 50,
        "cellcharter_definition": "proper_one_hop_mean",
        "cellcharter_layers": 1,
    },
    "STG": {
        "inputs": [REPRO / "datasets/stg_merfish/stg_concat.h5ad"],
        "expected_shape": (14_924, 3_999),
        "obs_names_sha256": "51df945fe03c3fa4819fbd4a88ccd19a0757eaf092269413e7be214279de3e8a",
        "var_names_sha256": "7f059ce45bdf93045764320d54504428ebd520fec9a2fb88ac81b84f48f7a5fe",
        "modality": "transcript",
        "batch_key": "batch",
        "graph_batch_key": "batch",
        "count_layer": None,
        "nicheenergy_distribution": "zinb",
        "nicheenergy_neighbors": 40,
        "nicheenergy_batch_size": 512,
        "nicheenergy_adv_weight": 10.0,
        "scvi_n_layers": 2,
        "scvi_batch_size": 500,
        "scvi_train_size": None,
        "harmony_normalize": True,
        "harmony_target_sum": 10_000,
        "harmony_scale_max": 10,
        "harmony_n_pcs": 30,
        "cellcharter_definition": "official_boolean_ring_means_two_hops",
        "cellcharter_layers": 2,
        "cellcharter_adjacency_symmetrize": True,
    },
    "CosMx": {
        "inputs": [REPRO / "datasets/cosmx_lymph/lymph_node_niche_annotated.h5ad"],
        "expected_shape": (19_718, 1_227),
        "obs_names_sha256": "10e855faecca6b688596cc114daba6bab06815fe08fa2d6be85049e6c7e9d854",
        "var_names_sha256": "37e5e01fbab4291126b41ab587440beb8323fe24278b3e5d66058b1b13319d13",
        "source_shape": (19_718, 6_195),
        "modality": "transcript",
        "batch_key": "batch",
        "graph_batch_key": "batch",
        "count_layer": None,
        "loader_transform": "raw_counts_intersect_current_var_then_highly_variable",
        "nicheenergy_distribution": "zinb",
        "nicheenergy_neighbors": 10,
        "nicheenergy_batch_size": 500,
        "nicheenergy_adv_weight": 10.0,
        "scvi_n_layers": 2,
        "scvi_batch_size": 500,
        "scvi_train_size": None,
        "scvi_provenance": "benchmarking/cosmx_lymph/cellcharter_proper.py (2026-06-06 overwrite)",
        "harmony_normalize": True,
        "harmony_target_sum": None,
        "harmony_scale_max": None,
        "harmony_n_pcs": 50,
        "cellcharter_definition": "official_boolean_ring_means_two_hops",
        "cellcharter_layers": 2,
        "cellcharter_adjacency_symmetrize": False,
    },
    "CRC": {
        "inputs": [
            REPRO
            / "datasets/crc_codex/CRC_codex_sif_input_valid_niche_selected3spots_18_36A_4_8B_9_17B.h5ad"
        ],
        "expected_shape": (9_595, 56),
        "obs_names_sha256": "0bb16d86de4af97995f12adb029489d391666b54009c51f46605df7e4af56c57",
        "var_names_sha256": "3b27c3e48204dce652ce9585d6e0af176777cc9f4490ae246cf51ae542c48aa0",
        "modality": "protein",
        "batch_key": "batch",
        "graph_batch_key": "patient_spot",
        "count_layer": None,
        "loader_transform": "patient_spot=patients+'_'+spots",
        "nicheenergy_distribution": "normal",
        "nicheenergy_neighbors": 10,
        "nicheenergy_batch_size": 500,
        "nicheenergy_adv_weight": 1.0,
        "nicheenergy_validation_size": 0.005,
        "scvi_n_layers": 2,
        "scvi_batch_size": 500,
        "scvi_train_size": None,
        "harmony_normalize": False,
        "harmony_target_sum": None,
        "harmony_scale_max": 10,
        "harmony_n_pcs": 20,
        "cellcharter_definition": "proper_one_hop_mean",
        "cellcharter_layers": 1,
    },
    "WB": {
        "inputs": [
            REPRO
            / "datasets/whole_brain_merfish/MERFISH_animal2_subset_fig25_35_37.h5ad"
        ],
        "expected_shape": (122_564, 1_120),
        "obs_names_sha256": "37a86de9c943038a03db9c979f89dd03e4383713cd60a9b5983981b872ccdafc",
        "var_names_sha256": "c261c74865e23e6d364dafbaf9eb79340d9d32ed948bbb0054aced7dc53cd736",
        "modality": "transcript",
        "batch_key": "batch",
        "graph_batch_key": "batch",
        "count_layer": "counts",
        "nicheenergy_distribution": "zinb",
        "nicheenergy_neighbors": 40,
        "nicheenergy_batch_size": 500,
        "nicheenergy_adv_weight": 10.0,
        "scvi_n_layers": 2,
        "scvi_batch_size": 500,
        "scvi_train_size": None,
        "harmony_normalize": True,
        "harmony_target_sum": None,
        "harmony_scale_max": None,
        "harmony_n_pcs": 50,
        "cellcharter_definition": "proper_one_hop_mean",
        "cellcharter_layers": 1,
    },
}


METHODS_BY_DATASET = {
    "MTG": ("Harmony", "scVI", "NSF", "GraphST", "STAGATE", "STAGATE+Harmony", "CellCharter", "SpiceMix", "DECIPHER", "SIMVI", "NicheEnergy"),
    "STG": ("Harmony", "scVI", "GraphST", "STAGATE", "STAGATE+Harmony", "CellCharter", "SpiceMix", "DECIPHER", "SIMVI", "NicheEnergy"),
    "CosMx": ("Harmony", "scVI", "GraphST", "STAGATE", "STAGATE+Harmony", "CellCharter", "DECIPHER", "SIMVI", "NicheEnergy"),
    "CRC": ("Harmony", "scVI", "GraphST", "STAGATE", "STAGATE+Harmony", "CellCharter", "SpiceMix", "STARLING", "DECIPHER", "SIMVI", "NicheEnergy"),
    "WB": ("Harmony", "scVI", "STAGATE", "STAGATE+Harmony", "CellCharter", "SpiceMix", "DECIPHER", "SIMVI", "NicheEnergy"),
}

IMPLEMENTED_METHODS = (
    "NicheEnergy", "SIMVI", "scVI", "Harmony", "CellCharter", "GraphST",
    "STAGATE", "STAGATE+Harmony", "SpiceMix", "STARLING", "DECIPHER", "NSF",
)
GPU_METHODS = (
    "NicheEnergy", "SIMVI", "scVI", "Harmony", "GraphST", "STAGATE",
    "STAGATE+Harmony", "SpiceMix", "STARLING", "DECIPHER",
)
CPU_METHODS = ("NSF", "CellCharter")


def runtime_device_class(dataset: str, method: str) -> str:
    """Return the dataset-specific device contract used by the final baseline."""
    if method == "Harmony":
        return "cpu" if dataset == "CosMx" else "gpu_with_cpu_preprocessing"
    if method == "NSF":
        return "cpu"
    if method == "CellCharter":
        return "hybrid_gpu_scvi_parent_cpu_aggregation"
    if method == "STAGATE+Harmony":
        return "gpu_end_to_end"
    return "gpu"


def runtime_requires_gpu(dataset: str, method: str) -> bool:
    # This describes the fresh child process, not the end-to-end label. The
    # staged CellCharter child's scVI parent is already independently validated
    # and the incremental KNN/aggregation stage is CPU-only.
    if method == "CellCharter":
        return False
    return runtime_device_class(dataset, method) != "cpu"

_NICHEENERGY_SHARED = {
    "permutation_rate": 0.0,
    "n_spatial": 20,
    "n_intrinsic": 20,
    "attention_heads": 1,
    "spatial_encoder_type": "xattn",
    "distance_aware": True,
    "distance_emb_dim": 16,
    "var_mode": "mlp",
    "reg_to_use": "mmd",
    "smoothness_on": "mean",
    "smoothness_mode": "intrinsic_aware",
    "smoothness_dist_alpha": 1.0,
    "smoothness_dist_beta": 0.3,
    "use_z_adversarial": True,
    "dropout_rate": 0.0,
}


def dataset_spec(dataset: str) -> dict[str, Any]:
    if dataset not in DATASETS:
        raise KeyError(f"unknown dataset {dataset!r}; choose from {tuple(DATASETS)}")
    return deepcopy(DATASETS[dataset])


def nicheenergy_model_config(dataset: str) -> dict[str, Any]:
    """Return the frozen final benchmark arm, including production detach."""
    config = deepcopy(_NICHEENERGY_SHARED)
    if dataset in {"MTG", "STG"}:
        config.update(
            kl_weight=0.5,
            kl_s_weight=0.01,
            lam_mi=3000,
            n_layers=1,
            smoothness_weight=3.0,
        )
        arm = "perds_B_kl05_detach"
    else:
        config.update(
            kl_weight=0.5,
            kl_s_weight=0.1,
            lam_mi=3000,
            n_layers=1,
            smoothness_weight=2.0,
        )
        arm = "kw0p5_ks0p1_lam3000_nl1_sm2p0_detach"
    # The model accepts the legacy name but the receipt states both semantics.
    config["smoothness_detach_z"] = True
    return {"arm": arm, "model": config}


def frozen_parameters(dataset: str, method: str, seed: int) -> dict[str, Any]:
    if seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}")
    ds = dataset_spec(dataset)
    common = {"dataset": dataset, "seed": seed}
    if method == "NicheEnergy":
        frozen = nicheenergy_model_config(dataset)
        train = {
            "max_epochs": 100,
            "batch_size": ds["nicheenergy_batch_size"],
            "mae_epochs": 0,
            "adv_weight": ds["nicheenergy_adv_weight"],
        }
        if "nicheenergy_validation_size" in ds:
            train["validation_size"] = ds["nicheenergy_validation_size"]
        return {
            **common,
            "distribution": ds["nicheenergy_distribution"],
            "count_layer": ds["count_layer"],
            "batch_key": ds["batch_key"],
            "graph_batch_key": ds["graph_batch_key"],
            "n_neighbors": ds["nicheenergy_neighbors"],
            "graph_method": "knn",
            "knn_edge_orientation": "legacy_focal_to_neighbor",
            "arm": frozen["arm"],
            "model": frozen["model"],
            "train": train,
            "production_detach": {
                "dirichlet_detach_z": True,
                "dirichlet_encoder_detach": False,
                "dirichlet_energy_recompute": False,
            },
        }
    if method == "SIMVI":
        return {
            **common,
            "variant": "official_SIMVI",
            "implementation_root": str(PROJECT / "SIMVI"),
            "distribution": "zinb",
            "protein_nonnegative_shift": dataset == "CRC",
            "count_layer": ds["count_layer"],
            "batch_key": ds["batch_key"],
            "graph_batch_key": ds["graph_batch_key"],
            "n_neighbors": 10,
            "graph_method": "knn",
            "model": {
                "kl_weight": 1.0,
                "kl_gatweight": 0.01,
                "lam_mi": 1000,
                "permutation_rate": 0.5,
                "n_spatial": 20,
                "n_intrinsic": 20,
            },
            "train": {"max_epochs": 100, "batch_size": 500, "mae_epochs": 25},
        }
    if method == "scVI":
        return {
            **common,
            "batch_key": ds["batch_key"],
            "count_layer": ds["count_layer"],
            "n_layers": ds["scvi_n_layers"],
            "n_latent": 20,
            "gene_likelihood": "zinb",
            "protein_nonnegative_shift": dataset == "CRC",
            "max_epochs": 100,
            "batch_size": ds["scvi_batch_size"],
            "train_size": ds["scvi_train_size"],
        }
    if method == "Harmony":
        harmony_random_state = 0 if dataset == "STG" else seed
        return {
            **common,
            "batch_key": ds["batch_key"],
            "source": "counts" if ds["modality"] == "transcript" else "X_continuous",
            "normalize_total": ds["harmony_normalize"],
            "normalize_total_target_sum": ds["harmony_target_sum"],
            "log1p": ds["harmony_normalize"],
            "scale_max_value": ds["harmony_scale_max"],
            "pca_n_components": ds["harmony_n_pcs"],
            "pca_random_state": 0,
            "harmony_random_state": harmony_random_state,
            "harmony_seed_semantics": (
                "historical_default_zero_for_every_runtime_repeat"
                if dataset == "STG" else "matching_benchmark_seed"
            ),
            "harmony_device": "cpu" if dataset == "CosMx" else "cuda",
            "device_class": runtime_device_class(dataset, method),
        }
    if method == "CellCharter":
        layers = ds["cellcharter_layers"]
        return {
            **common,
            "source_method": "scVI",
            "source_seed": seed,
            "graph_batch_key": ds["graph_batch_key"],
            "n_neighbors": 10,
            "definition": ds["cellcharter_definition"],
            "n_layers": layers,
            "adjacency_symmetrize": bool(ds.get("cellcharter_adjacency_symmetrize", False)),
            "adjacency_semantics": (
                "within_graph_batch_knn10_then_maximum_with_transpose"
                if ds.get("cellcharter_adjacency_symmetrize", False)
                else "within_graph_batch_directed_knn10"
            ),
            "runtime_semantics": "end_to_end_scVI_plus_CellCharter_aggregation",
            "official_reference": {
                "version": "0.3.5",
                "wheel": str(CELLCHARTER_WHEEL),
                "wheel_sha256": CELLCHARTER_WHEEL_SHA256,
                "ring_semantics": "boolean_reachability_without_path_count_weighting",
            },
        }
    if method == "GraphST":
        hvg = 1_000 if dataset in {"MTG", "CosMx"} else None
        normalize, target_sum = {
            "MTG": (True, None),
            "STG": (False, None),
            "CosMx": (True, None),
            "CRC": (False, None),
        }[dataset]
        coordinate_transform = {
            "MTG": "batch_unique_0_minus_5000_and_unique_2_plus_5000_all_axes",
            "STG": "none_per_graph_batch_fit",
            "CosMx": "none_historical_global_fit",
            "CRC": "none_per_graph_batch_fit",
        }[dataset]
        fit_scope = (
            "one_independent_model_per_graph_batch_and_scatter"
            if dataset in {"STG", "CRC"}
            else "one_historical_global_model"
        )
        return {
            **common,
            "batch_key": ds["batch_key"],
            "graph_batch_key": ds["graph_batch_key"],
            "input_layer": ds["count_layer"],
            "normalize_total": normalize,
            "normalize_total_target_sum": target_sum,
            "log1p": normalize,
            "highly_variable_n_top": hvg,
            # The retained MTG notebook marks 1,000 HVGs and lets GraphST's
            # own feature extractor subset them.  CosMx materializes the
            # AnnData subset before model construction.
            "hvg_subset_before_model": dataset == "CosMx",
            "datatype": "Slide",
            "epochs": 600,
            "upstream_knn": 3,
            "coordinate_transform": coordinate_transform,
            "fit_scope": fit_scope,
            "provenance": (
                "benchmarking/GraphST.ipynb" if dataset == "MTG" else
                "benchmarking/protein_bench/run_graphst.py" if dataset == "STG" else
                "benchmarking/cosmx_lymph/graphst.py" if dataset == "CosMx" else
                "benchmarking/crc_codex_all_cores_20260914/selected3_corrected_current/run_graphst.py"
            ),
            "random_seed": seed,
        }
    if method == "STAGATE":
        normalize, target_sum = {
            "MTG": (True, None),
            "STG": (True, 10_000),
            "CosMx": (True, None),
            "CRC": (False, None),
            "WB": (True, None),
        }[dataset]
        coordinate_transform = {
            "MTG": "batch_unique_0_minus_5000_and_unique_2_plus_5000_all_axes",
            "STG": "deterministic_dynamic_x_tiling",
            "CosMx": "none_historical_global_fit",
            "CRC": "deterministic_dynamic_x_tiling",
            "WB": "none_historical_global_fit",
        }[dataset]
        return {
            **common,
            "batch_key": ds["batch_key"],
            "graph_batch_key": ds["graph_batch_key"],
            "input_layer": ds["count_layer"],
            "normalize_total": normalize,
            "normalize_total_target_sum": target_sum,
            "log1p": normalize,
            "hidden_dims": [512, 30],
            "n_epochs": 1_000,
            "k_cutoff": 10,
            "graph_model": "KNN",
            "coordinate_transform": coordinate_transform,
            "fit_scope": "one_global_model",
            "random_seed": seed,
        }
    if method == "STAGATE+Harmony":
        harmony_random_state = 0 if dataset == "MTG" else seed
        return {
            **common,
            "source_method": "STAGATE",
            "source_seed": seed,
            "batch_key": ds["batch_key"],
            "harmony_random_state": harmony_random_state,
            "harmony_seed_semantics": (
                "historical_harmonypy_default_zero_for_every_STAGATE_seed"
                if dataset == "MTG" else "matching_benchmark_seed"
            ),
            "runtime_semantics": "end_to_end_STAGATE_plus_Harmony",
            "harmony_device": "cuda",
        }
    if method == "SpiceMix":
        normalize, target_sum = {
            "MTG": (True, None),
            "STG": (False, None),
            "CRC": (False, None),
            "WB": (True, 10_000),
        }[dataset]
        return {
            **common,
            "graph_batch_key": ds["graph_batch_key"],
            "input_layer": ds["count_layer"],
            "normalize_total": normalize,
            "normalize_total_target_sum": target_sum,
            "log1p": normalize,
            "coordinate_transform": (
                "batch_unique_0_minus_5000_and_unique_2_plus_5000_all_axes"
                if dataset == "MTG" else "none_within_graph_batch_graphs"
            ),
            "K": 20,
            "n_neighbors": 10,
            "lambda_Sigma_x_inv": 1e-6,
            "power_Sigma_x_inv": 2,
            "nonspatial_iterations": 10,
            "spatial_iterations": 100,
            "initialization": "kmeans",
            "output_row_semantics": (
                "scatter_grouped_output_to_frozen_rows"
            ),
            "Es_isempty_rule": "derive_from_actual_edge_lists",
            "historical_limitation": (
                "The displayed historical benchmark set Es_isempty=True despite populated "
                "edge lists. This corrected-current primary derives emptiness from the actual "
                "graphs, activates the spatial term, and scatters every replicate back to the "
                "frozen input row order."
            ),
            "random_seed": seed,
        }
    if method == "STARLING":
        if dataset != "CRC":
            raise KeyError("STARLING is present only in the CRC final roster")
        return {
            **common,
            "K": 20,
            "initial_clustering": "KM",
            "dist_option": "T",
            "singlet_prop": 0.6,
            "model_cell_size": False,
            "model_zplane_overlap": False,
            "model_regularizer": 1.0,
            "max_epochs": 100,
            "random_seed": seed,
        }
    if method == "DECIPHER":
        cell_type_key = "cluster_L1" if dataset in {"MTG", "STG"} else "cell_type"
        split_by = None if dataset == "CosMx" else ds["batch_key"]
        return {
            **common,
            "input_layer": ds["count_layer"],
            "split_by": split_by,
            "cell_type_key": cell_type_key,
            "spatial_graph_batch": split_by,
            "spatial_graph_scope": "global" if split_by is None else "within_DECIPHER_split_by_batch",
            "spatial_graph_mode": "knn",
            "spatial_graph_k": 20,
            # DECIPHER's spatial NeighborLoader can place a roughly 43 MiB
            # feature batch in flight before PyG bookkeeping.  The container's
            # 64 MiB /dev/shm cannot safely support multiprocessing prefetch,
            # so loading stays in the pinned main process.  This is execution
            # scheduling only; model, batches, steps and losses are unchanged.
            "loader_num_workers": 0,
            "center_embedding_width": 128,
            "neighbour_embedding_width": 32,
            "output_row_semantics": "scatter_registered_processed_rows_to_frozen_input_order",
            "random_seed": seed,
        }
    if method == "NSF":
        if dataset != "MTG":
            raise KeyError("NSF is present only in the MTG final roster")
        return {
            **common,
            "likelihood": "gau",
            "num_epochs": 1_000,
            "inducing_points": 500,
            "n_factors": 16,
            "spatial_factors": 8,
            "nonspatial_factors": 8,
            "batch_size": 512,
            "tensorflow_intra_op_threads": THREADS,
            "tensorflow_inter_op_threads": 1,
            "preprocessing": "pearson_residual_HVG_rank_then_default_median_normalize_total_log1p",
            "normalize_total_target_sum": None,
            "coordinate_tiling": "historical_rep1_minus5000_rep3_plus5000_all_axes",
            "random_seed": seed,
        }
    raise KeyError(f"no frozen contract for {dataset}/{method}")


def output_widths(dataset: str, method: str) -> tuple[int, ...]:
    if method in {"NicheEnergy", "SIMVI"}:
        return (20, 20)
    if method == "scVI":
        return (20,)
    if method == "Harmony":
        return (int(DATASETS[dataset]["harmony_n_pcs"]),)
    if method == "CellCharter":
        return (20 * (int(DATASETS[dataset]["cellcharter_layers"]) + 1),)
    if method == "GraphST":
        return (1_000 if dataset in {"MTG", "CosMx"} else int(DATASETS[dataset]["expected_shape"][1]),)
    if method in {"STAGATE", "STAGATE+Harmony"}:
        return (30,)
    if method in {"SpiceMix", "STARLING"}:
        return (20,)
    if method == "DECIPHER":
        return (128, 32)
    if method == "NSF":
        return (8, 8)
    raise KeyError(method)


def runner_for(method: str) -> tuple[Path, Path, str]:
    if method == "NicheEnergy":
        return PYTHONS["core"], SCRIPT_ROOT / "run_nicheenergy.py", "nicheenergy"
    if method == "SIMVI":
        return PYTHONS["core"], SCRIPT_ROOT / "run_simvi.py", "simvi"
    if method in {"scVI", "Harmony", "CellCharter"}:
        return PYTHONS["core"], SCRIPT_ROOT / "run_scvi_harmony_cellcharter.py", method.lower()
    if method == "GraphST":
        return PYTHONS["graphst"], SCRIPT_ROOT / "run_graphst.py", "graphst"
    if method in {"STAGATE", "STAGATE+Harmony"}:
        return PYTHONS["graphst"], SCRIPT_ROOT / "run_stagate_harmony.py", method.lower()
    if method == "SpiceMix":
        return PYTHONS["spicemix"], SCRIPT_ROOT / "run_spicemix.py", "spicemix"
    if method == "STARLING":
        return PYTHONS["starling"], SCRIPT_ROOT / "run_starling.py", "starling"
    if method == "DECIPHER":
        return PYTHONS["decipher"], SCRIPT_ROOT / "run_decipher.py", "decipher"
    if method == "NSF":
        return PYTHONS["nsf"], SCRIPT_ROOT / "run_nsf.py", "nsf"
    raise KeyError(f"runner not implemented for {method}")
