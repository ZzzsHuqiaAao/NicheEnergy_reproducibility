from __future__ import annotations

import re


# Frozen 11-method CRC CODEX roster. Values are (cell-type/batch prefix, niche prefix).
METHODS = {
    "Harmony": ("harmony", "harmony"),
    "scVI": ("scvi", "scvi"),
    "GraphST": ("GraphST", "GraphST"),
    "STAGATE": ("STAGATE", "STAGATE"),
    "STAGATE+Harmony": ("STAGATE_harmony", "STAGATE_harmony"),
    "CellCharter": ("cellcharter", "cellcharter"),
    "SpiceMix": ("spicemix", "spicemix"),
    "STARLING": ("starling", "starling"),
    "DECIPHER": ("decipher_center", "decipher_nbr"),
    "SIMVI": ("simvi_z", "simvi_s"),
    "NicheEnergy": ("nicheenergy_z", "nicheenergy_s"),
}
BIO_ROWS = [
    "nmi_ari_cluster_labels_kmeans_nmi",
    "nmi_ari_cluster_labels_kmeans_ari",
    "silhouette_label",
]
BATCH_ROWS = ["bras", "kbet_per_label", "graph_connectivity"]
SCORER_PROTOCOL_VERSION = 4
RUNNER_PROTOCOL_VERSION = "crc_codex_all_140_cores_v1"


def frozen_parameters(method: str, seed: int, *, stagate_hidden: int = 512) -> dict:
    """Return the complete explicit scientific contract for one fitted output.

    Keeping this in one dependency-free module lets every runner, the dynamic
    scheduler, QA, and the scorer reject stale caches by the same definition.
    Package versions and source paths remain recorded separately in receipts.
    """
    contracts = {
        "Harmony": {
            "input_scale_max_value": 10,
            "pca_n_components": 20,
            "pca_random_state": 0,
            "harmony_batch_key": "batch",
            "harmony_random_state": seed,
        },
        "scVI": {
            "n_layers": 2,
            "n_latent": 20,
            "gene_likelihood": "zinb",
            "batch_key": "batch",
            "max_epochs": 100,
            "batch_size": 500,
            "enable_progress_bar": False,
            "simple_progress_bar": False,
            "random_seed": seed,
        },
        "CellCharter": {
            "definition": "historical_one_hop_proxy",
            "n_neighbors": 10,
            "neighbor_multiplier": 0.1,
            "source_method": "scVI",
            "source_seed": seed,
        },
        "GraphST": {
            "epochs": 600,
            "datatype": "Slide",
            "upstream_knn": 3,
            "random_seed": seed,
            "fit_scope": "one independent model per graph_batch core",
            "scatter_to_frozen_row_order": True,
            "preprocessing": "none; all 56 input protein markers retained",
        },
        "STAGATE": {
            "hidden_dims": [stagate_hidden, 30],
            "n_epochs": 1000,
            "k_cutoff": 10,
            "graph_model": "KNN",
            "random_seed": seed,
            "device": "cuda:0",
        },
        "STAGATE+Harmony": {
            "hidden_dims": [stagate_hidden, 30],
            "harmony_batch_key": "batch",
            "harmony_random_state": seed,
        },
        "SpiceMix": {
            "K": 20,
            "n_neighbors": 10,
            "lambda_Sigma_x_inv": 1e-6,
            "power_Sigma_x_inv": 2,
            "nonspatial_iterations": 10,
            "spatial_iterations": 100,
            "initialization": "kmeans",
            "random_seed": seed,
            "Es_isempty_rule": "derived_from_actual_edge_lists",
        },
        "STARLING": {
            "K": 20,
            "initial_clustering": "KM",
            "dist_option": "T",
            "singlet_prop": 0.6,
            "model_cell_size": False,
            "model_zplane_overlap": False,
            "model_regularizer": 1.0,
            "max_epochs": 100,
            "random_seed": seed,
        },
        "DECIPHER": {
            "patient_split_key": "batch",
            "spatial_graph_key": "graph_batch",
            "spatial_graph_mode": "knn",
            "spatial_graph_k": 20,
            "center_embedding_width": 128,
            "neighbour_embedding_width": 32,
            "random_seed": seed,
        },
        "SIMVI": {
            "distribution": "zinb_on_per_marker_nonnegative_shift",
            "n_neighbors": 10,
            "graph_batch_key": "graph_batch",
            "graph_method": "knn",
            "max_epochs": 100,
            "batch_size": 500,
            "mae_epochs": 25,
            "kl_weight": 1.0,
            "kl_gatweight": 0.01,
            "lam_mi": 1000,
            "permutation_rate": 0.5,
            "n_spatial": 20,
            "n_intrinsic": 20,
            "n_layers": 1,
            "dropout_rate": 0.0,
            "use_observed_lib_size": True,
            "reg_to_use": "mmd",
            "var_eps": 0.0001,
            "attention_heads": 1,
            "random_seed": seed,
        },
        "NicheEnergy": {
            "distribution": "normal",
            "n_neighbors": 10,
            "graph_batch_key": "graph_batch",
            "graph_method": "knn",
            "knn_edge_orientation": "legacy_focal_to_neighbor",
            "max_epochs": 100,
            "batch_size": 500,
            "mae_epochs": 0,
            "adv_weight": 1.0,
            "validation_size": 0.005,
            "kl_weight": 0.5,
            "kl_s_weight": 0.1,
            "lam_mi": 3000,
            "n_layers": 1,
            "smoothness_weight": 2.0,
            "smoothness_detach_z": True,
            "dirichlet_encoder_detach": False,
            "dirichlet_energy_recompute": False,
            "n_spatial": 20,
            "n_intrinsic": 20,
            "permutation_rate": 0.0,
            "attention_heads": 1,
            "distance_aware": True,
            "distance_emb_dim": 16,
            "reg_to_use": "mmd",
            "smoothness_dist_alpha": 1.0,
            "smoothness_dist_beta": 0.3,
            "smoothness_mode": "intrinsic_aware",
            "smoothness_on": "mean",
            "spatial_encoder_type": "xattn",
            "use_z_adversarial": True,
            "var_mode": "mlp",
            "random_seed": seed,
        },
    }
    try:
        return contracts[method]
    except KeyError as error:
        raise KeyError(f"no frozen runner contract for {method!r}") from error


def slug(method: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", method.lower()).strip("_")
