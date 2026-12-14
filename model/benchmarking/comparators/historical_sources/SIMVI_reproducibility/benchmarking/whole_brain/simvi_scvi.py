import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import sys
sys.path.insert(0, "@WORKSPACE@/SIMVI")

import gc
from pathlib import Path

import simvi
print("simvi path:", simvi.__file__, flush=True)

import scanpy as sc
import torch
import scvi

from pytorch_lightning.utilities.seed import seed_everything


def main():
    # ----------------------------------
    # 1. Read whole-brain MERFISH subset
    # ----------------------------------
    adata = sc.read_h5ad(
        "@WORKSPACE@/SIMVI_reproducibility/datasets/whole_brain_merfish/MERFISH_animal2_subset_fig25_35_37.h5ad"
    )

    print(adata, flush=True)
    print("obs columns:", list(adata.obs.columns), flush=True)
    print("obsm keys:", list(adata.obsm.keys()), flush=True)
    print("layers keys:", list(adata.layers.keys()), flush=True)

    assert "spatial" in adata.obsm, "Missing adata.obsm['spatial']"
    assert adata.obsm["spatial"].shape[1] >= 2, "adata.obsm['spatial'] must have at least 2 columns"
    assert "batch" in adata.obs.columns, "Missing adata.obs['batch']"
    assert "cell_type" in adata.obs.columns, "Missing adata.obs['cell_type']"
    assert "niche" in adata.obs.columns, "Missing adata.obs['niche']"
    assert "counts" in adata.layers, "Missing adata.layers['counts']"

    print("X type:", type(adata.X), flush=True)
    if hasattr(adata.X, "toarray"):
        print("X sample:\n", adata.X[:5, :5].toarray(), flush=True)
    else:
        print("X sample:\n", adata.X[:5, :5], flush=True)

    print("counts layer type:", type(adata.layers["counts"]), flush=True)
    if hasattr(adata.layers["counts"], "shape"):
        print("counts layer shape:", adata.layers["counts"].shape, flush=True)

    # ----------------------------------
    # 2. Standardize column types
    # ----------------------------------
    adata.obs["cell_type"] = adata.obs["cell_type"].astype("category")
    adata.obs["niche"] = adata.obs["niche"].astype("category")
    adata.obs["batch"] = adata.obs["batch"].astype("category")

    print("cell_type categories:", len(adata.obs["cell_type"].cat.categories), flush=True)
    print(adata.obs["cell_type"].cat.categories.tolist()[:30], flush=True)

    print("niche categories:", len(adata.obs["niche"].cat.categories), flush=True)
    print(adata.obs["niche"].cat.categories.tolist(), flush=True)

    print("batch categories:", adata.obs["batch"].cat.categories.tolist(), flush=True)
    print("batch counts:", flush=True)
    print(adata.obs["batch"].value_counts(), flush=True)

    # ----------------------------------
    # 3. Output directory / file
    # ----------------------------------
    out_dir = Path(
        "@WORKSPACE@/SIMVI_reproducibility/Benchmarking_results/whole_brain/fig25_35_37"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    out_fp = out_dir / "whole_brain_baselines.h5ad"

    # ----------------------------------
    # 4. scVI baseline
    # ----------------------------------
    scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key="batch")

    for i in range(5):
        if f"scvi_{i}" in adata.obsm:
            print(f"\n===== scVI seed {i} already exists, skip =====", flush=True)
            continue

        print(f"\n===== scVI seed {i} =====", flush=True)
        seed_everything(i)

        try:
            vae = scvi.model.SCVI(
                adata,
                n_layers=2,
                n_latent=20,
            )
            vae.train(
                max_epochs=100,
                use_gpu=True,
                batch_size=500,
            )
            adata.obsm[f"scvi_{i}"] = vae.get_latent_representation(adata)
            print(f"Saved scvi_{i} to adata.obsm", flush=True)

            # incremental save after each successful scVI seed
            adata.write(out_fp)
            print(f"Intermediate save after scVI seed {i} to: {out_fp}", flush=True)

            del vae

        except Exception as e:
            print(f"[scVI seed {i}] failed with error: {e}", flush=True)

        gc.collect()
        torch.cuda.empty_cache()

    # ----------------------------------
    # 5. SIMVI baseline
    # ----------------------------------
    from simvi.model import SimVI

    SimVI.setup_anndata(adata, layer="counts", batch_key="batch")
    edge_index_simvi = SimVI.extract_edge_index(
        adata,
        n_neighbors=10,
        batch_key="batch",
        spatial_key="spatial",
        method="knn",
    )

    print("edge_index_simvi shape:", edge_index_simvi.shape, flush=True)

    for i in range(5):
        if (
            f"simvikl_z{i}" in adata.obsm
            and f"simvikl_lz{i}" in adata.obsm
            and f"simvikl_s{i}" in adata.obsm
        ):
            print(f"\n===== SIMVI seed {i} already exists, skip =====", flush=True)
            continue

        print(f"\n===== SIMVI seed {i} =====", flush=True)
        seed_everything(i)

        try:
            model = SimVI(
                adata,
                kl_weight=1,
                kl_gatweight=0.01,
                lam_mi=1000,
                permutation_rate=0.5,
                n_spatial=20,
                n_intrinsic=20,
            )

            train_loss, val_loss = model.train(
                edge_index_simvi,
                max_epochs=100,
                batch_size=500,
                use_gpu=True,
                mae_epochs=25,
            )

            adata.obsm[f"simvikl_z{i}"] = model.get_latent_representation(
                edge_index_simvi,
                representation_kind="intrinsic",
                give_mean=True,
            )
            adata.obsm[f"simvikl_lz{i}"] = model.get_latent_representation(
                edge_index_simvi,
                representation_kind="output",
                give_mean=True,
            )
            adata.obsm[f"simvikl_s{i}"] = model.get_latent_representation(
                edge_index_simvi,
                representation_kind="interaction",
                give_mean=True,
            )

            print(f"Saved simvikl_z{i}, simvikl_lz{i}, simvikl_s{i} to adata.obsm", flush=True)

            # incremental save after each successful SIMVI seed
            adata.write(out_fp)
            print(f"Intermediate save after SIMVI seed {i} to: {out_fp}", flush=True)

            del model, train_loss, val_loss

        except Exception as e:
            print(f"[SIMVI seed {i}] failed with error: {e}", flush=True)

        gc.collect()
        torch.cuda.empty_cache()

    # ----------------------------------
    # 6. Final save whole-brain baselines
    # ----------------------------------
    print(adata, flush=True)
    print("obsm keys sample:", list(adata.obsm.keys())[:50], flush=True)
    print("has scvi_0:", "scvi_0" in adata.obsm, flush=True)
    print("has simvikl_z0:", "simvikl_z0" in adata.obsm, flush=True)
    print("has simvikl_lz0:", "simvikl_lz0" in adata.obsm, flush=True)
    print("has simvikl_s0:", "simvikl_s0" in adata.obsm, flush=True)

    adata.write(out_fp)
    print(f"Saved baseline file to: {out_fp}", flush=True)


if __name__ == "__main__":
    main()