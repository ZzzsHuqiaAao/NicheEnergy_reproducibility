"""Harmony baseline for CosMx lymph node.
MTG pattern: raw counts → normalize_total → log1p → pca → harmony (no scale).
Run with: conda activate simvi
"""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only
import sys
sys.path.insert(0, "@WORKSPACE@/SIMVI_reproducibility/benchmarking/cosmx_lymph")
from _load_cosmx import load_cosmx_counts
from pathlib import Path
import numpy as np, scanpy as sc
import harmonypy as hm
from pytorch_lightning.utilities.seed import seed_everything

EMB_DIR = Path("@WORKSPACE@/SIMVI_reproducibility/Benchmarking_results/CosMx_lymph/embeddings")
EMB_DIR.mkdir(parents=True, exist_ok=True)

def main():
    adata = load_cosmx_counts()
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.pca(adata)  # default n_comps=50, consistent with MTG
    print(f"PCA shape: {adata.obsm['X_pca'].shape}")

    n_cells = adata.n_obs
    for i in range(10):
        seed_everything(i)
        ho = hm.run_harmony(adata.obsm["X_pca"], adata.obs, ["batch"], random_state=i)
        emb = ho.Z_corr
        if emb.shape[0] != n_cells:
            emb = emb.T  # older harmonypy: Z_corr is (n_pcs, n_cells)
        np.save(EMB_DIR / f"harmony{i}.npy", emb)
        print(f"Saved harmony{i}  shape: {emb.shape}")

    print("Done.")

if __name__ == "__main__":
    main()
