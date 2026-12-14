"""STAGATE + STAGATE+Harmony for CosMx lymph node.
Run with: conda activate graphst
"""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import sys, gc
sys.path.insert(0, "@WORKSPACE@/SIMVI_reproducibility/benchmarking/cosmx_lymph")
from _load_cosmx import load_cosmx_counts
from pathlib import Path
import numpy as np, scanpy as sc, torch
import numpy as _np; import torch as _torch; import random as _random
def seed_everything(s): _np.random.seed(s); _torch.manual_seed(s); _random.seed(s)

EMB_DIR = Path("@WORKSPACE@/SIMVI_reproducibility/Benchmarking_results/CosMx_lymph/embeddings")
EMB_DIR.mkdir(parents=True, exist_ok=True)
N_SEEDS = 10

def main():
    import STAGATE_pyG
    adata = load_cosmx_counts()
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)

    # Build spatial network using KNN (k=10, consistent with NicheEnergy graph)
    STAGATE_pyG.Cal_Spatial_Net(adata, k_cutoff=10, model='KNN')
    STAGATE_pyG.Stats_Spatial_Net(adata)
    print("Spatial net built.")

    for i in range(N_SEEDS):
        print(f"\n===== Seed {i} =====")
        seed_everything(i)
        try:
            adata = STAGATE_pyG.train_STAGATE(adata, key_added=f'STAGATE_{i}', random_seed=i)
            emb = adata.obsm[f'STAGATE_{i}']
            np.save(EMB_DIR / f"STAGATE{i}.npy", emb)
            print(f"Saved STAGATE{i}  shape: {emb.shape}")
        except Exception as e:
            import traceback; traceback.print_exc()
        torch.cuda.empty_cache()

    # STAGATE + Harmony
    print("\nRunning STAGATE + Harmony ...")
    import harmonypy as hm
    n_cells = adata.n_obs
    for i in range(N_SEEDS):
        fp = EMB_DIR / f"STAGATE{i}.npy"
        if not fp.exists():
            print(f"  STAGATE{i} missing, skip harmony")
            continue
        emb = np.load(fp)
        ho = hm.run_harmony(emb, adata.obs, ["batch"], random_state=i)
        arr = ho.Z_corr
        if arr.shape[0] != n_cells:
            arr = arr.T  # older harmonypy: Z_corr is (n_pcs, n_cells)
        np.save(EMB_DIR / f"STAGATE_harmony{i}.npy", arr)
        print(f"  Saved STAGATE_harmony{i}  shape: {arr.shape}")

    print("Done.")

if __name__ == "__main__": main()
