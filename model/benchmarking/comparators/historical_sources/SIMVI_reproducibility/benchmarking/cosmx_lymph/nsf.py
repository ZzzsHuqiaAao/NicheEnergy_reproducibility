"""NSF for CosMx lymph node.
Run with: conda activate nsf  (CPU-based, CUDA disabled)
"""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import sys, gc
sys.path.insert(0, "@WORKSPACE@/nsf-paper")
sys.path.insert(0, "@WORKSPACE@/SIMVI_reproducibility/benchmarking")
sys.path.insert(0, "@WORKSPACE@/SIMVI_reproducibility/benchmarking/cosmx_lymph")
from _load_cosmx import load_cosmx_for_nsf as load_cosmx_counts
from nsf_run import nsf_getfactors
from pathlib import Path
import numpy as np, scanpy as sc
import tensorflow as tf

EMB_DIR = Path("@WORKSPACE@/SIMVI_reproducibility/Benchmarking_results/CosMx_lymph/embeddings")
EMB_DIR.mkdir(parents=True, exist_ok=True)
N_SEEDS = 10

def main():
    adata = load_cosmx_counts()
    # Match MTG reference (nsf.ipynb): recipe_pearson_residuals for HVG selection,
    # then sort by rank, then normalize_total + log1p as the actual NSF input
    sc.experimental.pp.recipe_pearson_residuals(adata, inplace=True, batch_key='batch')
    adata = adata[:, adata.var['highly_variable']].copy()
    adata = adata[:, np.argsort(adata.var['highly_variable_rank'])].copy()
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    print(f"adata for NSF: {adata.shape}")

    for i in range(N_SEEDS):
        print(f"\n===== Seed {i} =====")
        tf.random.set_seed(i)
        try:
            nsf_z, nsf_s = nsf_getfactors(adata, num_epochs=1000, lik='gau', inducing_pts=500)
            np.save(EMB_DIR / f"nsf_z{i}.npy", nsf_z)
            np.save(EMB_DIR / f"nsf_s{i}.npy", nsf_s)
            print(f"Saved nsf_z{i} {nsf_z.shape}, nsf_s{i} {nsf_s.shape}")
        except Exception as e:
            import traceback; traceback.print_exc()
        gc.collect()
        tf.keras.backend.clear_session()

    print("Done.")

if __name__ == "__main__": main()
