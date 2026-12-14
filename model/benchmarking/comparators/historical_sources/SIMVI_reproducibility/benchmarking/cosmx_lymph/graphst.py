"""GraphST for CosMx lymph node.
Run with: conda activate graphst
"""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "1"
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
    from GraphST.GraphST import GraphST
    adata = load_cosmx_counts()
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=1000, subset=True)

    for i in range(N_SEEDS):
        print(f"\n===== Seed {i} =====")
        seed_everything(i)
        try:
            adata_tmp = adata.copy()
            model = GraphST(adata_tmp, device=torch.device("cuda"), random_seed=i, datatype='Slide')
            adata_out = model.train()
            emb = adata_out.obsm.get('emb', adata_out.obsm.get('GraphST', None))
            if emb is not None:
                np.save(EMB_DIR / f"GraphST{i}.npy", emb)
                print(f"Saved GraphST{i}  shape: {emb.shape}")
            del adata_tmp, model, adata_out
        except Exception as e:
            import traceback; traceback.print_exc()
        gc.collect(); torch.cuda.empty_cache()

    print("Done.")

if __name__ == "__main__": main()
