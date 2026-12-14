"""SpiceMix for CosMx lymph node.
Run with: conda activate spicemix
"""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import sys, gc
sys.path.insert(0, "@WORKSPACE@/SIMVI_reproducibility/benchmarking/spicemix")
sys.path.insert(0, "@WORKSPACE@/SIMVI_reproducibility/benchmarking/cosmx_lymph")
from _load_cosmx import load_cosmx_normalized
from pathlib import Path
import numpy as np, scanpy as sc, torch
from sklearn.neighbors import kneighbors_graph
from pytorch_lightning.utilities.seed import seed_everything

EMB_DIR = Path("@WORKSPACE@/SIMVI_reproducibility/Benchmarking_results/CosMx_lymph/embeddings")
EMB_DIR.mkdir(parents=True, exist_ok=True)
N_SEEDS = 10

def main():
    from model import SpiceMix
    adata = load_cosmx_normalized()

    K, num_pcs, n_neighbors = 20, 20, 10
    context = dict(device='cuda', dtype=torch.float32)
    repli_list = ['lymph_node']

    # Build adjacency
    A = kneighbors_graph(adata.obsm["spatial"], n_neighbors=n_neighbors, mode='connectivity',
                          include_self=False, metric='euclidean')
    adjacency_list = [A]

    # PCA features
    sc.pp.pca(adata, n_comps=num_pcs)
    Ys = [adata.obsm['X_pca']]

    for i in range(N_SEEDS):
        print(f"\n===== Seed {i} =====")
        seed_everything(i)
        try:
            model = SpiceMix(K=K, repli_list=repli_list, context=context, random_state=i)
            model.load_data(Ys=Ys, Ss=adjacency_list)
            model.initialize()
            model.estimate_parameters(n_epochs=200, tol=1e-3)

            # Get embeddings: metagene weights per cell
            emb = model.Xs[0].detach().cpu().numpy()
            np.save(EMB_DIR / f"spicemix{i}.npy", emb)
            print(f"Saved spicemix{i}  shape: {emb.shape}")
            del model
        except Exception as e:
            import traceback; traceback.print_exc()
        gc.collect(); torch.cuda.empty_cache()

    print("Done.")

if __name__ == "__main__": main()
