"""scVI + CellCharter + Harmony baselines for CosMx lymph node.
Run with: conda activate simvi
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "4"
import sys, gc
sys.path.insert(0, "@WORKSPACE@/SIMVI_xattn_protein")
from pathlib import Path
import scanpy as sc, numpy as np, torch
from pytorch_lightning.utilities.seed import seed_everything

ADATA_FP = Path("@WORKSPACE@/SIMVI_reproducibility/datasets/cosmx_lymph/lymph_node_niche_annotated.h5ad")
EMB_DIR  = Path("@WORKSPACE@/SIMVI_reproducibility/Benchmarking_results/CosMx_lymph/embeddings")
EMB_DIR.mkdir(parents=True, exist_ok=True)

def load_adata():
    adata = sc.read_h5ad(ADATA_FP)
    adata = adata[:, adata.var["highly_variable"]].copy()
    adata.obs["batch"] = "lymph_node"
    # X is already log-normalized; for scVI we need raw counts
    # Use X as continuous input (scVI with continuous mode)
    return adata

def main():
    import scvi
    from scipy.sparse import csr_matrix, issparse
    from sklearn.decomposition import PCA
    import harmonypy as hm
    from simvi.model import SimVI

    adata = load_adata()
    print(adata)

    # ── Harmony (PCA + Harmony) ──────────────────────────────────────────
    print("\nRunning Harmony ...")
    sc.pp.scale(adata, max_value=10)
    sc.pp.pca(adata, n_comps=30)
    for i in range(10):
        seed_everything(i)
        ho = hm.run_harmony(adata.obsm["X_pca"], adata.obs, ["batch"], random_state=i)
        np.save(EMB_DIR / f"harmony{i}.npy", ho.Z_corr.T)
        print(f"  Saved harmony{i}")

    # ── scVI ──────────────────────────────────────────────────────────────
    print("\nRunning scVI ...")
    # scVI works on log-normalized; use continuous model
    adata_scvi = sc.read_h5ad(ADATA_FP)
    adata_scvi = adata_scvi[:, adata_scvi.var["highly_variable"]].copy()
    adata_scvi.obs["batch"] = "lymph_node"
    # scVI needs counts - use rounded data as proxy
    adata_scvi.layers["counts"] = np.round(np.expm1(adata_scvi.X)).astype(np.float32)
    scvi.model.SCVI.setup_anndata(adata_scvi, layer="counts", batch_key="batch")
    for i in range(10):
        seed_everything(i)
        model_scvi = scvi.model.SCVI(adata_scvi, n_latent=20)
        model_scvi.train(max_epochs=100, train_size=0.95, random_state=i, progress_bar_refresh_rate=0)
        z = model_scvi.get_latent_representation()
        np.save(EMB_DIR / f"scvi{i}.npy", z)
        print(f"  Saved scvi{i}  shape: {z.shape}")
        del model_scvi
        gc.collect(); torch.cuda.empty_cache()

    # ── CellCharter (scVI + spatial average) ──────────────────────────────
    print("\nBuilding CellCharter embeddings from scVI ...")
    SimVI.setup_anndata(adata, batch_key="batch", is_count_data=False)
    edge_index, _ = SimVI.extract_edge_index_and_distance(
        adata, n_neighbors=10, batch_key="batch", spatial_key="spatial", method="knn")
    from scipy.sparse import coo_matrix
    N = adata.n_obs
    coo = coo_matrix((np.ones(edge_index.shape[1]), (edge_index[0].numpy(), edge_index[1].numpy())), shape=(N,N))
    adj = coo.tocsr()
    for i in range(10):
        scvi_z = np.load(EMB_DIR / f"scvi{i}.npy")
        scvi_avg = 0.1 * (adj @ scvi_z)
        cellcharter = np.hstack([scvi_z, scvi_avg])
        np.save(EMB_DIR / f"cellcharter{i}.npy", cellcharter)
        print(f"  Saved cellcharter{i}  shape: {cellcharter.shape}")

    print("Done.")

if __name__ == "__main__": main()
