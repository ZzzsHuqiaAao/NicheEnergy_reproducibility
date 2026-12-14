"""
CellCharter proper embedding for CosMx lymph node.

CellCharter (Vargas Santamaria et al., Nature Genetics 2024) aggregates
multi-hop spatial neighborhood representations. Embedding format:
  [z | 1-hop ring mean(z) | 2-hop ring mean(z)]   (60-dim with n_latent=20)

Logic copied from cellcharter.gr._aggr._aggregate_neighbors (cannot import
the package directly due to pytorch-lightning version conflicts).
"""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import sys, gc, random
sys.path.insert(0, "@WORKSPACE@/SIMVI_xattn_protein")
sys.path.insert(0, "@WORKSPACE@/SIMVI_reproducibility/benchmarking/cosmx_lymph")
from _load_cosmx import load_cosmx_counts
from pathlib import Path
import numpy as np, torch
import scipy.sparse as sps
from scipy.sparse import coo_matrix

EMB_DIR = Path("@WORKSPACE@/SIMVI_reproducibility/Benchmarking_results/CosMx_lymph/embeddings")


def seed_all(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def _setdiag(mat, val):
    mat = mat.tolil(); mat.setdiag(val); mat = mat.tocsr()
    if val == 0: mat.eliminate_zeros()
    return mat


def _normalize(adj):
    """Row-normalize sparse matrix."""
    deg = np.array(adj.sum(axis=1)).squeeze()
    with np.errstate(divide='ignore', invalid='ignore'):
        deg_inv = np.where(deg > 0, 1.0 / deg, 0.0)
    return sps.diags(deg_inv) @ adj


def cellcharter_embedding(adj, z, n_layers=2):
    """
    [z | 1-hop mean | 2-hop ring mean | ...]
    Replicates cellcharter.gr._aggr._aggregate_neighbors exactly.
    """
    adj = adj.astype(bool)
    adj = _setdiag(adj, 0)
    adj_hop = adj.copy().astype(float)
    adj_visited = _setdiag(adj.astype(float).copy(), 1.0)

    result = [z]  # layer 0 = self
    for hop in range(1, n_layers + 1):
        if hop > 1:
            # Expand: adj_hop @ adj gives multi-hop reachability
            adj_hop = adj_hop @ adj.astype(float)
            # Remove already-visited (ring-only)
            adj_hop = (adj_hop > adj_visited).astype(float).multiply(adj_hop)
            adj_visited = adj_visited + adj_hop

        adj_hop_norm = _normalize(adj_hop)
        result.append(np.array(adj_hop_norm @ z))

    return np.hstack(result)


def main():
    import scvi as scvi_lib
    from simvi.model import SimVI
    from pytorch_lightning.utilities.seed import seed_everything as pl_seed

    adata = load_cosmx_counts()

    # Build spatial KNN graph (same parameters as NicheEnergy)
    SimVI.setup_anndata(adata, batch_key="batch")
    edge_index, _ = SimVI.extract_edge_index_and_distance(
        adata, n_neighbors=10, batch_key="batch", spatial_key="spatial", method="knn")
    N = adata.n_obs
    rows = edge_index[0].numpy(); cols = edge_index[1].numpy()
    adj = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N)).tocsr()
    print(f"Adjacency: {adj.shape}, nnz={adj.nnz}")

    # scVI with raw counts — n_layers=2, consistent with MTG benchmark
    scvi_lib.model.SCVI.setup_anndata(adata, batch_key="batch")

    for i in range(10):
        print(f"\n===== Seed {i} =====")
        pl_seed(i)
        try:
            model = scvi_lib.model.SCVI(adata, n_layers=2, n_latent=20)
            model.train(max_epochs=100, batch_size=500, use_gpu=True)
            z = model.get_latent_representation()  # (N, 20)
            np.save(EMB_DIR / f"scvi{i}.npy", z)

            # Proper CellCharter: [z | 1-hop | 2-hop] → (N, 60)
            cc = cellcharter_embedding(adj, z, n_layers=2)
            np.save(EMB_DIR / f"cellcharter{i}.npy", cc)
            print(f"Saved scvi{i} {z.shape}, cellcharter{i} {cc.shape}")
            del model
        except Exception as e:
            import traceback; traceback.print_exc()
        gc.collect(); torch.cuda.empty_cache()

    print("Done.")


if __name__ == "__main__":
    main()
