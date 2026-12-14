"""Common data loading for CosMx lymph node benchmark.
Uses adata.raw.X (integer counts) filtered to HVGs, single batch.
"""
from pathlib import Path
import scanpy as sc, numpy as np
from scipy.sparse import issparse

ADATA_FP = Path("@WORKSPACE@/SIMVI_reproducibility/datasets/cosmx_lymph/lymph_node_niche_annotated.h5ad")

def load_cosmx_counts():
    """Load CosMx with raw counts as X, filtered to HVGs."""
    adata = sc.read_h5ad(ADATA_FP)

    # Move raw counts to X, filtered to the current var space (6195 genes)
    # adata.raw has 6519 genes; adata.var has 6195 of those genes
    raw_adata = adata.raw.to_adata()           # 19718 x 6519 with raw counts
    # Subset raw to adata.var_names (intersection)
    common_genes = adata.var_names             # 6195 genes
    raw_sub = raw_adata[:, common_genes].copy()
    adata.X = raw_sub.X                        # put raw counts back as X

    # Filter to HVGs (1227 genes)
    adata = adata[:, adata.var["highly_variable"]].copy()

    # Ensure counts are dense integer
    if issparse(adata.X):
        adata.X = adata.X.toarray()
    adata.X = adata.X.astype(np.float32)

    # Single batch
    adata.obs["batch"] = "lymph_node"
    for c in ["batch", "cell_type", "niche"]:
        adata.obs[c] = adata.obs[c].astype(str).astype("category")

    print(f"CosMx counts loaded: {adata.shape}")
    print(f"  X dtype: {adata.X.dtype}  min: {adata.X.min():.0f}  max: {adata.X.max():.0f}")
    print(f"  Integer values: {np.allclose(adata.X, adata.X.astype(int))}")
    print(f"  cell_type: {adata.obs['cell_type'].nunique()} categories")
    print(f"  niche: {adata.obs['niche'].nunique()} categories")
    print(adata.obs["niche"].value_counts())
    return adata

def load_cosmx_normalized():
    """Load CosMx with log-normalized X (for STAGATE/GraphST baselines)."""
    adata = sc.read_h5ad(ADATA_FP)
    adata = adata[:, adata.var["highly_variable"]].copy()  # 1227 HVGs
    # X is already log-normalized
    adata.obs["batch"] = "lymph_node"
    for c in ["batch", "cell_type", "niche"]:
        adata.obs[c] = adata.obs[c].astype(str).astype("category")
    return adata


def load_cosmx_for_nsf():
    """Load CosMx with raw counts, filtered and ready for Pearson residuals (NSF/MEFISTO)."""
    import scanpy as sc, numpy as np
    from scipy.sparse import issparse
    adata = sc.read_h5ad(ADATA_FP)
    # Move raw counts to X
    raw_adata = adata.raw.to_adata()
    common_genes = adata.var_names
    raw_sub = raw_adata[:, common_genes].copy()
    adata.X = raw_sub.X
    if issparse(adata.X):
        adata.X = adata.X.toarray()
    adata.X = adata.X.astype(np.float32)
    # Filter HVGs
    adata = adata[:, adata.var["highly_variable"]].copy()
    # Critical: filter cells/genes to avoid NaN in Pearson residuals
    sc.pp.filter_cells(adata, min_genes=5)
    sc.pp.filter_genes(adata, min_cells=10)
    adata.obs["batch"] = "lymph_node"
    for c in ["batch", "cell_type", "niche"]:
        adata.obs[c] = adata.obs[c].astype(str).astype("category")
    print(f"CosMx for NSF loaded: {adata.shape}")
    return adata
