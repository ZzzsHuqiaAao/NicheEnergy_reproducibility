"""Re-run the SIMVI baseline on CosMx with the OFFICIAL SIMVI package.

The earlier CosMx SIMVI baseline was emulated with our SIF codebase
(SIMVI_xattn_protein: gat + permutation + no Dirichlet + no adversarial) and
underperformed even scVI on cell-type preservation. WB/MTG instead used the
official package at @WORKSPACE@/SIMVI. This script reruns
CosMx SIMVI with that official package, matching the WB config exactly, so the
SIMVI baseline is consistent across datasets. Saves simviofficial_{z,s}{i}.npy.
Usage: python simvi_official.py --gpu 1
"""
import os, sys, gc, argparse
ap = argparse.ArgumentParser(); ap.add_argument("--gpu", default="1"); ap.add_argument("--seeds", default="0-9")
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
# official SIMVI first on the path (NOT SIMVI_xattn_protein)
sys.path.insert(0, "@WORKSPACE@/SIMVI")
sys.path.insert(0, "@WORKSPACE@/SIMVI_reproducibility/benchmarking/cosmx_lymph")
import numpy as np, torch
from pathlib import Path
from pytorch_lightning.utilities.seed import seed_everything
from _load_cosmx import load_cosmx_counts

EMB = Path("@WORKSPACE@/SIMVI_reproducibility/Benchmarking_results/CosMx_lymph/embeddings")


def main():
    import simvi
    print("simvi path:", simvi.__file__, flush=True)
    from simvi.model import SimVI
    adata = load_cosmx_counts()                 # raw counts in X
    adata.layers["counts"] = adata.X.copy()
    SimVI.setup_anndata(adata, layer="counts", batch_key="batch")
    edge_index = SimVI.extract_edge_index(adata, batch_key="batch", spatial_key="spatial",
                                          method="knn", n_neighbors=10)
    print("edge_index:", edge_index.shape, flush=True)
    lo, hi = map(int, args.seeds.split("-"))
    for i in range(lo, hi + 1):
        if (EMB / f"simviofficial_z{i}.npy").exists():
            print(f"skip seed {i}", flush=True); continue
        print(f"\n===== SIMVI(official) seed {i} =====", flush=True); seed_everything(i)
        try:
            model = SimVI(adata, kl_weight=1, kl_gatweight=0.01, lam_mi=1000,
                          permutation_rate=0.5, n_spatial=20, n_intrinsic=20)
            model.train(edge_index, max_epochs=100, batch_size=500, use_gpu=True, mae_epochs=25)
            z = model.get_latent_representation(edge_index, representation_kind="intrinsic", give_mean=True)
            s = model.get_latent_representation(edge_index, representation_kind="interaction", give_mean=True)
            np.save(EMB / f"simviofficial_z{i}.npy", z); np.save(EMB / f"simviofficial_s{i}.npy", s)
            print(f"  saved simviofficial_{{z,s}}{i}  z{z.shape}", flush=True); del model, z, s
        except Exception:
            import traceback; traceback.print_exc()
        gc.collect(); torch.cuda.empty_cache()
    print("CosMx official SIMVI done.", flush=True)


if __name__ == "__main__":
    main()
