"""STG SIMVI official baseline (the key competitor). Uses the OFFICIAL SIMVI package at
/disentangle/SIMVI (NOT the SIF fork) — matches the config used for our MTG/protein SIMVI runs:
kl_weight=1, kl_gatweight=0.01, lam_mi=1000, permutation_rate=0.5, n_spatial=20, n_intrinsic=20;
train(max_epochs=100, batch_size=500, mae_epochs=25); n_neighbors=10. 10 seeds.
Saves Benchmarking_results/STG/embeddings/simvi_z{i}.npy / simvi_s{i}.npy.
Usage: run_stg_simvi_official.py --gpu 1 --seeds 0-9
"""
import os, sys, argparse, gc
ap = argparse.ArgumentParser(); ap.add_argument("--gpu", default="1"); ap.add_argument("--seeds", default="0-9")
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
sys.path.insert(0, "@WORKSPACE@/SIMVI")   # official SIMVI only
import scanpy as sc, numpy as np, torch, gc
from pathlib import Path
from pytorch_lightning.utilities.seed import seed_everything
REPRO = Path("@WORKSPACE@/SIMVI_reproducibility")
EMB = REPRO/"Benchmarking_results/STG/embeddings"; EMB.mkdir(parents=True, exist_ok=True)
lo, hi = map(int, args.seeds.split("-"))

from simvi.model import SimVI
a = sc.read_h5ad(REPRO/"datasets/stg_merfish/stg_concat.h5ad")
a.obs["batch"] = a.obs["batch"].astype(str).astype("category")
print("STG:", a.shape, flush=True)
SimVI.setup_anndata(a, batch_key="batch")
edge_index = SimVI.extract_edge_index(a, n_neighbors=10, batch_key="batch")
for i in range(lo, hi+1):
    if (EMB/f"simvi_z{i}.npy").exists(): print(f"skip simvi {i}", flush=True); continue
    seed_everything(i)
    try:
        m = SimVI(a, kl_weight=1, kl_gatweight=0.01, lam_mi=1000, permutation_rate=0.5, n_spatial=20, n_intrinsic=20)
        m.train(edge_index, max_epochs=100, batch_size=500, use_gpu=True, mae_epochs=25)
        np.save(EMB/f"simvi_z{i}.npy", m.get_latent_representation(edge_index, representation_kind="intrinsic", give_mean=True))
        np.save(EMB/f"simvi_s{i}.npy", m.get_latent_representation(edge_index, representation_kind="interaction", give_mean=True))
        print(f"saved simvi {i}", flush=True); del m
    except Exception:
        import traceback; traceback.print_exc()
    gc.collect(); torch.cuda.empty_cache()
print("STG SIMVI official done.", flush=True)
