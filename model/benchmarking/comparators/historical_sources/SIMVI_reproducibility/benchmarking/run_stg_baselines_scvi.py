"""STG RNA baselines runnable in the simvi env: Harmony + scVI (matching MTG settings).
scVI: counts, SCVI(n_layers=2, n_latent=20) default ZINB, 10 seeds. Harmony: PCA(log-norm) ->
harmonypy on batch (1 run). Saves to Benchmarking_results/STG/embeddings/{harmony0,scvi{i}}.npy.
Usage: run_stg_baselines_scvi.py --gpu 2 --seeds 0-9
"""
import os, sys, argparse, gc
ap = argparse.ArgumentParser(); ap.add_argument("--gpu", default="2"); ap.add_argument("--seeds", default="0-9")
ap.add_argument("--methods", default="harmony,scvi"); args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
import scanpy as sc, numpy as np, torch, gc
from pathlib import Path
REPRO = Path("@WORKSPACE@/SIMVI_reproducibility")
EMB = REPRO/"Benchmarking_results/STG/embeddings"; EMB.mkdir(parents=True, exist_ok=True)
lo, hi = map(int, args.seeds.split("-")); methods = args.methods.split(",")


def load():
    a = sc.read_h5ad(REPRO/"datasets/stg_merfish/stg_concat.h5ad")
    a.obs["batch"] = a.obs["batch"].astype(str).astype("category")
    return a


def run_harmony(a):
    if (EMB/"harmony0.npy").exists(): print("skip harmony", flush=True); return
    import harmonypy
    b = a.copy(); sc.pp.normalize_total(b, target_sum=1e4); sc.pp.log1p(b); sc.pp.scale(b, max_value=10)
    sc.pp.pca(b, n_comps=30)
    ho = harmonypy.run_harmony(b.obsm["X_pca"], b.obs, ["batch"])
    Z = ho.Z_corr.T
    np.save(EMB/"harmony0.npy", np.asarray(Z, np.float32)); print(f"saved harmony0 {Z.shape}", flush=True)


def run_scvi(a):
    import scvi
    for i in range(lo, hi+1):
        if (EMB/f"scvi{i}.npy").exists(): print(f"skip scvi{i}", flush=True); continue
        scvi.settings.seed = i
        b = a.copy(); scvi.model.SCVI.setup_anndata(b, batch_key="batch")
        vae = scvi.model.SCVI(b, n_layers=2, n_latent=20)
        vae.train(max_epochs=100, batch_size=512)   # scvi auto-detects GPU (CUDA_VISIBLE_DEVICES)
        np.save(EMB/f"scvi{i}.npy", np.asarray(vae.get_latent_representation(b), np.float32))
        print(f"saved scvi{i}", flush=True); del vae, b; gc.collect(); torch.cuda.empty_cache()


a = load(); print("STG:", a.shape, flush=True)
if "harmony" in methods: run_harmony(a)
if "scvi" in methods: run_scvi(a)
print("STG scvi-env baselines done.", flush=True)
