"""PCA30 of the official normalized GraphST reconstruction, before label masks.

Execute only in the existing pyg_benchmark environment, sklearn 1.7.2, matching
the 2026-10-13 recovered-run scorer. This module never reads reference labels.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "4"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=range(10), required=True)
    args = parser.parse_args()
    import numpy as np
    import sklearn
    from sklearn.decomposition import PCA
    assert sklearn.__version__ == "1.7.2", sklearn.__version__
    root = Path("@WORKSPACE@/results/benchmark_na_retrain/graphst/runs")
    run_dir = root / f"seed{args.seed}"
    for name in ("embedding.npy", "pca_receipt.json"):
        if (run_dir / name).exists():
            raise RuntimeError(f"Refuse to overwrite {run_dir/name}")
    start = time.monotonic()
    original = np.load(run_dir / "reconstruction_l2.npy")
    assert original.shape == (122564, 1000) and np.isfinite(original).all()
    model = PCA(n_components=30, random_state=0)
    embedding = model.fit_transform(original)
    embedding = np.asarray(embedding, dtype=np.float32, order="C")
    assert embedding.shape == (122564, 30) and np.isfinite(embedding).all()
    np.save(run_dir / "embedding.npy", embedding, allow_pickle=False)
    np.savez_compressed(run_dir / "pca_model.npz", components=model.components_,
                        mean=model.mean_, explained_variance=model.explained_variance_,
                        explained_variance_ratio=model.explained_variance_ratio_)
    receipt = dict(status="PCA30_COMPLETE", seed=args.seed, n_cells=len(embedding),
                   source_sha256=sha(__file__), elapsed_seconds=time.monotonic()-start,
                   sklearn_version=sklearn.__version__, n_components=30, random_state=0,
                   actual_solver=model._fit_svd_solver, labels_used=[],
                   input_sha256=sha(run_dir/"reconstruction_l2.npy"),
                   embedding_sha256=sha(run_dir/"embedding.npy"),
                   note="Exact recovery transform, fitted on every cell before reference-label masks")
    (run_dir / "pca_receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
