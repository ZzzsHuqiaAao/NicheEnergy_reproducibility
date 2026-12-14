"""Deterministic alpha persistence of energy-selected cells."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse, stats
from pathlib import Path
import math, hashlib
import homcloud.interface as hc
RNG_SEED=20260914
JITTER_UM=1e-6


def stable_seed(text: str, offset: int = 0) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return (int.from_bytes(digest[:8], "little") + RNG_SEED + offset) % (2**32 - 1)


def add_deterministic_jitter(points: np.ndarray, lesion_id: str) -> np.ndarray:
    rng = np.random.default_rng(stable_seed(f"jitter::{lesion_id}"))
    return points + rng.normal(0.0, JITTER_UM, size=points.shape)


def exact_top_indices(values: np.ndarray, fraction: float) -> np.ndarray:
    n_select = max(4, int(math.ceil(fraction * len(values))))
    order = np.argsort(values, kind="mergesort")
    return order[-n_select:]


def alpha_metrics(points: np.ndarray, equivalent_radius_um: float, save_to: Path | None = None) -> dict:
    if len(points) < 4:
        return {
            "h1_max_norm": 0.0,
            "h1_total_norm": 0.0,
            "h1_dominance": 0.0,
            "h1_count": 0,
            "h0_mean_norm": 0.0,
            "h0_max_norm": 0.0,
            "h0_total_norm": 0.0,
            "h0_count": 0,
        }
    pdlist = hc.PDList.from_alpha_filtration(
        points,
        squared=False,
        save_to=str(save_to) if save_to is not None else None,
        save_suppl_info=save_to is not None,
        save_boundary_map=save_to is not None,
    )
    p0 = np.asarray(
        [float(pair.death - pair.birth) for pair in pdlist.dth_diagram(0).pairs() if np.isfinite(pair.death)],
        dtype=float,
    )
    p1 = np.asarray(
        [float(pair.death - pair.birth) for pair in pdlist.dth_diagram(1).pairs() if np.isfinite(pair.death)],
        dtype=float,
    )
    p0 = p0[p0 > 0]
    p1 = p1[p1 > 0]
    radius = max(float(equivalent_radius_um), 1e-12)
    return {
        "h1_max_norm": float(p1.max() / radius) if p1.size else 0.0,
        "h1_total_norm": float(p1.sum() / radius) if p1.size else 0.0,
        "h1_dominance": float(p1.max() / p1.sum()) if p1.size and p1.sum() > 0 else 0.0,
        "h1_count": int(p1.size),
        "h0_mean_norm": float(p0.mean() / radius) if p0.size else 0.0,
        "h0_max_norm": float(p0.max() / radius) if p0.size else 0.0,
        "h0_total_norm": float(p0.sum() / radius) if p0.size else 0.0,
        "h0_count": int(p0.size),
    }
