"""Tumour mask and interface geometry metrics."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse, stats
from pathlib import Path
from scipy.spatial import cKDTree


def as_bool(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    values = series.astype(str).str.lower()
    if not values.isin(["true", "false", "1", "0"]).all():
        raise RuntimeError(f"cannot parse boolean values: {values.value_counts().head().to_dict()}")
    return values.isin(["true", "1"]).to_numpy(dtype=bool)


def tumour_side_boundary(mask: np.ndarray, edges: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    crossing = mask[edges[:, 0]] != mask[edges[:, 1]]
    selected = edges[crossing]
    output = np.zeros(len(mask), dtype=bool)
    if len(selected):
        u, v = selected[:, 0], selected[:, 1]
        output[u[mask[u]]] = True
        output[v[mask[v]]] = True
    return output


def reference_tumour_side_boundary(
    tumour: np.ndarray,
    known: np.ndarray,
    edges: np.ndarray,
) -> np.ndarray:
    tumour = np.asarray(tumour, dtype=bool)
    known = np.asarray(known, dtype=bool)
    non = known & ~tumour
    output = np.zeros(len(tumour), dtype=bool)
    u, v = edges[:, 0], edges[:, 1]
    forward = tumour[u] & non[v]
    reverse = non[u] & tumour[v]
    output[u[forward]] = True
    output[v[reverse]] = True
    return output


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    tp = int(np.count_nonzero(y_true & y_pred))
    fp = int(np.count_nonzero(~y_true & y_pred))
    fn = int(np.count_nonzero(y_true & ~y_pred))
    tn = int(np.count_nonzero(~y_true & ~y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {
        "n": int(len(y_true)), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1, "iou": iou,
    }


def boundary_metrics(
    section: str,
    method: str,
    pred_rows: np.ndarray,
    ref_rows: np.ndarray,
    xy: np.ndarray,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    pred_rows = np.asarray(pred_rows, dtype=np.int64)
    ref_rows = np.asarray(ref_rows, dtype=np.int64)
    pred_xy = xy[pred_rows]
    ref_xy = xy[ref_rows]
    if len(pred_rows) and len(ref_rows):
        a = cKDTree(ref_xy).query(pred_xy, k=1, workers=-1)[0]
        b = cKDTree(pred_xy).query(ref_xy, k=1, workers=-1)[0]
    else:
        a = np.full(len(pred_rows), np.inf)
        b = np.full(len(ref_rows), np.inf)
    rows: list[dict[str, object]] = []
    exact_tp = int(np.intersect1d(pred_rows, ref_rows, assume_unique=True).size)
    for tolerance in (0.0, 10.0, 20.0, 30.0):
        if tolerance == 0.0:
            precision = exact_tp / len(pred_rows) if len(pred_rows) else 0.0
            recall = exact_tp / len(ref_rows) if len(ref_rows) else 0.0
        else:
            precision = float(np.mean(a <= tolerance + 1e-9)) if len(a) else 0.0
            recall = float(np.mean(b <= tolerance + 1e-9)) if len(b) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "section": section,
                "method": method,
                "tolerance_um": tolerance,
                "n_predicted_boundary": int(len(pred_rows)),
                "n_reference_boundary": int(len(ref_rows)),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    if len(a) and len(b):
        geometry = {
            "section": section,
            "method": method,
            "n_predicted_boundary": int(len(a)),
            "n_reference_boundary": int(len(b)),
            "pred_to_ref_mean_um": float(np.mean(a)),
            "ref_to_pred_mean_um": float(np.mean(b)),
            "assd_um": float((np.mean(a) + np.mean(b)) / 2),
            "pred_to_ref_q95_um": float(np.quantile(a, 0.95)),
            "ref_to_pred_q95_um": float(np.quantile(b, 0.95)),
            "symmetric_hd95_um": float(max(np.quantile(a, 0.95), np.quantile(b, 0.95))),
        }
    else:
        geometry = {
            "section": section,
            "method": method,
            "n_predicted_boundary": int(len(a)),
            "n_reference_boundary": int(len(b)),
            "pred_to_ref_mean_um": float("nan"),
            "ref_to_pred_mean_um": float("nan"),
            "assd_um": float("nan"),
            "pred_to_ref_q95_um": float("nan"),
            "ref_to_pred_q95_um": float("nan"),
            "symmetric_hd95_um": float("nan"),
        }
    return rows, geometry
