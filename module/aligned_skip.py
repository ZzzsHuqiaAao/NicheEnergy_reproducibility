"""Fixed RMS-preserving aligned protein context branch inside native q_s.

For one independently trained parent, a label-free asset contains an aligned
target ``A`` and a scalar ``c``.  The candidate posterior mean is

    q_s.mean = c * (residual_mean + A)

while the matched adapter-off control returns ``residual_mean`` byte-for-byte.
The branch wraps ``gat_mean.forward`` and therefore precedes the frozen
variance head, sampling, KL_s, Student-t4 decoder, and native-s export.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import types
from typing import Any

import numpy as np


CANDIDATE_ROLE = "rms_preserving_aligned_on"
CONTROL_ROLE = "adapter_off"
ROLES = frozenset({CANDIDATE_ROLE, CONTROL_ROLE})
N_OBS = 253819
DIM = 20


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def global_rms(value: np.ndarray) -> float:
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("RMS input must be nonempty and finite")
    return float(np.sqrt(np.mean(np.square(array), dtype=np.float64)))


def fit_centered_alignment(
    target: np.ndarray,
    parent_s: np.ndarray,
    *,
    expected_n_obs: int = N_OBS,
) -> dict[str, Any]:
    """Fit the frozen full-row centered O(20) alignment without labels."""
    target64 = np.asarray(target, dtype=np.float64)
    parent64 = np.asarray(parent_s, dtype=np.float64)
    if target64.shape != (expected_n_obs, DIM) or parent64.shape != (expected_n_obs, DIM):
        raise ValueError(f"Expected two ({expected_n_obs},{DIM}) matrices")
    if not np.isfinite(target64).all() or not np.isfinite(parent64).all():
        raise ValueError("Alignment inputs must be finite")
    target_mean = target64.mean(axis=0, dtype=np.float64)
    parent_mean = parent64.mean(axis=0, dtype=np.float64)
    target_centered = target64 - target_mean
    parent_centered = parent64 - parent_mean
    cross = target_centered.T @ parent_centered
    left, singular_values, right_t = np.linalg.svd(cross, full_matrices=False)
    rotation = left @ right_t
    orthogonality_error = float(np.max(np.abs(rotation.T @ rotation - np.eye(DIM))))
    if orthogonality_error > 1e-10:
        raise ValueError("Procrustes rotation is not orthogonal")
    aligned64 = target_centered @ rotation
    parent_rms = global_rms(parent64)
    aligned_pre_scale_rms = global_rms(aligned64)
    if parent_rms <= 0 or aligned_pre_scale_rms <= 0:
        raise ValueError("Alignment RMS must be positive")
    equal_rms_scale = parent_rms / aligned_pre_scale_rms
    # Freeze the branch itself in float32, matching runtime posterior arithmetic.
    aligned = np.asarray(aligned64 * equal_rms_scale, dtype=np.float32, order="C")
    parent32 = np.asarray(parent_s, dtype=np.float32, order="C")
    pre_total = np.asarray(parent32 + aligned, dtype=np.float32, order="C")
    rms_preserving_factor = np.float32(global_rms(parent32) / global_rms(pre_total))
    total = np.asarray(pre_total * rms_preserving_factor, dtype=np.float32, order="C")
    aligned_rms = global_rms(aligned)
    total_rms = global_rms(total)
    if not math.isclose(aligned_rms, parent_rms, rel_tol=0.0, abs_tol=2e-6):
        raise ValueError("Equal-RMS target contract failed after float32 freeze")
    if not math.isclose(total_rms, parent_rms, rel_tol=0.0, abs_tol=2e-6):
        raise ValueError("RMS-preserving total contract failed after float32 freeze")
    correlation = float(
        np.sum(parent_centered * aligned, dtype=np.float64)
        / math.sqrt(
            float(np.sum(np.square(parent_centered), dtype=np.float64))
            * float(np.sum(np.square(aligned), dtype=np.float64))
        )
    )
    return {
        "aligned": aligned,
        "candidate_total": total,
        "rotation": rotation,
        "singular_values": singular_values,
        "target_mean": target_mean,
        "parent_mean": parent_mean,
        "parent_global_rms": parent_rms,
        "aligned_pre_scale_global_rms": aligned_pre_scale_rms,
        "aligned_global_rms": aligned_rms,
        "candidate_total_global_rms": total_rms,
        "equal_rms_scale": float(equal_rms_scale),
        "rms_preserving_factor": float(rms_preserving_factor),
        "orthogonality_max_abs_error": orthogonality_error,
        "rotation_determinant": float(np.linalg.det(rotation)),
        "centered_flattened_correlation": correlation,
        "aligned_column_mean_max_abs": float(np.max(np.abs(aligned.mean(axis=0, dtype=np.float64)))),
    }


def _load_asset(
    receipt_path: str | Path,
    expected_sha256: str,
    *,
    expected_n_obs: int = N_OBS,
) -> tuple[dict, np.ndarray]:
    path = Path(receipt_path).resolve()
    if sha256_file(path) != expected_sha256:
        raise ValueError("Aligned asset receipt hash changed")
    receipt = json.loads(path.read_text())
    if receipt.get("status") != "PASS_FROZEN_ALIGNED_CONTEXT_ASSET_V1":
        raise ValueError("Aligned asset receipt is not frozen")
    if receipt.get("n_obs") != expected_n_obs or receipt.get("dimension") != DIM:
        raise ValueError("Aligned asset dimensions changed")
    if (receipt.get("target_construction_labels_used") is not False
            or receipt.get("procrustes_labels_used") is not False):
        raise ValueError("Aligned asset label provenance changed")
    record = receipt["aligned_target"]
    target_path = Path(record["path"])
    if not target_path.is_absolute():
        target_path = path.parent / target_path
    if (record["sha256"] != sha256_file(target_path)
            or record["bytes"] != target_path.stat().st_size):
        raise ValueError("Aligned target file receipt changed")
    target = np.load(target_path, allow_pickle=False)
    if (target.shape != (expected_n_obs, DIM) or target.dtype != np.float32
            or not np.isfinite(target).all()):
        raise ValueError("Aligned target array is invalid")
    if record["array_sha256"] != canonical_array_sha256(target):
        raise ValueError("Aligned target canonical hash changed")
    return receipt, target


def attach(
    module: Any,
    *,
    asset_receipt_path: str | Path,
    asset_receipt_sha256: str,
    role: str,
    expected_parent_seed: int,
    expected_obs_order_sha256: str,
    expected_n_obs: int = N_OBS,
) -> Any:
    """Attach the fixed branch before variance/sampling/KL/decoder/export."""
    import torch

    if role not in ROLES:
        raise ValueError(f"Unknown aligned-context role: {role}")
    if getattr(module, "dis_to_use", None) != "normal":
        raise ValueError("Aligned context is protein-only")
    if getattr(module, "spatial_encoder_type", None) != "xattn" or module.n_spatial != DIM:
        raise ValueError("Aligned context requires native 20D DACA/xattn")
    options = getattr(module, "protein_options", {})
    if options.get("mode") != "student_fixed" or float(options.get("student_t_df", math.nan)) != 4.0:
        raise ValueError("Aligned context keeps Student-t(df=4)")
    receipt, target = _load_asset(
        asset_receipt_path, asset_receipt_sha256, expected_n_obs=expected_n_obs,
    )
    if receipt["parent_seed"] != expected_parent_seed:
        raise ValueError("Aligned asset belongs to a different parent")
    if receipt["obs_order_sha256"] != expected_obs_order_sha256:
        raise ValueError("Aligned asset row order changed")
    factor = float(receipt["rms_preserving_factor"])
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("Invalid RMS-preserving factor")

    attention = module.gat_mean
    tensor = torch.from_numpy(np.array(target, dtype=np.float32, order="C", copy=True))
    tensor.requires_grad_(False)
    attention.register_buffer("_aligned_context_target", tensor, persistent=False)
    original_forward = attention.forward

    def aligned_forward(self, x, edge_index, edge_distance=None, return_attention=False,
                        apply_dropout=None):
        output = original_forward(
            x, edge_index, edge_distance=edge_distance,
            return_attention=return_attention, apply_dropout=apply_dropout,
        )
        if not isinstance(output, tuple) or len(output) != 2:
            raise ValueError("DACA mean encoder must return (mean, attention)")
        residual, payload = output
        frozen = self._aligned_context_target
        if residual.ndim != 2 or tuple(residual.shape) != tuple(frozen.shape):
            raise ValueError("Aligned context requires full-row inference")
        if frozen.device != residual.device or frozen.dtype != residual.dtype:
            raise ValueError("Model/target device or dtype mismatch")
        if role == CONTROL_ROLE:
            total = residual
        else:
            total = residual.new_tensor(factor) * (residual + frozen.detach())
        return total, payload

    attention.forward = types.MethodType(aligned_forward, attention)
    module.aligned_context_skip_metadata = {
        "status": "ACTIVE",
        "role": role,
        "formula": "c*(residual_mu+A_aligned_equal_rms)" if role == CANDIDATE_ROLE else "residual_mu",
        "fraction": 1.0,
        "rms_preserving_factor": factor if role == CANDIDATE_ROLE else 1.0,
        "candidate_factor": factor,
        "centered_orthogonal_procrustes": True,
        "orthogonal_group": "O(20)_reflection_allowed",
        "target_detached": True,
        "target_nonpersistent": True,
        "extra_trainable_parameters": 0,
        "applied_before_variance": True,
        "applied_before_sampling": True,
        "applied_before_kl_s": True,
        "applied_before_student_t4_decoder": True,
        "native_s_export_is_model_total_mean": True,
        "posthoc_scoring_transform": False,
        "asset_receipt_path": str(Path(asset_receipt_path).resolve()),
        "asset_receipt_sha256": asset_receipt_sha256,
        "parent_seed": expected_parent_seed,
        "obs_order_sha256": expected_obs_order_sha256,
        "target_construction_labels_used": False,
        "procrustes_labels_used": False,
    }
    return module


def freeze_decoder_only(module: Any) -> dict[str, Any]:
    """Freeze every parameter except the matched continuous-protein decoder."""
    # Construct/load the inherited auxiliary head for checkpoint compatibility,
    # but remove its loss from both arms. Its parameters remain frozen.
    if hasattr(module, "context_options"):
        module.context_options["weight"] = 0.0
    if hasattr(module, "refinement_options"):
        module.refinement_options["weight"] = 0.0
    trainable, frozen = [], []
    for name, parameter in module.named_parameters():
        active = name.startswith("normal_decoder.")
        parameter.requires_grad_(active)
        (trainable if active else frozen).append(name)
    if not trainable or any(not name.startswith("normal_decoder.") for name in trainable):
        raise ValueError("Decoder-only whitelist failed")
    return {
        "status": "PASS_DECODER_ONLY_WHITELIST",
        "trainable_parameter_names": sorted(trainable),
        "frozen_parameter_names": sorted(frozen),
        "trainable_parameter_count": int(sum(
            parameter.numel() for name, parameter in module.named_parameters()
            if name in trainable
        )),
        "frozen_parameter_count": int(sum(
            parameter.numel() for name, parameter in module.named_parameters()
            if name in frozen
        )),
        "inherited_auxiliary_loss_weight": 0.0,
    }
