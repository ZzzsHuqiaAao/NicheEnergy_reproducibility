"""Isolated CRC-only refinement heads over native posterior-mean ``s``.

``x_mean`` is the exact previous neighborhood-head compatibility arm: incoming
non-self protein means, an s -> 128 -> marker MLP, and summed squared error.
Other targets must be constructed by the trainer using *unlabelled* frozen z,
the declared graph, and optional unsupervised clusters of that z. The module
never clusters, reads AnnData labels, or changes the graph/embedding readout.

For non-x targets the trainer must pre-standardize each declared target group
using fixed, unlabelled full-input statistics and record those statistics in its
receipt. No minibatch centering/scaling occurs here. The squared errors are
summed, then divided by target_dim / n_input (target_dim / 56 for this CRC data).
This controls the loss increase from target dimensionality, not all possible
differences in target difficulty. Targets and masks are detached copies in
nonpersistent buffers: they move with the model but never enter checkpoints.
The campaign uses n_samples=1. The frozen parent's n_samples>1 branch calls an
absent helper; active refinement rejects that unsupported branch explicitly.
"""

from __future__ import annotations

import functools
import importlib
import math
from numbers import Real
from pathlib import Path
import sys

import torch
from torch import nn
from scvi.module.base import auto_move_data


from .protein_module import ProteinDesignModule, _BASE_PACKAGE, install_module
from .context_helpers import incoming_nonself_mean

_TARGET_KINDS = {
    "x_mean", "frozen_z_mean", "frozen_z_mean_var",
    "unsupervised_z_proportions", "x_mean_plus_z_proportions",
}


def validate_refinement_options(options=None):
    """Resolve the small JSON configuration; tensor payloads stay separate."""
    options = {} if options is None else options
    if not isinstance(options, dict):
        raise ValueError("context_options must be a dict")
    unknown = set(options) - {"weight", "target_kind", "head_kind", "hidden_dim", "normalization"}
    if unknown:
        raise ValueError(f"Unknown context_options fields: {sorted(unknown)}")
    weight = options.get("weight", 0.0)
    if isinstance(weight, bool) or not isinstance(weight, Real) or not math.isfinite(weight) or weight < 0:
        raise ValueError("context weight must be a finite nonnegative scalar")
    target_kind = options.get("target_kind", "x_mean")
    if not isinstance(target_kind, str) or target_kind not in _TARGET_KINDS:
        raise ValueError(f"target_kind must be one of {sorted(_TARGET_KINDS)}")
    head_kind = options.get("head_kind", "mlp")
    if not isinstance(head_kind, str) or head_kind not in ("mlp", "linear"):
        raise ValueError("head_kind must be mlp or linear")
    hidden = options.get("hidden_dim", 128)
    if isinstance(hidden, bool) or not isinstance(hidden, int) or hidden < 1:
        raise ValueError("hidden_dim must be a positive integer")
    if head_kind == "linear" and hidden != 128:
        raise ValueError("hidden_dim has no effect for a linear head; leave its default 128")
    expected_normalization = "none" if target_kind == "x_mean" else "trainer_group_standardized"
    normalization = options.get("normalization", expected_normalization)
    if normalization != expected_normalization:
        raise ValueError(f"{target_kind} requires normalization={expected_normalization!r}")
    return {
        "weight": float(weight), "target_kind": target_kind, "head_kind": head_kind,
        "hidden_dim": hidden, "normalization": normalization,
    }


def _validate_fixed_target(target, mask):
    if not torch.is_tensor(target) or target.ndim != 2 or not torch.is_floating_point(target):
        raise ValueError("fixed_target must be a floating N-by-D tensor")
    if min(target.shape) < 1 or not torch.isfinite(target).all():
        raise ValueError("fixed_target must be nonempty and finite")
    if not torch.is_tensor(mask) or mask.dtype != torch.bool or mask.shape != target.shape[:1]:
        raise ValueError("fixed_target_mask must be a boolean length-N tensor")
    # A copy is essential: subsequent trainer-side mutation must not alter a run.
    return target.detach().clone(), mask.detach().clone().to(device=target.device)


class ProteinRefinementModule(ProteinDesignModule):
    """CRC-only auxiliary head, with no changes to shared model source files."""

    def __init__(self, *args, protein_options=None, context_options=None,
                 fixed_target=None, fixed_target_mask=None, **kwargs):
        context = validate_refinement_options(context_options)
        super().__init__(*args, protein_options=protein_options, **kwargs)
        self.context_options = context
        self.refinement_options = dict(context)
        if context["weight"] == 0:
            # No new tensors, parameters, initialization, or random draws.
            self.refinement_options.update(target_dim=None, loss_scale=0.0, fixed_targets=False)
            return
        fixed = context["target_kind"] != "x_mean"
        if fixed:
            target, mask = _validate_fixed_target(fixed_target, fixed_target_mask)
            self.register_buffer("_refinement_fixed_target", target, persistent=False)
            self.register_buffer("_refinement_fixed_mask", mask, persistent=False)
            target_dim = target.shape[1]
        else:
            if fixed_target is not None or fixed_target_mask is not None:
                raise ValueError("x_mean is computed from the declared graph; do not supply fixed targets")
            target_dim = self.n_input
        if context["head_kind"] == "linear":
            self.protein_context_head = nn.Linear(self.n_spatial, target_dim)
        else:
            self.protein_context_head = nn.Sequential(
                nn.Linear(self.n_spatial, context["hidden_dim"]), nn.ReLU(),
                nn.Linear(context["hidden_dim"], target_dim),
            )
        self.refinement_options.update(
            target_dim=int(target_dim), loss_reference_dim=int(self.n_input),
            loss_scale=float(self.n_input / target_dim), fixed_targets=fixed,
            fixed_target_n_cells=int(target.shape[0]) if fixed else None,
            fixed_target_n_valid=int(mask.sum().item()) if fixed else None,
            targets_persistent_in_checkpoint=False,
        )

    @auto_move_data
    def _generic_inference(self, x, batch_index, edge_index, n_samples=1):
        if self.context_options["weight"] > 0 and n_samples != 1:
            raise ValueError("The frozen snapshot supports refinement only with n_samples=1")
        outputs = super()._generic_inference(x, batch_index, edge_index, n_samples=n_samples)
        if self.context_options["weight"] == 0:
            return outputs
        if self.refinement_options["fixed_targets"]:
            if x.shape[0] != self._refinement_fixed_target.shape[0]:
                raise ValueError("fixed targets require full-row inference before inherited minibatch slicing")
            target = self._refinement_fixed_target.to(dtype=x.dtype, device=x.device)
            valid = self._refinement_fixed_mask.to(device=x.device)
        else:
            target, valid = incoming_nonself_mean(x, edge_index)
        outputs["protein_context_target"] = target
        outputs["protein_context_mask"] = valid
        return outputs

    def _generic_loss(self, tensors, inference_outputs, generative_outputs, edge_index=None):
        result = super()._generic_loss(tensors, inference_outputs, generative_outputs, edge_index=edge_index)
        weight = self.context_options["weight"]
        if weight == 0:
            return result
        target = inference_outputs["protein_context_target"]
        valid = inference_outputs["protein_context_mask"]
        predicted = self.protein_context_head(inference_outputs["qgat_m"])
        if predicted.shape != target.shape or valid.shape != target.shape[:-1] or valid.dtype != torch.bool:
            raise ValueError("context target, mask, and predicted shapes disagree")
        raw = (predicted - target.detach()).square().sum(dim=-1)
        scale = self.refinement_options["loss_scale"]
        # Keep the compatibility arm's exact floating-point operation ordering.
        if scale != 1.0:
            raw = raw * scale
        effective = torch.where(valid, raw, torch.zeros_like(raw))
        effective = effective * (valid.numel() / valid.sum().clamp_min(1))
        result["protein_context_loss"] = effective
        result["recon_loss"] = result["recon_loss"] + weight * effective
        return result


def install_refinement_module(protein_options=None, context_options=None, *,
                              fixed_target=None, fixed_target_mask=None):
    """Install this process's constructor; return predecessor for restoration.

    Record ``module.protein_options`` and ``module.refinement_options`` in the
    training receipt, plus trainer-owned target construction/normalization/hashes.
    Zero weight uses the *exact* old ProteinDesignModule, not this subclass.
    """
    resolved = validate_refinement_options(context_options)
    if resolved["weight"] == 0:
        return install_module(protein_options)
    if resolved["target_kind"] != "x_mean":
        # Fail early, before monkey-patching; each constructor also clones input.
        _validate_fixed_target(fixed_target, fixed_target_mask)
    elif fixed_target is not None or fixed_target_mask is not None:
        raise ValueError("x_mean does not accept fixed target tensors")
    model_module = importlib.import_module("nicheenergy.model.nicheenergy")
    if Path(model_module.__file__).resolve() != _BASE_PACKAGE / "model/nicheenergy.py":
        raise ImportError("Refusing a mixed original/snapshot NicheEnergy package")
    predecessor = model_module.NicheEnergyModule
    model_module.NicheEnergyModule = functools.partial(
        ProteinRefinementModule, protein_options=protein_options,
        context_options=resolved, fixed_target=fixed_target, fixed_target_mask=fixed_target_mask,
    )
    return predecessor
