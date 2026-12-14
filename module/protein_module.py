"""Isolated CRC protein observation models; the shared RNA code is untouched.

All losses sum features and return one value per cell, as in the historical
normal/MSE branch. ``feature_scale_multiplier`` is a positive, fixed scalar:
it multiplies observation scales for probability models and divides residuals
for nonlegacy MSE and pseudo-Huber. Consequently it changes reconstruction/regularizer balance;
it is NOT a multiplier on the final loss. Its default is 1.

``legacy_mse`` provides exact MSE compatibility with no additional parameters,
buffers, random draws, or output transformations.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import StudentT

from nicheenergy.module.nicheenergy import NicheEnergyModule as _BaseModule


_BASE_SOURCE = Path(inspect.getfile(_BaseModule)).resolve()
_BASE_PACKAGE = _BASE_SOURCE.parents[1]

_COMMON = {"mode", "decoder_output", "feature_scale_multiplier"}
_SPECIFIC = {
    "legacy_mse": set(),
    "mse": set(),
    "weighted_mse": {"feature_weights"},
    "student_fixed": {"student_t_df", "scale"},
    "pseudo_huber": {"delta"},
    "laplace_fixed": {"laplace_b"},
    "contaminated_gaussian": {"contamination_prob", "broad_factor"},
    "gaussian_bounded": {"scale_prior_weight"},
}


def _positive(value, name, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite scalar number")
    result = float(value)
    if not math.isfinite(result) or result < 0 or (result == 0 and not allow_zero):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")
    return result


def validate_options(options=None):
    """Return a fresh, fully resolved JSON-serializable configuration."""
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("protein_options must be a dict")
    options = dict(options)
    mode = options.get("mode", "legacy_mse")
    if not isinstance(mode, str) or mode not in _SPECIFIC:
        raise ValueError(f"Unknown protein mode {mode!r}; choose {sorted(_SPECIFIC)}")
    unknown = set(options) - _COMMON - _SPECIFIC[mode]
    if unknown:
        raise ValueError(f"Unknown or mode-inapplicable protein options: {sorted(unknown)}")
    output = options.get("decoder_output", "linear")
    if output not in ("linear", "softplus"):
        raise ValueError("decoder_output must be linear or softplus")
    multiplier = _positive(options.get("feature_scale_multiplier", 1.0), "feature_scale_multiplier")
    cfg = dict(mode=mode, decoder_output=output, feature_scale_multiplier=multiplier)
    if mode == "legacy_mse":
        if output != "linear" or multiplier != 1.0:
            raise ValueError("legacy_mse requires linear output and unit feature_scale_multiplier")
    elif mode == "weighted_mse":
        values = options.get("feature_weights")
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError("weighted_mse requires a nonempty feature_weights list")
        if multiplier != 1.0:
            raise ValueError("weighted_mse uses explicit feature_weights; feature_scale_multiplier must be 1")
        cfg["feature_weights"] = [_positive(v, "feature_weights element") for v in values]
    elif mode == "student_fixed":
        df = _positive(options.get("student_t_df", 4.0), "student_t_df")
        if df not in (3.0, 4.0, 8.0):
            raise ValueError("student_t_df must be one of the frozen candidates 3, 4, 8")
        cfg.update(student_t_df=df, scale=_positive(
            options.get("scale", math.sqrt((df + 1.0) / (2.0 * df))), "scale"))
    elif mode == "pseudo_huber":
        cfg["delta"] = _positive(options.get("delta", 1.0), "delta")
    elif mode == "laplace_fixed":
        # b=.5 matches variance .5 of the Gaussian implicit in legacy MSE.
        # Laplace has no quadratic local-curvature match to MSE.
        cfg["laplace_b"] = _positive(options.get("laplace_b", 0.5), "laplace_b")
    elif mode == "contaminated_gaussian":
        probability = _positive(options.get("contamination_prob", 0.05), "contamination_prob")
        factor = _positive(options.get("broad_factor", 3.0), "broad_factor")
        if probability not in (0.05, 0.1) or factor not in (3.0, 5.0):
            raise ValueError("contaminated_gaussian requires p in {.05,.1} and broad_factor in {3,5}")
        cfg.update(contamination_prob=probability, broad_factor=factor)
    elif mode == "gaussian_bounded":
        cfg["scale_prior_weight"] = _positive(
            options.get("scale_prior_weight", 1.0), "scale_prior_weight", allow_zero=True)
    return cfg


class ProteinDesignModule(_BaseModule):
    """Protein-only subclass preserving shared inference and regularizers."""

    def __init__(self, *args, protein_options=None, **kwargs):
        cfg = validate_options(protein_options)
        bound = inspect.signature(_BaseModule.__init__).bind(self, *args, **kwargs)
        # Omitted likelihood is explicitly protein normal, never the RNA default.
        if bound.arguments.get("dis_to_use", "normal") != "normal":
            raise ValueError("ProteinDesignModule accepts only base dis_to_use='normal'; RNA is out of scope")
        bound.arguments["dis_to_use"] = "normal"
        super().__init__(*bound.args[1:], **bound.kwargs)
        self.protein_options = cfg
        if cfg["mode"] == "weighted_mse":
            if len(cfg["feature_weights"]) != self.n_input:
                raise ValueError("feature_weights length must equal n_input")
            self.register_buffer("protein_feature_weights", torch.tensor(cfg["feature_weights"], dtype=torch.float64))
        if cfg["mode"] == "gaussian_bounded":
            # .5 + 1.5 * sigmoid(log(.5)) = 1 at initialization.
            self.protein_scale_logit = nn.Parameter(torch.full((self.n_input,), math.log(0.5)))

    def relative_feature_scale(self):
        """Bounded relative SD in [.5,2]; defined only for gaussian_bounded."""
        if self.protein_options["mode"] != "gaussian_bounded":
            raise ValueError("relative_feature_scale is only defined for gaussian_bounded")
        return 0.5 + 1.5 * torch.sigmoid(self.protein_scale_logit)

    def _generic_generative(self, z_all, library, batch_index):
        generated = super()._generic_generative(z_all, library, batch_index)
        cfg = self.protein_options
        if cfg["mode"] == "legacy_mse":
            return generated
        if cfg["decoder_output"] == "softplus":
            generated["px_rate"] = F.softplus(generated["px_rate"])
        mean = generated["px_rate"]
        multiplier = cfg["feature_scale_multiplier"]
        if cfg["mode"] == "student_fixed":
            generated["px_scale"] = mean.new_full((self.n_input,), multiplier * cfg["scale"])
            generated["px_r"] = mean.new_full((self.n_input,), cfg["student_t_df"])
        elif cfg["mode"] == "gaussian_bounded":
            generated["px_scale"] = self.relative_feature_scale() * (multiplier / math.sqrt(2.0))
        elif cfg["mode"] == "laplace_fixed":
            generated["px_scale"] = mean.new_full((self.n_input,), multiplier * cfg["laplace_b"])
        elif cfg["mode"] == "contaminated_gaussian":
            generated["px_scale"] = mean.new_full((self.n_input,), multiplier / math.sqrt(2.0))
        return generated

    def reconstruction_loss(self, x, px_rate, px_r, px_dropout, dis_to_use="normal", px_scale=None):
        cfg = self.protein_options
        mode = cfg["mode"]
        if dis_to_use != "normal":
            raise ValueError("Protein reconstruction must use the base normal branch")
        if mode == "legacy_mse":
            return _BaseModule.reconstruction_loss(x, px_rate, px_r, px_dropout, "normal", px_scale=px_scale)
        if cfg["decoder_output"] == "softplus" and torch.any(x < 0):
            raise ValueError("softplus protein experiment requires nonnegative reconstruction targets")
        if x.shape != px_rate.shape:
            raise ValueError("Protein targets and decoder mean must have the same shape")
        residual = x - px_rate
        multiplier = cfg["feature_scale_multiplier"]
        if mode == "mse":
            per_feature = (residual / multiplier).square()
        elif mode == "weighted_mse":
            per_feature = residual.square() * self.protein_feature_weights.to(dtype=residual.dtype)
        elif mode == "pseudo_huber":
            residual = residual / multiplier
            delta = residual.new_tensor(cfg["delta"])
            # Rationalized form avoids catastrophic cancellation near zero.
            per_feature = 2.0 * delta * residual * (residual / (torch.hypot(residual, delta) + delta))
        elif mode == "student_fixed":
            scale = multiplier * cfg["scale"]
            per_feature = -StudentT(cfg["student_t_df"], loc=px_rate, scale=scale).log_prob(x)
        elif mode == "laplace_fixed":
            scale = multiplier * cfg["laplace_b"]
            per_feature = residual.abs() / scale + math.log(2.0 * scale)
        elif mode == "contaminated_gaussian":
            scale = multiplier / math.sqrt(2.0)
            broad = scale * cfg["broad_factor"]
            probability = cfg["contamination_prob"]
            normal_constant = 0.5 * math.log(2.0 * math.pi)
            lp_base = -0.5 * (residual / scale).square() - math.log(scale) - normal_constant
            lp_broad = -0.5 * (residual / broad).square() - math.log(broad) - normal_constant
            per_feature = -torch.logaddexp(lp_base + math.log1p(-probability), lp_broad + math.log(probability))
        elif mode == "gaussian_bounded":
            relative = self.relative_feature_scale()
            scale = relative * (multiplier / math.sqrt(2.0))
            per_feature = 0.5 * (residual / scale).square() + scale.log() + 0.5 * math.log(2.0 * math.pi)
            # MAP-style anchor, summed over markers and charged once per cell.
            # This is a penalized reconstruction objective, not pure NLL.
            per_feature = per_feature + cfg["scale_prior_weight"] * relative.log().square()
        else:  # validate_options makes this unreachable without object corruption.
            raise RuntimeError(f"Unrecognized resolved mode: {mode}")
        return per_feature.sum(dim=-1)


def install_module(options=None):
    """Install the constructor in THIS process only; return its predecessor.

    Intended for a dedicated protein worker before constructing NicheEnergy. It does
    not edit source files and rejects RNA likelihoods if that worker attempts
    them. Restore via ``nicheenergy.model.nicheenergy.NicheEnergyModule = returned_constructor``.
    Record resolved ``module.protein_options`` beside every checkpoint: the
    inherited wrapper's init_params alone do not describe the new likelihood.
    """
    resolved = validate_options(options)
    model_module = importlib.import_module("nicheenergy.model.nicheenergy")
    expected = _BASE_PACKAGE / "model/nicheenergy.py"
    if Path(model_module.__file__).resolve() != expected.resolve():
        raise ImportError("Refusing to install into a different NicheEnergy package")
    predecessor = model_module.NicheEnergyModule
    model_module.NicheEnergyModule = functools.partial(ProteinDesignModule, protein_options=resolved)
    return predecessor
