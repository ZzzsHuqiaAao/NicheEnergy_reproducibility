"""One existing auxiliary head, a new fixed target; no new generative structure.

The forward, sampling, probability decoder, KL, Dirichlet and auxiliary-loss
operations are inherited unchanged. Old targets and weight-zero cases dispatch
to the exact previous constructors. Only target validation and head output size
are extended. RNA likelihoods remain rejected by ProteinDesignModule.
"""
from __future__ import annotations

import functools
import importlib
import math
from numbers import Real
from pathlib import Path

import torch
from torch import nn
from .protein_module import ProteinDesignModule, install_module, _BASE_PACKAGE
from .refinement_module import (
    ProteinRefinementModule, install_refinement_module as _old_install,
    validate_refinement_options as _old_validate, _validate_fixed_target,
)


def validate_options(options):
    if not isinstance(options, dict) or options.get('target_kind') != 'twohop_protein':
        return _old_validate(options)
    unknown = set(options) - {'weight', 'target_kind', 'head_kind', 'hidden_dim', 'normalization'}
    if unknown:
        raise ValueError(f'Unknown twohop fields: {sorted(unknown)}')
    weight = options.get('weight', 0.)
    if isinstance(weight, bool) or not isinstance(weight, Real) or not math.isfinite(weight) or weight < 0:
        raise ValueError('weight must be finite and nonnegative')
    if options.get('head_kind', 'mlp') != 'mlp' or options.get('hidden_dim', 128) != 128:
        raise ValueError('This paired experiment fixes the existing MLP128 head')
    if options.get('normalization', 'trainer_global_rms') != 'trainer_global_rms':
        raise ValueError('twohop_protein needs fixed global RMS, not PC whitening')
    return dict(weight=float(weight), target_kind='twohop_protein', head_kind='mlp',
                hidden_dim=128, normalization='trainer_global_rms')


def _head(n_spatial, target_dim):
    return nn.Sequential(nn.Linear(n_spatial, 128), nn.ReLU(), nn.Linear(128, target_dim))


class ProteinTwohopModule(ProteinRefinementModule):
    def __init__(self, *args, protein_options=None, context_options=None,
                 fixed_target=None, fixed_target_mask=None, **kwargs):
        context = validate_options(context_options)
        if context['target_kind'] != 'twohop_protein':
            raise ValueError('Use the unchanged legacy constructor for legacy targets')
        # Bypass only the old target-kind validator. All model construction is original.
        ProteinDesignModule.__init__(self, *args, protein_options=protein_options, **kwargs)
        self.context_options = context
        self.refinement_options = dict(context)
        if context['weight'] == 0:
            self.refinement_options.update(target_dim=None, loss_scale=0., fixed_targets=False)
            return
        target, mask = _validate_fixed_target(fixed_target, fixed_target_mask)
        self.register_buffer('_refinement_fixed_target', target, persistent=False)
        self.register_buffer('_refinement_fixed_mask', mask, persistent=False)
        target_dim = target.shape[1]
        # Match the RNG consumed by the existing z-mean/variance head (2*s dims).
        # The temporary reference head is not retained or trained. This avoids
        # target dimensionality changing the stochastic latent-sampling stream.
        with torch.random.fork_rng(devices=[]):
            _head(self.n_spatial, 2 * self.n_spatial)
            reference_after = torch.get_rng_state().clone()
        self.protein_context_head = _head(self.n_spatial, target_dim)
        torch.set_rng_state(reference_after)
        self.refinement_options.update(
            target_dim=int(target_dim), loss_reference_dim=int(self.n_input),
            loss_scale=float(self.n_input / target_dim), fixed_targets=True,
            fixed_target_n_cells=int(target.shape[0]), fixed_target_n_valid=int(mask.sum()),
            targets_persistent_in_checkpoint=False, single_auxiliary_head=True,
            rng_consumption_reference_target_dim=2 * self.n_spatial,
        )


def install_twohop_module(protein_options=None, context_options=None, *,
                          fixed_target=None, fixed_target_mask=None):
    options = validate_options(context_options)
    if options['target_kind'] != 'twohop_protein':
        return _old_install(protein_options, context_options, fixed_target=fixed_target,
                            fixed_target_mask=fixed_target_mask)
    if options['weight'] == 0:
        return install_module(protein_options)
    _validate_fixed_target(fixed_target, fixed_target_mask)
    model = importlib.import_module('nicheenergy.model.nicheenergy')
    if Path(model.__file__).resolve() != _BASE_PACKAGE / 'model/nicheenergy.py':
        raise ImportError('Refusing a mixed snapshot model')
    predecessor = model.NicheEnergyModule
    model.NicheEnergyModule = functools.partial(
        ProteinTwohopModule, protein_options=protein_options, context_options=options,
        fixed_target=fixed_target, fixed_target_mask=fixed_target_mask)
    return predecessor
