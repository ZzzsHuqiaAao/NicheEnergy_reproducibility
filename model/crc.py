"""Three-stage full-cohort protein training procedure: initialization, fixed-z refinement, and aligned context integration.

Fixed expression targets are loaded from checksum-verified derived arrays, and centered
orthogonal Procrustes alignments are computed per seed without biological labels.
"""
from __future__ import annotations
import importlib
from pathlib import Path
import time
from model.benchmarking.common import names_sha, record, write


def train_crc(data, config, seed, destination, smoke_epochs=None, *, frozen_targets, rebuild_targets=False):
    import numpy as np
    import scipy.sparse as sp
    import scvi
    import sklearn
    import torch
    from pytorch_lightning.utilities.seed import seed_everything
    from nicheenergy import NicheEnergy
    from module import aligned_skip
    from module.protein_module import install_module
    from module.twohop_module import install_twohop_module
    from .crc_targets import core_blocked_graphs, make_target
    from .crc_assets import validate_targets, compare_rebuilt
    import shutil

    if data.shape != (config['n_obs'], config['n_vars']):
        raise ValueError('CRC recipe requires the fixed full cohort of 253,819 cells and 56 markers')
    if names_sha(data.obs_names) != config['input_obs_sha256']:
        raise ValueError('CRC observation identity/order differs from canonical input')
    if sklearn.__version__ != '1.7.2':
        raise RuntimeError('CRC target PCA requires scikit-learn==1.7.2; use the documented environment')
    destination = Path(destination)
    targets_dir = destination / 'targets'
    targets_dir.mkdir()
    if {'niche', 'cell_type'} & set(data.obs.columns):
        raise ValueError('Remove biological scoring labels from training observations')
    core = data.obs['patient_spot'].astype(str).to_numpy()
    frozen = validate_targets(frozen_targets, names_sha(data.obs_names))
    if rebuild_targets:
        x = np.asarray(data.X.toarray() if sp.issparse(data.X) else data.X, dtype=np.float32)
        geometry, _, graph_info = core_blocked_graphs(data.obsm['spatial'], core, k=3)
        geometry = geometry.astype(np.float32).tocsr()
        auxiliary, pca1, info1 = make_target(x, geometry, hops=1)
        target2, pca2, info2 = make_target(x, geometry, hops=2)
        raw = np.array(target2[:, :20], dtype=np.float32, order='C', copy=True)
        raw /= np.float32(aligned_skip.global_rms(raw))
        rebuilt = {'auxiliary.npy': auxiliary, 'raw_twohop.npy': raw}
        report = compare_rebuilt(rebuilt, frozen)
        write(targets_dir / 'regeneration_comparison.json', report)
        if not report['exact']:
            raise ValueError('Regenerated CRC targets differ from the adopted frozen targets; exact replay stopped. See regeneration_comparison.json.')
        sp.save_npz(targets_dir / 'normalized_adjacency.npz', geometry)
        np.savez_compressed(targets_dir / 'pca.npz', onehop_components=pca1.components_,
            onehop_mean=pca1.mean_, twohop_components=pca2.components_, twohop_mean=pca2.mean_)
        write(targets_dir / 'construction.json', dict(labels_used=False, graph=graph_info,
              onehop=info1, twohop=info2, package_version_sklearn=sklearn.__version__))
    auxiliary, raw = frozen['auxiliary.npy'], frozen['raw_twohop.npy']
    for filename in frozen:
        shutil.copy2(Path(frozen_targets) / filename, targets_dir / filename)
    write(targets_dir / 'input_receipt.json', dict(mode='frozen_derived_targets_exact_replay',
          regeneration_requested=rebuild_targets, labels_used=False, obs_order_sha256=names_sha(data.obs_names),
          outputs=[record(targets_dir / filename, relative_to=targets_dir) for filename in frozen]))
    NicheEnergy.setup_anndata(data, batch_key='batch', is_count_data=False)
    graph = NicheEnergy.extract_edge_index_and_distance(data, **config['graph'])
    if not np.all(core[graph[0][0].numpy()] == core[graph[0][1].numpy()]):
        raise ValueError('DACA graph crossed tissue cores')
    np.savez_compressed(destination / 'graph.npz', edge_index=graph[0].numpy(), distance=graph[1].numpy())
    model_module = importlib.import_module('nicheenergy.model.nicheenergy')
    original_factory = model_module.NicheEnergyModule
    parent = None
    parent_state = None
    parent_z = None
    parent_s = None
    try:
        for index, stage in enumerate(config['stages']):
            current = destination / stage['name']
            current.mkdir()
            stage_seed = seed if index == 0 else 0
            scvi.settings.seed = 0
            seed_everything(stage_seed)
            if index == 0:
                install_module(stage['protein_options'])
            else:
                install_twohop_module(stage['protein_options'], stage['auxiliary_options'],
                    fixed_target=torch.from_numpy(auxiliary), fixed_target_mask=torch.ones(data.n_obs, dtype=torch.bool))
            kwargs = dict(config['model'], **stage['model'])
            model = NicheEnergy(data, dis_to_use='normal', **kwargs)
            if parent_state is not None:
                missing, unexpected = model.module.load_state_dict(parent_state, strict=False)
                if unexpected or any(not k.startswith(('protein_context_head.', 'protein_refinement_head.')) for k in missing):
                    raise ValueError(f'Unexpected checkpoint transition: {missing}, {unexpected}')
            if stage['freeze_intrinsic']:
                for name, parameter in model.module.named_parameters():
                    if name.startswith(('base_encoder.', 'l_encoder.', 'classifier_z.')):
                        parameter.requires_grad_(False)
                model.module.use_z_adversarial = False
            expected_s = None
            if stage['decoder_only']:
                fitted = aligned_skip.fit_centered_alignment(raw, parent_s)
                assets = current / 'alignment'
                assets.mkdir()
                for key in ['aligned', 'candidate_total', 'rotation', 'singular_values', 'target_mean', 'parent_mean']:
                    np.save(assets / f'{key}.npy', fitted[key], allow_pickle=False)
                target_record = record(assets / 'aligned.npy', relative_to=assets)
                target_record['array_sha256'] = aligned_skip.canonical_array_sha256(fitted['aligned'])
                alignment = dict(status='PASS_FROZEN_ALIGNED_CONTEXT_ASSET_V1', n_obs=data.n_obs, dimension=20,
                    parent_seed=seed, obs_order_sha256=names_sha(data.obs_names), aligned_target=target_record,
                    target_construction_labels_used=False, procrustes_labels_used=False,
                    rms_preserving_factor=fitted['rms_preserving_factor'],
                    equal_rms_scale=fitted['equal_rms_scale'])
                receipt_path = assets / 'receipt.json'
                write(receipt_path, alignment)
                aligned_skip.attach(model.module, asset_receipt_path=receipt_path,
                    asset_receipt_sha256=record(receipt_path)['sha256'], role=aligned_skip.CANDIDATE_ROLE,
                    expected_parent_seed=seed, expected_obs_order_sha256=names_sha(data.obs_names))
                write(current / 'freeze.json', aligned_skip.freeze_decoder_only(model.module))
                expected_s = fitted['candidate_total']
            model.module.dirichlet_encoder_detach = False
            model.module.dirichlet_energy_recompute = False
            if not model.module.dirichlet_detach_z:
                raise ValueError('Dirichlet edge weights must detach intrinsic states')
            training = dict(stage['training'])
            if smoke_epochs:
                training['max_epochs'] = min(training['max_epochs'], smoke_epochs)
            start = time.monotonic()
            losses, validation = model.train(graph, use_gpu=True, **training)
            torch.cuda.synchronize()
            z = np.asarray(model.get_latent_representation(graph, representation_kind='intrinsic', give_mean=True), dtype=np.float32)
            s = np.asarray(model.get_latent_representation(graph, representation_kind='interaction', give_mean=True), dtype=np.float32)
            if any(v.shape != (data.n_obs, 20) or not np.isfinite(v).all() for v in (z, s)):
                raise ValueError('Invalid CRC representation')
            if stage['freeze_intrinsic'] and not np.array_equal(z, parent_z):
                raise ValueError('Intrinsic representation changed after being frozen')
            if expected_s is not None and np.max(np.abs(s - expected_s)) > 2e-6:
                raise ValueError('Native context integration differs from independently constructed target')
            state = {key: value.detach().cpu().clone() for key, value in model.module.state_dict().items()}
            if stage['decoder_only'] and any(not torch.equal(value, state[key]) for key, value in parent_state.items() if not key.startswith('normal_decoder.')):
                raise ValueError('A nondecoder parameter changed during decoder-only adaptation')
            for name, value in [('z', z), ('s', s)]:
                np.save(current / f'{name}.npy', value, allow_pickle=False)
            torch.save(dict(state_dict=state, model_kwargs=kwargs, protein_options=stage['protein_options']), current / 'checkpoint.pt')
            np.savez_compressed(current / 'losses.npz', train=np.asarray(losses, dtype=float), validation=np.asarray([float(v) for v in validation]))
            write(current / 'stage.json', dict(stage=stage, actual_training=training, stage_seed=stage_seed,
                  frozen_split_seed=0, elapsed_seconds=time.monotonic() - start, smoke_only=bool(smoke_epochs)))
            parent, parent_state, parent_z, parent_s = current, state, z, s
            del model
            torch.cuda.empty_cache()
    finally:
        model_module.NicheEnergyModule = original_factory
    for name, values in [('z', parent_z), ('s', parent_s)]:
        np.save(destination / f'{name}.npy', values, allow_pickle=False)
    write(destination / 'model_assets.json', dict(checkpoint=str((parent / 'checkpoint.pt').relative_to(destination)),
          alignment=str((parent / 'alignment/receipt.json').relative_to(destination)),
          note='The alignment buffer is intentionally nonpersistent; retain alignment with checkpoint to restore native s.',
          stages=[s['name'] for s in config['stages']], stage_epochs=[min(s['epochs'], smoke_epochs) if smoke_epochs else s['epochs'] for s in config['stages']]))
