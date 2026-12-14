# CellCharter Full-Cohort CRC CODEX Configuration

Configuration used across seeds 0–9 on the full 35-patient, 140-core CRC CODEX cohort (253,819 cells, 56 protein markers).

## Preprocessing and TRVAE Training

- Starting from `arcsinh(raw / 5)` intensities, each protein marker is standardized independently within each tissue core (`scanpy.pp.scale`, zero-centered, unit sample SD, no clipping). No cell-type or niche annotations are passed to the model.
- Protein representation learning uses CellCharter's official continuous `TRVAE` (`cellcharter==0.3.5`, `scArches==0.5.9`) with linear output and MSE reconstruction (`condition_key='dataset'`, single `CRC_CODEX` condition, `use_mmd=False`, `hidden_layer_sizes=[128, 128]`, `latent_dim=10`, `dr_rate=0.05`, `use_ln=True`, `use_bn=False`, `beta=1`).
- Optimization runs for up to 400 epochs (`batch_size=128`, `lr=1e-3`, `eps=1e-2`, `weight_decay=0.04`, 90/10 train/validation split, KL warmup over 200 epochs, early stopping on `val_unweighted_loss` with `patience=5` and `reload_best=True`).

## Spatial Neighborhood Aggregation

- Within each tissue core independently, a Delaunay spatial graph is constructed via `squidpy==1.6.5` (`_build_connectivity`, `delaunay=True`, no cross-core edges), pruning edges above the 99th percentile of positive edge lengths across all cores.
- Multi-hop neighborhood features are aggregated per core via CellCharter `_aggregate_neighbors` with `nhood_layers=[0, 1, 2, 3]` and `aggregations=['mean']`, yielding the 40-dimensional CellCharter representation (`embedding.npy`).

## Execution

From `@WORKSPACE@`:

```bash
@ENV_ROOT@/cellcharter/bin/python scripts/benchmark_na_retrain_20261014/cellcharter/run.py --phase train --gpu 0 --seed 0
```
