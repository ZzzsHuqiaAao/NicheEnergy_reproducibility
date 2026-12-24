# Figure 2 Benchmark Scores

[seed_coverage.csv](source_data/seed_coverage.csv) and [valid_run_counts.csv](source_data/valid_run_counts.csv) record the valid technical runs across all 13 methods and 5 benchmark datasets (human MERFISH MTG, human MERFISH STG, mouse whole-brain MERFISH, human lymph node CosMx, and human CRC CODEX). NicheEnergy includes all 10 runs (seeds 0–9) on every dataset.

| Status in [benchmark_seed_status.csv](source_data/benchmark_seed_status.csv) | Slots | Description |
|---|---:|---|
| `VALID_ADOPTED` | 458 | Valid runs included in Figure 2 means and SEMs |
| `TRAINING_FAILED` | 24 | Failed optimization runs (not imputed) |
| `NOT_IN_ADOPTED_RUN_SET` | 128 | Seed slots outside the reported set, excluded from means and SEMs |

## Verify recorded scores

Run from the repository root:

```bash
python -c 'from module.metrics.score import verify_components; print(verify_components().to_string(index=False))'
python -m module.plotting.summarize --output ../summary
```

The first command verifies all 3,792 raw metric components against the 1,264 per-run axis scores; the second verifies all 458 valid run records, denominators, and 232 displayed summary bars in `Fig02_benchmark_complete_roster.csv`.

## Score new representations

The [benchmark metric notebooks](../../benchmark_metrics/) display the recorded scores by default. To score newly trained representations, create the CPU scoring environment (`scib-metrics==0.5.6`) via [install_cpu_environment.sh](install_cpu_environment.sh), set `NICHEENERGY_METRIC_PYTHON` to its Python executable, and set `RUN_SCORING=True`.

- **Cell-type preservation (`CT`)**: mean of `NMI`, `ARI`, and scaled `ASW` on `z` (for disentangled methods) or the unified embedding.
- **Niche preservation (`Niche`)**: mean of `NMI`, `ARI`, and scaled `ASW` on `s` (for disentangled methods) or the unified embedding.
- **Batch correction (`Batch`)**: mean of `BRAS`, `kBET`, and graph connectivity on `z` or the unified embedding (omitted for single-section CosMx).
- **Total**: equal-weight mean of within-dataset min–max normalized axis means across methods.
