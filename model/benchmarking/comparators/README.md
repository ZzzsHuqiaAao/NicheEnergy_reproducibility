# Comparator Drivers

By default, the baseline notebooks in [benchmarking/](../../../benchmarking/) display the [recorded seed coverage](../../../module/metrics/source_data/seed_coverage.csv) and Figure 2 summary scores. Setting `RUN_TRAINING = True` dispatches training in each method's dedicated environment under `NICHEENERGY_ENV_ROOT`.

| Dataset | Example notebook training routes |
|---|---|
| STG | Harmony and scVI (`scvi_harmony.ipynb`), NSF (`nsf.ipynb`), SIMVI (`simvi_baseline_stg.ipynb`) |
| CRC | CellCharter (`CellCharter.ipynb`), DECIPHER (`DECIPHER.ipynb`), GraphST (`GraphST.ipynb`), SpiceMix (`spicemix/spicemix_crc.ipynb`), STARLING (`STARLING.ipynb`), STAGATE and STAGATE+Harmony (`Stagate_harmony.ipynb`) |

Additional dataset routes archived under `historical_sources/` can be listed via:

```bash
python -m model.benchmarking.comparators.dispatch --list
```

`materialize.py` stages the archived comparator scripts into an external working directory and verifies their SHA256 checksums against `source_manifest.json`. SIMVI and NSF components retain their original licenses (see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)).

For CellCharter on CRC CODEX, `fetch_cellcharter_assets.py` downloads and verifies the five pinned PyPI wheels (`cellcharter==0.3.5`, `scArches==0.5.9`, `scHPL==1.0.5`, `newick==1.9.0`, `squidpy==1.6.5`):

```bash
python -m model.benchmarking.comparators.fetch_cellcharter_assets --workspace /path/to/workspace
```

Set `NICHEENERGY_GPU` to choose the target GPU index (default `0`).
