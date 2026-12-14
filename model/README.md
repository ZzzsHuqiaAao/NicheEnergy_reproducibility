# Models and Training

The [benchmarking/](benchmarking/) directory provides data preparation scripts, training runners, dataset configurations, comparator dispatchers, and environment specifications.

`crc.py` implements the full-cohort three-stage CRC CODEX protein training procedure (joint initialization, fixed-intrinsic refinement, and two-hop aligned context integration) using the public `nicheenergy` package. `crc_targets.py` constructs within-core multi-hop expression targets, and `crc_assets.py` verifies target checksums and observation ordering.
