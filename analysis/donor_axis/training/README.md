# Union-kNN paired dual-arm rerun

This package corrects two source-code mismatches found in the supplied dual-arm results:

1. `build_spatial_weighted_graph` now computes expression similarity once for every unordered pair admitted by **either** directed spatial kNN relation. The supplied package used the old index-dependent `i < j` filter on directed edges.
2. `compute_lt` now scores the same fixed target spots whose anatomical classes occur in both sections. The supplied package saved this mask but recomputed an outcome-dependent class set from each arm's transferred labels.

All other source code was copied from the supplied `self_contained_baseline.py`. `lt_zca_only` is retained as a separate ablation stage for the Fig. 4 decomposition. Both alignment arms use the same trained embeddings, ten rotations and fixed target mask for each pair–seed record.

## Run on the GPU server

Use the same twelve H5AD inputs as the union-kNN stage-D run. The launch script checks all twelve sizes and SHA-256 values against `paper1_input_manifest.json`, runs a single pair–seed smoke fit, then runs the full 9 pairs × 3 seeds × 10 rotations in a new output directory:

```bash
export LGA_DATA_DIR=/root/autodl-tmp/j
export LGA_OUTPUT_ROOT=/root/autodl-tmp/dualarm_union_fixed_20261130
bash RUN_ON_GPU.sh
```

The output archive is `${LGA_OUTPUT_ROOT}.tar.gz`. Upload that archive for manuscript updates. Its `full/records.json` contains the new main and ablation values, and `full/latent/` has 27 pair–seed NPZ archives.

The original dual-arm values must remain audit records. They were produced with the old graph rule and an evaluation function that ignored its stored fixed mask. The present package passed syntax and isolated graph/scoring tests locally. Training and numerical output verification must run in the original GPU environment.
