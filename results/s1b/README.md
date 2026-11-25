# S1B group-count analysis records

- `code_versions.json` — archived frozen training configuration and the
  SHA-256 hashes recorded for the paired-training entry script, its baseline
  reference, and the shared rotation module. The `n_rotations: 10` recorded here
  is the archived S1B configuration; it must not be conflated with the
  `N_ROTATIONS = 3` unified-protocol Table 1 replay in `results/table1/gs_replay/`.
- `donor1_unified.json` — archived donor-1 paired unified summary records.
- `latent_sha256.json` records the nine original donor-1 paired NPZ hashes
  (`donor1_151507_to_151508`, `151508_to_151509`, `151509_to_151510`,
  seeds 42/123/456). The archived binaries are not in this public commit.
  `scripts/export_s1b_latents.py` documents and launches a new export from the
  D1 input H5AD files using hash-checked archived training source under
  `src/historical/paired_entry/`. A new training run need not reproduce the
  original NPZ SHA-256 values across environments.

The latent dump entry was located by hash alignment to `script_sha256` in the
archived version record. This confirms the recorded entry version; it is not a
claim that later unarchived modifications are reproduced. The S1B numerical
comparison is recomputed from locally generated or separately available embeddings by
`scripts/recompute_s1b_numeric.py`.
