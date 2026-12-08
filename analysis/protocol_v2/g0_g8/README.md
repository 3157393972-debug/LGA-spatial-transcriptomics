# Table 1: Protocol v2 factorial experiments

## Source data

The archived factorial output contains 2,430 rotation-level records for nine
experimental configurations (27 pair–seed groups, ten rotations per group).
The source directory is `source_data/primary/uncentered_procrustes/`.

- `G0_G8_factorial_long.csv`: complete factorial output generated on
  5 December 2026 in the original Protocol v2 environment (NumPy 2.2.6).
  SHA-256: `87a3c21cf6e37d66a49a286ac3f52fbf160d858282e52c7c29b540f0f1df2ffe`.
- `G3_G4_rotation_level.csv`: exact 540-row subset for the uncentered
  Procrustes configurations (G3, Auto; G4, Oracle).
- `G0_G8_factorial_from_frozen.csv`: donor-level summary statistics.
- `G3_vs_G5_G4_vs_G6_donor_paired_ci.csv`: donor-level paired contrasts
  between uncentered and centered Procrustes.
- `REMOTE_DOWNLOAD_PROVENANCE.json` and `G0_G8_factorial_meta.json`:
  archived output and producer fingerprints.
- `asset_index_sha256.csv`: identities of the 27 frozen pair–seed inputs,
  perturbations and evaluation masks.

## Execution

The original producer is `compute_g0_g8_remote_frozen.py`, with the matching
configuration `config/primary_protocol_v2.yaml` and evaluator
`src/evaluate.py`. The configuration loader is `src/protocol.py`.

The producer uses the original Protocol v2 directory layout, rooted at
`/root/autodl-tmp/lga_protocol_v2`, with `code/src/`,
`code/config/primary_protocol_v2.yaml`, `full/` (27 pair–seed folders),
and `posthoc_out/primary_v2_rotation_level.csv`. Set the path constants
at the top of the producer for another environment. The original
configuration and evaluator SHA-256 fingerprints are recorded in the metadata.

Execution from frozen representations requires the archived embeddings,
rotation matrices and masks identified in the asset index. These large
arrays are stored separately from Git. The asset index identifies their expected hashes; it does not establish public availability. NumPy/LAPACK implementations may
select different orthogonal completions for rank-deficient centroid fits.

## Numerical verification

From the repository root:

```bash
python scripts/verify_uncentered_g3_g4.py
```

The verifier checks archived file hashes, the exact G3/G4 subset, the
rotation grid, protocol flags, asset-index identities, donor-level
statistics for all nine arms, and both paired contrasts. It reaggregates
archived numerical records without executing the embedding-level evaluation.
