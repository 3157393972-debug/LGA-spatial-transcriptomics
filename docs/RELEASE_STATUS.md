# Release status — 8 December 2026

This release contains the manuscript-matched numerical sources, frozen v3 source tree, and current Fig. 6 records.

## Table 1: factorial alignment experiments

The original Protocol v2 factorial output from 5 December 2026 is archived in `source_data/primary/uncentered_procrustes/` (2,430 records, 27 pair–seed groups, ten rotations, nine arms). The G3/G4 file contains 540 verbatim rows. Reaggregation reproduces the nine mean LT values, donor-level SDs and t intervals. Mean LT is 0.5382 for G3 and 0.5875 for G4. Uncentered-minus-centered donor-level contrasts are +0.0028 (95% CI −0.0632 to 0.0689) for Auto and +0.0111 (−0.0480 to 0.0702) for Oracle.

The original execution entry point, frozen configuration and evaluator are in `analysis/protocol_v2/g0_g8/`; the source directory includes the 27-group asset index and the original output hashes. `python scripts/verify_uncentered_g3_g4.py` verifies record integrity, protocol identity and numerical summaries. Embedding-level execution requires the separately archived frozen representations, rotation matrices and masks; verification of the released records does not establish public availability of those arrays or constitute an end-to-end rerun.

## Frozen source and Table 2

- `analysis/protocol_v3/` is the 25-file source tree from `66b89287097753375243305d4675862d938049b1`. Its config SHA-256 is `7a127271dfe6844de410c87e33a65b02b1fe04ebc7777bf0ceba9bc31c1aa934`; the archived batch manifest reports the same commit and config for 54 paired runs, 36 independent fits, and 405 records (162 + 243).
- The current 567-row Table 2 also includes 189 shared-HVG records. Its supplemental config, SHA-256 `a686e779e07f2c6bebe7ac5531ddd3110b07990b985ed27f9d2d3f0735688499`, and producer/verification scripts are in `analysis/protocol_v3/ga/`. The other 378 rows use the original v3 training config; all 567 use v3 postprocessing. The supplemental scripts preserve their original AutoDL paths and require path configuration on a different host.
- `source_data/Three_group_source_data.csv` contains the 567 authoritative full-precision rows. Reaggregation reproduces the displayed Table 2A means and sample SD. The archived acceptance report records 27 successful G-A runs and zero differences for the 162 baseline records.
- The external frozen-latents archive has SHA-256 `72708864c20a873bcc48b8af0ae24947090b1c24e041446fa5d3a2073f3585ef`. Independent verification resolved all 567 `latent_sha256` values. The archive contains **315 NPZ paths with 147 distinct file hashes**, rather than 147 NPZ paths; all 315 passed ZIP CRC. These large binary inputs are not committed to Git.

## Figure 6

`results/figure6/current/` contains 12 paired records, 111 seed/rotation rows, the two original JSON result files, and the generation and verification code. Independently reaggregated Original/Rotated/Auto/Oracle means round to the current manuscript values for PCA, random projection, GCN-AE, and VAE. GCN-AE's entry point uses `union_graph.py`; its source hashes and graph tests pass. PCA has 10 rotations from one deterministic fit per pair; each other representation has three seeds and three rotations per pair. `results/figure6/` files outside `current/` are historical comparators.

## Input records

- The eight archived D1/D2 H5AD inputs, distributed separately, match `data/paper1_input_manifest.json` by SHA-256 and size (8/8). The archive SHA-256 is `580772319d0ec9ea9705a1ac4a46762846338fa4e3886adc6a3544f22dbc7b644`. `repro/h5ad/dlpfc_d1d2/run_public_reproduction.sh` is the public-SCE reconstruction and fieldwise comparison entry point.
