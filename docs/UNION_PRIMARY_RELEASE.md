> Historical analysis record. Figure/table numbers and defaults below refer to an earlier manuscript protocol. For the revised manuscript use [Results index](RESULTS_INDEX.md), [Protocol boundaries](PROTOCOL_BOUNDARIES.md), and [Release status](RELEASE_STATUS.md).

# Union-kNN graph rerun and intermediate outputs

The revised manuscript uses a symmetric union of spatial 10-nearest-neighbor relationships for all graph-dependent primary analyses. For an unordered pair, either directed kNN relationship is sufficient to retain the edge. This page documents the Stage D graph rerun that supplied frozen embeddings and separately run comparisons. The final paired centered-Procrustes primary scores and their fixed target population are mapped in [Procrustes default release](PROCRUSTES_DEFAULT_RELEASE.md). The index-dependent graph is retained only for the matched sensitivity control reported in the response to the editor. Equal-distance kNN ties are resolved using stable spot identifiers in the permutation check.

## Fixed inputs and executable analysis

`analysis/union_primary/` contains the complete Stage D runner, frozen input SHA-256 manifest, source patcher, tests, and the exact staged source files used on the GPU server. It validates 12 DLPFC and two mouse H5AD input hashes before training. The three rebuilt H5AD conversion procedures and public input guidance are in `repro/h5ad/` and `docs/REPRODUCING_RESULTS.md`.

Run the complete graph-dependent batch with the archived-input H5AD files in `DATA_DIR` and mouse inputs in `MOUSE_DIR`:

```bash
DATA_DIR=/path/to/dlpfc MOUSE_DIR=/path/to/mouse \
OUTPUT_ROOT=/path/to/new_empty_output \
  bash analysis/union_primary/RUN_STAGE_D_UNION.sh
```

The verified output archive is `union_primary_stage_d_out_20261128.tar.gz`, SHA-256 `10edf48c16e3081aa33f59a85e9e2dfe2a8219e292b8d1ba1d8988e37a2870ba`. It contains a per-file `SHA256SUMS.txt`, the nine Donor 1 NPZ files used for Fig. S1B, nine Donor 2 NPZ files used for Table S7, and intermediate fitted embeddings. Those large binaries are supplied as a separate results archive rather than committed to Git. The documented export is `analysis/union_primary/verified_stage/src/archive_original/unified_experiment_d1_latent.py`; the D2 counterpart was derived from it for Table S7.

## Stage D output map

The earlier paired ZCA-assisted and stage-specific-scoring outputs below supplied intermediate evidence. The final centered-Procrustes paired scores are in `results/donor_axis/`; do not use the Stage D aligned scores for the current Figures 2–4, Table 1 GraphSAGE LGA rows, Fig. S1B, Table S7, or mouse Table S6.

| Reported results | Committed records | Generation or reanalysis |
| --- | --- | --- |
| Earlier paired ZCA-assisted graph rerun | `results/union_primary/paired/donor*_unified.json` | `analysis/union_primary/verified_stage/src/archive_original/unified_experiment.py` |
| Earlier ZCA-assisted Fig. S1B analysis | `results/union_primary/s1b_group_count_relative.json` | `analysis/union_primary/verified_stage/scripts/recompute_s1b_numeric.py` on nine Donor 1 NPZ files |
| Earlier ZCA-assisted Table S7 analysis | `results/union_primary/s7_union_six_completions.json` | `analysis/union_primary/recompute_s7_from_latents.py` on six verified NPZ files |
| Table S5 | `results/union_primary/union_spatial_prior_sensitivity.json` | `analysis/union_primary/recompute_spatial_priors.py` on two verified seed-42 NPZ files |
| Fig. S1A | `results/union_primary/union_s1a_threshold.json` | `analysis/union_primary/recompute_s1a_union.py` on the Donor 1 seed-42 NPZ file |
| Fig. 5B and Table S4 | `results/union_primary/diagnostics/` | `natural_mismatch_historical.py` and `encoder_sharing_historical.py`, each using the staged union graph |
| Fig. 6 GCN-AE | `results/union_primary/figure6/cross_method_gcn_results.json` | `analysis/union_primary/verified_stage/scripts/run_figure6.py --method gcn-ae` |
| Table 1 GraphSAGE baseline and Harmony | `results/union_primary/table1_graphsage/` | `analysis/union_primary/verified_stage/analysis/table1/table1_graphsage_replay.py` |
| Tables S8–S9, independent GraphSAGE/PCA | `results/union_primary/independent_canonical/`, `independent_pairs/` | `scripts/run_independent_and_reanalyse.sh` |
| Earlier mouse run; frozen-evidence source for current Table S6 | `results/union_primary/mouse/` | `analysis/union_primary/verified_stage/src/current/mouse_full_target_recheck.py` |
| Response to editor: graph-rule sensitivity | `results/paired_graph_control/`, `results/independent_graph_control/` | matched previous-graph versus union-kNN sensitivity batch |

PCA covariance inputs for Fig. 5A and Table S3 precede graph construction. PCA, random projection, and VAE in Fig. 6, and STAligner, PASTE, and PCA comparison rows in Table 1 do not use this GraphSAGE graph implementation and keep their method-specific result files. Table S3 reports PCA covariance only; its earlier multi-HVG GraphSAGE LT column is outside the frozen Stage D batch and is not presented as a union-kNN result.

The entry points for the retained Figure 6 methods are `scripts/run_figure6.py`; Table 1 method-specific entry points and H5AD conversion instructions are documented in `docs/REPRODUCING_RESULTS.md`. The manuscript protocol table, Table S10, gives the whitening, group formation, completion, direction, and scoring population for each arm.

Run local numeric checks on committed records:

```bash
python3 scripts/verify_aggregates.py
python3 -m unittest discover -s tests -v
```

These checks recompute aggregate summaries and software behavior; the complete training runner above is the raw-input reproduction path.
