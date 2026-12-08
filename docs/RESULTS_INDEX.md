# Mapping to the 7 December 2026 manuscript

Current numbering is the numbering of the delivered manuscript (S1, S2, S3, S7, S4, S5, S6, S8 in first-citation order). The proposed supplementary renumbering has not been authorized. Archived filenames are retained for provenance and exact manuscript references.

| Item | Records / source | Status |
|---|---|---|
| Fig. 1 | Methods; `analysis/protocol_v2/src/evaluate.py`, `data.py` | Method illustration; primary source recovered |
| Figs. 2–4; Table 1 | `source_data/primary/primary_v2_rotation_level.csv`, `primary_v2_fig2_baseline_data.csv`, `primary_v2_fig3_recovery_data.csv`, `primary_v2_fig4_zca_decomposition_data.csv`, `primary_v2_table1_matched_posthoc_data.csv`, `centering_rotation_level.csv` (all in `primary/`); `Fig3_source_data.csv` | Main archived anchors and centering records verified; separately reported uncentered arms still need complete execution/source-record mapping |
| Fig. 5; Table 2 | `Three_group_source_data.csv`, `Fig5A_source.csv`, `Fig5B_source.csv`, `Table_S6_source.csv`, `Table_S7_all_21_arms_summary.csv`, `Table_S7_donor_contrasts.csv`; `analysis/protocol_v3/` and `analysis/protocol_v3/ga/` | 567 rows reaggregated against the manuscript; 567/567 latent hashes resolved in the external archive. The 25-file frozen commit covers 162 paired and 243 independent records; 189 shared-HVG rows use the separately archived supplemental config and scripts. |
| Fig. 6 | `results/figure6/current/` | 12 manuscript-matched pairs and 111 seed/rotation rows, original JSONs and entry points verified. Historical results elsewhere in `results/figure6/` remain comparators. |
| Table 3, Table S6A/B | `Independent_default_pair_results.csv`, `Table_S4B_source_data.csv`, `independent_completion/`, `independent_pca/`; `analysis/protocol_v3/` | Archived numerical results and frozen v3 source tree available; a clean-environment end-to-end refit remains outstanding. |
| Table S1 | `repro/h5ad/dlpfc_d1d2/run_public_reproduction.sh` and `data/paper1_input_manifest.json` | Eight archived H5ADs match the input manifest by SHA-256 and size. Fresh public-only D1/D2 SCE replay remains outstanding. |
| Table S2 | Methods and exact configurations | Current protocol table; public documentation must be synchronized |
| Table S3 | `S3_axis_binning_rotation_level.csv`, `S3_orientation_rotation_level.csv`, `Table_S3_exact_summary.csv`, `Table_S5C_source_data.csv`, `Table_S5C_overall.csv`, `Table_S5C_donor_summary.csv`, `Table_S6A_source_data.csv` | Unrounded donor means and crop contrasts verified |
| Table S4 | `primary/s6_completion_long.csv`, `Table_S4A_source_data.csv`, `Table_S4A_Auto_source_data.csv`, `Table_S4A_Auto_donor_summary.csv`, `Table_S4A_Auto_corrected_donor_contrasts.csv` | 3,240 Oracle and 1,620 Auto records; numerical statistics verified |
| Table S5 | `Table_S2_graph_source_data.csv`, `Table_S2_permutation_source_data.csv`, `Table_S2_transfer_source_data.csv`, `results/independent_graph_control/results/graph_stats.csv`, `results/independent_graph_control/results/pair_lt.csv`, and `results/independent_graph_control/code/graph_rule_sensitivity_corrected.py` | Matched historical control retained once; duplicate CSV copies removed. |
| Table S7 | `spatial_baselines/graphsage/`, `spatial_baselines/pca/`, `Table_S7_LGA_Auto_exact_LT_BA.csv`, `Table_S7_LGA_Auto_donor_LT_BA.csv` | 648 paired contrast records; 1,075,500 prediction records represented by confusion counts; no full spot label map in this update |
| Table S8 | Existing GitHub `results/donor_axis/mouse_proc_only_from_frozen.json` | Current public archived means agree with all eight displayed values; retain required inputs/runner |
| Fig. S1 | `primary/s1b_k_long.csv`, `primary/d2_k_long.csv` | 1,350 and 450 records; primary code can generate the paired inputs, exact public-only regeneration not yet validated |
| Evaluation mask and exploratory whitening | `Mask_sensitivity_full_source.csv`, `primary/s1a_tau_long.csv`, `primary/s1a_tau_donor.csv`, `primary/s1a_tau_summary.csv` | Retain as source data, not primary claims |

Unprefixed CSV paths in the second column are relative to `source_data/`; paths beginning `analysis/` or `results/` are relative to the repository root. Source data, archived code, and the added portability adapter have distinct purposes. Do not merge results from historical and current protocols.
