> Historical analysis record. Figure/table numbers and defaults below refer to an earlier manuscript protocol. For the revised manuscript use [Results index](RESULTS_INDEX.md), [Protocol boundaries](PROTOCOL_BOUNDARIES.md), and [Release status](RELEASE_STATUS.md).

# Centered Procrustes default analysis

The method centers the two section representations and fits an orthogonal Procrustes transform to corresponding anatomical layers (Oracle) or ordered spatial groups (Auto). Full ZCA before Procrustes is retained as a matched ablation. The spatial graph is symmetric union-kNN. Paired training uses a donor-first tissue-depth axis for Auto and the same preselected common-anatomical-class target mask for all paired comparison stages. Seeds 42, 123 and 456 are technical repeats within three donors; each of the nine adjacent pairs has ten fixed orthogonal rotations per seed.

## Primary numerical records

| Manuscript item | Committed result | Executable step |
| --- | --- | --- |
| Figs. 2–4, Table 1 GraphSAGE LGA, Table S8 | `results/donor_axis/donor_axis_matched_all_arms.json` | `analysis/donor_axis/recompute_all_arms.py` on 27 frozen latent NPZ files from `analysis/donor_axis/training/RUN_ON_GPU.sh` |
| Fig. S1B | `results/donor_axis/s1b_proc_only.json` | `analysis/donor_axis/recompute_s1b_proc.py` |
| Table S6 | `results/donor_axis/s7_proc_completion.json` | `analysis/donor_axis/recompute_s7_proc.py` |
| Mouse, Table S10 | `results/donor_axis/mouse_proc_only_from_frozen.json` | `analysis/donor_axis/recompute_mouse_proc.py` on three frozen mouse evidence NPZ files from the union Stage D run |
| Figure 5, Table S4 | `results/union_primary/diagnostics/` | Separate ZCA-assisted representation-construction comparison |
| Figure 6 and external Table 1 methods | `results/union_primary/figure6/`, `results/union_primary/table1_graphsage/`, other method-specific records | Entrypoints in `docs/REPRODUCING_RESULTS.md` and `scripts/run_figure6.py` |
| Independent GraphSAGE/PCA, Tables S1–S2 | `results/union_primary/independent_canonical/`, `independent_pairs/` | `scripts/run_independent_and_reanalyse.sh` |

The paired training and export procedure is `analysis/donor_axis/training/RUN_ON_GPU.sh`. It verifies twelve input H5AD fingerprints against the included manifest, runs 27 union-kNN pair–seed fits and writes `full/latent/` with all 27 NPZ files. Place the resulting `full/` directory at `analysis/dualarm_union_fixed_20261130/full/` when running the four reanalysis scripts: they use this relative path. The separate mouse script uses `analysis/stage_d_verified_20261128/union_primary_stage_d_out_20261128/mouse/` with three evidence NPZ files exported by the Stage D mouse runner. Run `analysis/donor_axis/verify_matched.py` after reanalysis to verify fixed masks, archived neighbor predictions, LT, and orthogonal fitted matrices. The 27 fitted/prediction NPZ files are available in the separately archived evidence package; they are not stored in Git.

The verified new donor-axis numerical evaluation was run in Python 3.12.14 / NumPy 2.3.5 / SciPy 1.17.0 / scikit-learn 1.8.0. The training archive was generated in the original GPU environment. Rank-deficient centroid fits have multiple optimal orthogonal completions; the evidence package stores every fitted rotation and prediction so the reported LT can be checked without refitting SVD. The 27 source records were re-evaluated together: previous aligned scores are not combined with these values. The unaligned baseline agrees with the source NPZ in all 27 records within 6e-7.

The independent section analysis uses minimum-change completion and conditional ZCA only as a comparator; the paired analysis uses numerical SVD completion. See Table S7 of the manuscript for each experiment's population, grouping, whitening and direction.

Figure S1A, Table S5 and the separate Table S4 representation-construction analysis retain their ZCA-assisted, stage-specific target/predicted-class scoring protocols. They are not substituted for the fixed-population centered-Procrustes primary scores.
