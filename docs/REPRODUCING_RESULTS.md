# Reproducing the manuscript analyses

The manuscript-matched centered-Procrustes and union-kNN primary entry points, frozen inputs, and output locations are listed in [Procrustes default release](PROCRUSTES_DEFAULT_RELEASE.md). The earlier union-kNN Stage D graph rerun is documented separately in [Union graph rerun](UNION_PRIMARY_RELEASE.md). Recalculate the committed numerical summaries and run software tests with:

```bash
python3 scripts/verify_aggregates.py
python3 scripts/verify_table1.py
python3 scripts/verify_figure6.py
python3 -m unittest discover -s tests -v
```

## Public data to H5AD

For DLPFC Donors 1 and 2, `repro/h5ad/dlpfc_d1d2/README.md` specifies the spatialLIBD SCE extraction, count/coordinate/annotation export, row and gene ordering, and the verified H5AD writer. Use `repro/h5ad/dlpfc_d1d2/code/public_sce_to_intermediates.R` and the downstream conversion script in that directory. The verified eight H5AD containers are listed by SHA-256 in `data/paper1_input_manifest.json`.

For Donor 3, `repro/h5ad/dlpfc_d3/README.md` specifies the public 10x matrices, LIBD labels, position files, filtering and H5AD writing. Four barcode-only manifests in `data/ordered_barcodes/` restore the input spot order used for the fitted embeddings. For the two mouse sagittal sections, use `repro/h5ad/mouse_sagittal/README.md` and its 10x Visium converter. The conversion reports compare counts, coordinates, annotations, gene order, and spot order where applicable.

## Figure S1B and Table S7

`analysis/donor_axis/training/RUN_ON_GPU.sh` trains the manuscript's union-kNN paired models and exports 27 pair–seed NPZ files, including the nine Donor 1 files used for Fig. S1B and the six Donor 1/2 files used for Table S7. Run `analysis/donor_axis/recompute_all_arms.py` on these frozen embeddings for the primary Figures 2–4, Table 1 GraphSAGE LGA rows and Table S2. Run `analysis/donor_axis/recompute_s1b_proc.py` and `analysis/donor_axis/recompute_s7_proc.py` for the centered-Procrustes sensitivities. Verify the input NPZ SHA-256 against the runner's manifest. The released numerical records are in `results/donor_axis/`.

## Figure 6 and Table 1

Figure 6 PCA and random-projection results use `scripts/run_figure6.py --method pca-rp`; VAE uses `--method vae`. GCN-AE uses `--method gcn-ae`, which dispatches to the union-kNN data module and GCN-v2 entry point. All three methods require `--data-dir` containing D3 `dlpfc_<section>.h5ad` files and `--output-dir` for the results. Their method-specific result JSON files are in `results/figure6/` and `results/union_primary/figure6/`.

Table 1 STAligner, PASTE, Harmony-PCA, and Oracle-PCA scripts and JSON records remain in `src/historical/table1/` and `results/table1/`. The primary union-kNN GraphSAGE LGA rows use `analysis/donor_axis/recompute_all_arms.py`, with 27 pair–seed records under `results/donor_axis/`. The GraphSAGE baseline and Harmony row entry point is `analysis/union_primary/verified_stage/analysis/table1/table1_graphsage_replay.py`; its 15 pair–seed records and configuration manifest are under `results/union_primary/table1_graphsage/`. `scripts/verify_table1.py` checks the displayed cells against these distinct records and protocols.

## Independent sections and graph-rule sensitivity

```bash
DATA_DIR=/path/to/dlpfc OUT="$PWD/outputs/independent" \
  bash scripts/run_independent_and_reanalyse.sh
```

The new independently fitted GraphSAGE and PCA output records are under `results/union_primary/independent_pairs/` and `independent_canonical/`. This runs the union-kNN GraphSAGE builder and recomputes minimum-change completion. Conditional ZCA at tau 0.1 is a comparison arm; centered Procrustes-only is the recommended independent-section setting.

`results/paired_graph_control/` and `results/independent_graph_control/` contain the matched prior-graph versus union-kNN sensitivity analysis. Stable-ID nearest-neighbor tie handling and spot-order permutation checks are documented there. Table S10 in the supplement gives each experiment's correspondence, whitening, orthogonal completion, transfer direction, and scoring population.

Figure S1A and Table S5 retain separately run exploratory ZCA-assisted comparisons from the union-kNN Stage D batch. Table S5 used a stage-specific scoring population; the manuscript and Table S10 identify this protocol separately from the fixed-population primary analysis.
