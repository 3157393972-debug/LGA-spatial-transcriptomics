# Reproducing the union-kNN analysis

The manuscript-matched graph-dependent entry points, frozen inputs, and output locations are listed in [Union primary release](UNION_PRIMARY_RELEASE.md). Recalculate the committed numerical summaries and run software tests with:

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

`analysis/union_primary/RUN_STAGE_D_UNION.sh` trains the paired union-kNN models and exports nine Donor 1 NPZ files for Fig. S1B and nine Donor 2 NPZ files, of which three are used for Table S7. Run `analysis/union_primary/verified_stage/scripts/recompute_s1b_numeric.py` on the nine Donor 1 archives. Run `analysis/union_primary/recompute_s7_from_latents.py` on the six D1/D2 archives for the two representative pairs. Verify the NPZ SHA-256 against the output archive's manifest before loading them. The numerical summaries are committed in `results/union_primary/`.

## Figure 6 and Table 1

Figure 6 PCA and random-projection results use `scripts/run_figure6.py --method pca-rp`; VAE uses `--method vae`. GCN-AE uses `--method gcn-ae`, which dispatches to the union-kNN data module and GCN-v2 entry point. All three methods require `--data-dir` containing D3 `dlpfc_<section>.h5ad` files and `--output-dir` for the results. Their method-specific result JSON files are in `results/figure6/` and `results/union_primary/figure6/`.

Table 1 STAligner, PASTE, Harmony-PCA, and Oracle-PCA scripts and JSON records remain in `src/historical/table1/` and `results/table1/`. The union-kNN GraphSAGE LGA rows come from `analysis/union_primary/verified_stage/src/archive_original/unified_experiment.py`, with three donor JSON files under `results/union_primary/paired/`. The GraphSAGE baseline and Harmony row entry point is `analysis/union_primary/verified_stage/analysis/table1/table1_graphsage_replay.py`; its 15 pair–seed records and configuration manifest are under `results/union_primary/table1_graphsage/`. `scripts/verify_table1.py` independently checks the displayed cells against those records.

## Independent sections and graph-rule sensitivity

```bash
DATA_DIR=/path/to/dlpfc OUT="$PWD/outputs/independent" \
  bash scripts/run_independent_and_reanalyse.sh
```

The new independently fitted GraphSAGE and PCA output records are under `results/union_primary/independent_pairs/` and `independent_canonical/`. This runs the union-kNN GraphSAGE builder and recomputes minimum-change completion. Conditional ZCA at tau 0.1 is a comparison arm; centered Procrustes-only is the recommended independent-section setting.

`results/paired_graph_control/` and `results/independent_graph_control/` contain the matched prior-graph versus union-kNN sensitivity analysis. Stable-ID nearest-neighbor tie handling and spot-order permutation checks are documented there. Table S10 in the supplement gives each experiment's correspondence, whitening, orthogonal completion, transfer direction, and scoring population.
