# Analysis workflows

The repository contains the LGA implementation and selected archived scripts and results. The commands below distinguish checks of stored outputs from a new training run. See [Release completeness](RELEASE_BLOCKERS.md) before claiming an end-to-end reproduction from public data.

## Numerical summaries and software tests

```bash
python scripts/verify_aggregates.py
python -m unittest discover -s tests -v
```

The aggregate check reads the saved numerical results, including the 54 independent-section records used for Supplementary Tables S8–S9.

## Reconstructing study inputs

The three rebuilt H5AD converters, source requirements, filtering/order rules and fieldwise verification reports live under `repro/h5ad/dlpfc_d1d2/`, `repro/h5ad/dlpfc_d3/` and `repro/h5ad/mouse_sagittal/`. Each has a README and SHA-256 manifest for files present in this repository. The D3 workflow uses four archive-derived **barcode-only** row-order templates in `data/ordered_barcodes/`, plus published source matrices, layer labels and position files linked from `repro/d3_provenance/README.md`; full per-spot label/coordinate tables are not copied into this repository. The mouse workflow reads the public 10x Visium spatial directories. The recovered D1/D2 R producer scripts and logs identify the extraction as a column-order-preserving subset of the 33,538 × 47,681 spot-level SCE, then RDS and genes-by-spots MTX/coords/labels. `repro/h5ad/dlpfc_d1d2/code/public_sce_to_intermediates.R` makes this extraction configurable for the archived Rdata or `spatialLIBD::fetch_data(type="sce")`; the rebuilt H5AD writer is downstream of it. The eight supplied H5AD binaries match archived input SHA-256. A fresh public-SCE end-to-end run has **not** yet been checked against the archived Rdata/inputs, so historical identity of that download is not claimed. The reconstructed D3 H5AD omits archived scVI/cell2location slots that were not used by the inspected LGA analysis.

## Supplementary Figure S1B group-count analysis

The nine original Donor 1 embeddings were recovered and numerically replayed on the archival server, but the NPZ binaries are not included in this public commit. To generate a new nine-file set from reconstructed D1 H5AD inputs, use the original hash-checked source through a path-configuring launcher (three pairs × seeds 42/123/456, 500 training epochs, ten rotations):

```bash
python scripts/export_s1b_latents.py --data-dir /path/to/dlpfc --output-dir outputs/s1b
python scripts/recompute_s1b_numeric.py outputs/s1b/latent outputs/s1b/donor1_unified.json
```

The launcher checks the three original source hashes against `results/s1b/code_versions.json` and changes only absolute paths in temporary copies. `--prepare-only` validates this transform without training. New training may produce different NPZ bytes and numerical summaries. If the archived nine NPZ files are separately available from the study authors, verify their SHA-256 manifest before loading and then reproduce the archived numerical analysis:

```bash
python scripts/verify_s1b_archive.py /path/to/verified/nine_npz
python scripts/recompute_s1b_numeric.py /path/to/verified/nine_npz results/s1b/donor1_unified.json
```

The server's archived Python 3.10.12 / NumPy 2.2.6 / scikit-learn 1.7.2 environment reproduced all 45 numerical records exactly. In a separate local environment with NumPy 2.3.5 / scikit-learn 1.8.0, the same inputs and code gave different values; exact numerical replay is therefore qualified by the verified environment. The NPZ files contain object arrays, so load only copies with matching hashes.

## Figure 6

The hash-matched archived data module is now supplied at `src/historical/figure6/data.py` (SHA-256 `e83d717d0679f378fb8db0aaf453efd6c70fb339d783e1140e8d5a2f38651c43`). Its companion entry points are `cross_method_lga.py` (PCA and random projection), `cross_method_gcn_v2.py` (actual GCN-AE) and `vae_lga.py` (VAE). Their retained outputs are `results/figure6/{cross_method_lga_results,cross_method_gcn_results,vae_lga_results}.json`. With the four archived D3 H5AD inputs, run each historical script through a path-configuring launcher, which preserves the original source files:

```bash
python scripts/run_figure6.py --data-dir /path/to/dlpfc --output-dir outputs/figure6 --method pca-rp
python scripts/run_figure6.py --data-dir /path/to/dlpfc --output-dir outputs/figure6 --method gcn-ae
python scripts/run_figure6.py --data-dir /path/to/dlpfc --output-dir outputs/figure6 --method vae
```

The archived server scripts use hardcoded paths, so the launcher copies the selected script and `data.py` to a temporary directory and changes only these paths. `--prepare-only` checks the transform without running the models. Recompute the displayed means and sample standard deviations from the saved aggregates without retraining:

```bash
python scripts/verify_figure6.py
```

The GCN-v2 script expects `build_spatial_weighted_graph(..., use_spearman=True)` to return five values; the archived `data.py` supplies this interface. The original per-seed GCN-v2 intermediate records were not retained, so the saved JSON supports aggregate validation only. The GCN-AE records embedded in the older `cross_method_lga_results.json` were produced by an MLP and are not the GCN-AE values displayed in Figure 6. A newly run model may differ numerically across environments.

## Table 1

The archived method-specific scripts are under `src/historical/table1/`; retained JSONs are under `results/table1/`. The STAligner nine-pair results and the PASTE α=0.1 run are distinct entry points. The LGA-Oracle PCA D1 cell is the three-pair mean, whereas D2 and D3 use one representative pair each. `results/table1/gslga_original/` now contains the recovered original paired GraphSAGE summaries: nine pair–seed records per donor, ten rotations each. The recovered `unified_experiment.py` exactly matches `src/archive_original/unified_experiment.py`; its archived run log was audited separately and the summary check is retained. The means are Auto-GS 0.443667/0.551033/0.409233 and Oracle-GS 0.509100/0.619867/0.547544 for D1/D2/D3. The separate Donor 1 S1B latent export is another batch and averages 0.446022. `results/table1/gs_replay/` includes the **new**, fixed-population, three-rotation GraphSAGE baseline/Harmony protocol, 15 record JSONs and a summary. Its revised Baseline-GS D1 value is 0.1374235619 (displayed 0.137); the former 0.188 result has no retained original per-record output and is not claimed to be an arithmetic error. These row-specific methods have different input populations and rotation counts; do not combine their JSON files into a common mean.

```bash
python scripts/verify_table1.py
```

This checks all 22 displayed numerical cells with their retained method-specific records. It does not train a model.

## Independently fitted sections

Prepare the twelve local DLPFC files as `dlpfc_<section>.h5ad`, then run:

```bash
DATA_DIR=/path/to/dlpfc OUT="$PWD/outputs/independent" \
  bash scripts/run_independent_and_reanalyse.sh
```

This workflow fits section-specific GraphSAGE and PCA representations and evaluates their cross-section label transfer. The pair-by-seed records for this workflow are provided in `results/verified/CANONICAL_ALL_54.csv`.

## Other analysis entry points

The graph-rule sensitivity controls, including fixed-neighbor and stable-ID
distance-tie permutation tests, are documented at
`results/independent_graph_control/README.md` and
`results/paired_graph_control/README.md`. The independent and paired training
comparisons are separate protocols; the earlier incorrect union-weight run is
excluded.

The paired controlled-perturbation entry point reads `dlpfc_<section>.h5ad` input files and writes donor JSON summaries:

```bash
DATA_DIR=/path/to/dlpfc OUT_DIR="$PWD/outputs/paired" \
  python src/historical/unified_experiment_historical.py
```

The historical-named script imports its bundled later fixed-mask `run_rotation_historical.py`; this is **not** the hash-matched original paired code in `src/archive_original/`. The original source used a prediction-dependent scoring population. Do not cite a result from one scorer as a numerical replay of the other. See [Evaluation protocols](PROTOCOL_BOUNDARIES.md).

- `src/current/mouse_full_target_recheck.py` evaluates mouse full-target spatial pseudo-group transfer using local inputs.

See [Evaluation protocols](PROTOCOL_BOUNDARIES.md) for the training, correspondence and scoring settings used by each analysis.
