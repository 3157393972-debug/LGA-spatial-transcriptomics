# Reproducing the revised manuscript

Start with [Results index](RESULTS_INDEX.md) for the current figure/table source records and [Protocol boundaries](PROTOCOL_BOUNDARIES.md) for their distinct evaluation populations. The archive also contains older runs under `results/`; their filenames and experimental protocols do not identify them as the revised manuscript's records.

## Checks available from this release

```bash
python -m pip install -r requirements-verification.txt
python verify_source_data.py
python -m unittest discover -s tests -v
python examples/basic_usage.py
```

`verify_source_data.py` recalculates statistics from released records and confusion counts. The frozen v3 code is in `analysis/protocol_v3/`; its shared-HVG supplement is in `analysis/protocol_v3/ga/`. Current Fig. 6 records can be checked with `python results/figure6/current/verify_figure6_current.py`. The original primary Protocol v2 source is in `analysis/protocol_v2/`. With H5AD inputs, `python run_primary.py --data-dir /path/to/dlpfc --out /path/to/new-output --prepare-only` prepares a portable runtime configuration.

## Table 1 factorial alignment experiments

Run `python scripts/verify_uncentered_g3_g4.py` from the repository root to verify the archived 2,430 rotation-level records and the 540-row G3/G4 subset. See [factorial execution and inputs](../analysis/protocol_v2/g0_g8/README.md) for the original producer and frozen-input layout. The main numerical verifier also invokes this check.

## Spatial group-count sensitivity (Table S3A)

The numerical verifier reaggregates `source_data/primary/s1b_k_long.csv` (1,350 records) and checks the 450-row D2 subset. Differences are matched to K=7 by donor, pair–seed and rotation, averaged over rotations and summarized by donor (mean and population SD across nine pair–seed means). The overall mean weights donors equally. These records replace the graphical presentation formerly labelled Figure S1; the underlying archived LT records are unchanged.

## Public input construction

- Donors 1–2: `repro/h5ad/dlpfc_d1d2/README.md` describes the spatialLIBD SCE exporter and H5AD writer. Eight archived H5AD inputs match the recorded hashes. The conversion and fieldwise comparison entry point is `bash repro/h5ad/dlpfc_d1d2/run_public_reproduction.sh --out /path/to/output --orig-dir /path/to/archived/h5ad`.
- Donor 3: `repro/h5ad/dlpfc_d3/README.md` documents 10x inputs, LIBD labels and the four barcode-only archived order manifests.
- Mouse: `repro/h5ad/mouse_sagittal/README.md` documents conversion and fieldwise checks for the two sagittal sections.

The SHA-256 input fingerprints are in `data/paper1_input_manifest.json`.

## Historical workflows

`docs/PROCRUSTES_DEFAULT_RELEASE.md`, `docs/UNION_PRIMARY_RELEASE.md`, `analysis/donor_axis/`, `analysis/union_primary/`, `scripts/run_figure6.py` and `scripts/run_independent_and_reanalyse.sh` preserve earlier workflows. Their archived numbers must be checked against the current [Results index](RESULTS_INDEX.md) before use. The current Figure 6 source is exclusively `results/figure6/current/`.
