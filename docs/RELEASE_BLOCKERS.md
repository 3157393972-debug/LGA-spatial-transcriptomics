# Release verification

The union-kNN primary result archive has SHA-256 `10edf48c16e3081aa33f59a85e9e2dfe2a8219e292b8d1ba1d8988e37a2870ba`. Its file-level hashes and 14 input fingerprints were checked. The matched main analysis uses all nine directed DLPFC pairs, three training seeds, and ten source rotations per paired fit; the independently fitted batch has 54 pair–seed–representation records. [Union primary release](UNION_PRIMARY_RELEASE.md) maps the analysis entry points and numerical outputs.

The repository commits numerical JSON/CSV records, source code, conversion procedures and verification reports. The large H5AD and fitted NPZ binary files are distributed through the study input and output archives; Fig. S1B has a documented export step. Four barcode-only Donor 3 manifests specify the ordering used for exact reproduction of the archived input fields. The archived Donor 3 scVI and cell2location slots are not read by the LGA analyses.

The manuscript distinguishes paired full-ZCA alignment from independently fitted Procrustes-only alignment and reports the former graph rule as a matched sensitivity control. Check committed records with `scripts/verify_aggregates.py`, `scripts/verify_table1.py`, `scripts/verify_figure6.py`, and the tests under `tests/`.
