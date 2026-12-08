# Reproducibility provenance packages

This directory collects the archived experiment entry points, rebuilt data
converters, verification reports and provenance checks that accompany the
manuscript. Each subdirectory carries a `README.md` describing the required
inputs, commands and verification reports; read it before reusing any result.

## Layout

| Path | Contents |
| --- | --- |
| `repro/h5ad/dlpfc_d1d2/` | Rebuilt-and-verified converter for the eight D1/D2 DLPFC H5ADs (archived MTX/coords/labels intermediates), verifier and build/verify reports |
| `repro/h5ad/dlpfc_d3/` | Rebuilt-and-verified converter for the four D3 DLPFC H5ADs from the public 10x matrix, LIBD layer map, public positions and shared feature table, ordered by the archived-order barcode template; verifier and per-slice reports |
| `repro/h5ad/mouse_sagittal/` | Rebuilt-and-verified converter for the two mouse sagittal H5ADs from the local 10x Visium spatial packages; verifier and reports |
| `repro/d3_provenance/` | D3 source verification and archived-order analysis scripts and aggregate reports; full public source tables are linked, not mirrored |

Related archived entry points and numerical records live under:

- `src/historical/paired_entry/` — paired-training and latent-NPZ export entry
  scripts located by hash alignment to the archived `code_versions.json`.
- `src/historical/figure6/` — cross-representation Figure 6 scripts (LGA, GCN-AE, VAE).
- `src/historical/table1/` — archived Table 1 comparator scripts (STAligner,
  Harmony and baseline comparators).
- `results/paired_graph_control/` — matched paired-training graph-rule
  control on three representative pairs: sensitivity scripts, 18 model
  records, graph statistics, paired deltas and archived source copies.
- `results/independent_graph_control/` — corrected independently fitted
  GraphSAGE graph comparison, tie-controlled permutation tests and 18 records.
- `results/table1/gs_replay/` — unified-protocol GraphSAGE/Harmony replay
  package: replay script, protocol test, 15 pair-seed records, summary, archived
  reference scripts and version record.
- `results/s1b/` — S1B archived version record, donor-1 unified summary and the
  nine donor-1 latent NPZ identifiers and hashes; the public release provides
  `scripts/export_s1b_latents.py` to produce new files from rebuilt inputs.
- `results/figure6/` — archived Figure 6 result JSONs.
- `results/table1/` — archived Table 1 comparator result JSONs.

## Converter and result scope

The H5AD converters follow the archived schemas; the included reports compare
their outputs field by field with archived inputs. D3 conversion uses the
barcode order manifest and public count, label, position and gene sources.
The Table 1 GraphSAGE/Harmony records under `gs_replay/` use the unified
protocol; historical comparator JSONs retain their original labels.
H5AD/H5 inputs, model weights and latent NPZ files are distributed separately;
this repository provides input fingerprints and the corresponding entry points.

## Re-running a converter

Each converter's inputs, public source URLs, axis conventions and verification
checks are documented in its subdirectory `README.md`. Outputs are written to a
separate directory; archived originals are never overwritten.
