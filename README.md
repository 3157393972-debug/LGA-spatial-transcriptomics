# LGA: Latent Geometry Adjustment for Spatial Transcriptomics

**Latent Geometry Adjustment (LGA)** harmonizes pre-computed representations across spatial transcriptomics sections. The primary spatial graph is symmetric union-kNN. The default alignment centers the section embeddings and applies structure-guided orthogonal Procrustes. The revised manuscript uses numerical-SVD orthogonal completion in its default protocol; minimum-change completion is a sensitivity comparison. Earlier public protocols are described separately in the protocol guide. Covariance whitening is an ablation, not an automatically selected step.

The current manuscript source records, frozen v3 code, and manuscript-matched Fig. 6 pair and rotation records are mapped in [Results index](docs/RESULTS_INDEX.md). [Release status](docs/RELEASE_STATUS.md) identifies the archived inputs and the scope of verification; [Public file audit](docs/PUBLICATION_SCOPE.md) explains which files are retained. Earlier Fig. 6 and graph-rule control results are retained as historical comparators and must not be used as sources for the current figure.

## Method

LGA supports two correspondence settings:

- **LGA-Auto** constructs ordered groups from a biologically interpretable spatial-depth axis. The group count should reflect the tissue organization.
- **LGA-Oracle** forms group correspondences from supplied anatomical labels. Its results are interpreted as correspondence-informed analyses.

The source and target embeddings must have the same latent dimension, with one group assignment per spot in each section.

## Installation

```bash
git clone https://github.com/3157393972-debug/LGA-spatial-transcriptomics.git
cd LGA-spatial-transcriptomics
conda env create -f environment.yml
conda activate lga-bib-paper1
```

Use the published commit SHA to pin the exact version cited in the manuscript or response letter.

Dependencies and platform setup are described in [Environment](docs/ENVIRONMENT.md).

## Quick start

Run the example on simulated section embeddings:

```bash
python examples/basic_usage.py
```

The example constructs ordered spatial groups, applies the recommended Procrustes-only configuration and prints alignment diagnostics. Experiment-specific completion and whitening choices are described in the [protocol guide](docs/PROTOCOL_BOUNDARIES.md).

## Numerical results and analysis

Check the included source-data summaries and run the software tests:

```bash
python verify_source_data.py
python scripts/verify_aggregates.py  # historical aggregate checks
python -m unittest discover -s tests -v
```

Run the independent GraphSAGE and PCA section analyses with local DLPFC input files:

```bash
DATA_DIR=/path/to/dlpfc OUT="$PWD/outputs/independent" \
  bash scripts/run_independent_and_reanalyse.sh
```

Input identifiers, analysis entry points and the distinct evaluation protocols are described in [Reproducing results](docs/REPRODUCING_RESULTS.md) and [Protocol guide](docs/PROTOCOL_BOUNDARIES.md).

This release includes verified archived source records, the frozen v3 tree, primary Protocol v2 code, public-data-to-H5AD procedures and historical controls. See [Results index](docs/RESULTS_INDEX.md) and [Release status](docs/RELEASE_STATUS.md) for the exact provenance and verification scope before citing a workflow as reproduced.

## Data

The human DLPFC sections are available through [spatialLIBD](https://research.libd.org/spatialLIBD/). The mouse-brain sections are available from [10x Genomics](https://www.10xgenomics.com/datasets). Section identifiers and input guidance are listed in [Data and provenance](docs/DATA_AND_PERMISSIONS.md).

## Repository structure

| Path | Contents |
| --- | --- |
| `lga/` | LGA public API |
| `src/current/` | Independent representation experiments and evaluation |
| `src/historical/` | Controlled-perturbation experiment implementations |
| `src/historical/` and `results/*_graph_control/` | Archived experiment entry points and matched graph-rule controls |
| `repro/` | Reconstructed H5AD converters, archived order maps and verification reports |
| `scripts/` | Numerical checks and analysis entry points |
| `examples/` | Simulated usage example |
| `tests/` | Software and regression tests |
| `results/` | Numerical results |
| `data/` | Input identifiers and fingerprints |
| `docs/` | Analysis protocols, data sources and environment guidance |

## Citation

This repository accompanies the manuscript:

**Bojia Jia and Ping Yang.** *Latent Coordinate Compatibility in Spatial Transcriptomics: Anatomy-Guided Post-hoc Geometric Harmonization of Section-Specific Representations* (2026).

The bibliographic citation and DOI will be updated upon publication.

## License

The source code is available under the [MIT License](LICENSE). Copyright (c) 2026 Bojia Jia and Ping Yang.
