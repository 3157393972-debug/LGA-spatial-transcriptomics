# Public file audit

The Git tree is limited to code, configurations, documentation, figure/table source records, compact per-pair numerical outputs, public barcode order lists, and input fingerprints. The result JSONs retained under `results/` are the archived inputs to the published summary checks, matched graph controls, or protocol comparisons; they are not H5AD matrices, embeddings, model weights, or per-spot prediction exports. `source_data/spatial_baselines/*/confusion_counts.csv` contains class-pair **counts** grouped by method, donor, pair, seed and rotation, rather than individual spot rows.

| Tree | Why retained |
| --- | --- |
| `lga/`, `src/`, `analysis/`, `scripts/`, `tests/`, `examples/` | Public method, frozen v2/v3 and historical comparator implementations, plus numerical and software checks. |
| `source_data/` | 57 figure/table source CSVs: numerical observations or grouped counts needed to recompute displayed summaries and supplementary controls. |
| `results/` | Compact archived result JSON/CSV, manifests, and graph-rule controls used by the listed verifiers; `results/figure6/current/` is the revised manuscript source. Earlier Fig. 6 records are explicitly historical. |
| `repro/`, `data/` | H5AD conversion/validation scripts, archived comparison reports, four barcode-only D3 order lists, and input checksums. |
| `docs/`, root configuration and workflow | Protocol definitions, source-to-figure map, dependency declarations and user-facing entry points. |

Excluded from Git: the 320 MB frozen latent archive; the eight original H5AD files; raw Rdata/RDS, matrices, full spot labels and coordinates; model weights; the original per-spot prediction exports; execution logs; redundant copies of independent graph-control CSVs; and the obsolete internal comparison and draft reproduction note. The two external input archives are identified by SHA-256 in `RELEASE_STATUS.md`.

Pre-publication checks: 516 tracked files totaling approximately 11.8 MB before this note; no tracked NPZ, H5AD, Rdata/RDS, model checkpoint, PDF or execution log. CSV headers were checked for individual spot identifiers and raw coordinates; only grouped `true_label`/`pred_label` count tables use those field names. The D3 order files contain barcode alone. A targeted scan found no private-key headers, GitHub personal tokens or credential assignments. Numeric checks, Fig. 6 verification and the software test suite passed. The public SCE to D1/D2 replay remains an explicitly stated provenance limit.
