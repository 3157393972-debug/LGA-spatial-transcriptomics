# Paired-training graph-rule control (three representative pairs)

## Design and execution

- Three predetermined AB pairs: 151507→151508 (D1), 151669→151670 (D2),
  151673→151674 (D3); seeds 42/123/456; ten matched orthogonal rotations per
  model.
- Each pair-seed was trained twice, once with the archived `hist` graph and once
  with the corrected weighted union-kNN graph: 18 trainings in total. Both
  branches use the same H5AD inputs, preprocessing, PCA, MNN anchors, shared
  encoder, losses, hyperparameters and seed; the only intervention is the
  within-section graph rule.
- The primary LT population is fixed to target spots whose true label appears
  in both sections (target-to-source cosine nearest-neighbor label transfer).
  The archived dynamic transferred-label-mask LT is retained for replay audit
  only and is not reported together with the fixed-population LT.
- Environment: Python 3.10.12 / numpy 2.2.6 / torch 2.5.1+cu124 /
  scanpy 1.11.5. Input H5AD and archived source hashes are in
  `results/manifest.json`.

## Pre-execution checks

- Archived `run_rotation.py` / `unified_experiment.py` / `code_versions.json`
  hashes match the recorded values; frozen configuration comparison passed;
  the six input H5AD SHA-256 values match the manifest (preflight passed).
- Two pure graph/scoring regression tests pass (`code/test_paired_graph_core.py`).
- Summary audit: 18 model records, 144 stage records, 72 paired deltas; JSON
  recomputation matches the CSVs with zero deviation; the two graphs of the
  same pair-seed-stage use identical scoring populations (4379 / 3483 / 3635).

## Graph statistics (`results/graph_stats.csv`, 12 rows)

- The historical graph retains 49.3%–53.0% of nonreciprocal neighbor pairs;
  the union graph retains all of them (100%).
- Both rules form a single connected component with zero isolated spots; the
  historical graph has no degree floor of 3–5, the union floor is 10.
- The historical graph keeps about 96% of the union edge count
  (17,410–21,926 versus 17,820–22,856 edges by section).

## Paired LT deltas (union − hist; nine pair-seed records; `results/overall_summary.csv`)

| Stage | Mean ΔLT | Min | Max | Positive / 9 |
| --- | ---: | ---: | ---: | ---: |
| Unrotated baseline | −0.0067 | −0.0270 | +0.0096 | 2 |
| Unrotated Oracle | −0.0014 | −0.0272 | +0.0146 | 5 |
| Rotated baseline | +0.0022 | −0.0135 | +0.0454 | 4 |
| Rotated ZCA-only | −0.0010 | −0.0051 | +0.0028 | 2 |
| Rotated Oracle | −0.0029 | −0.0135 | +0.0075 | 3 |
| Rotated Auto (GT scoring) | −0.0029 | −0.0124 | +0.0105 | 2 |
| Rotated Auto (pseudo-group scoring) | −0.0004 | −0.0067 | +0.0076 | 5 |
| Source | +0.0004 | −0.0059 | +0.0056 | 5 |

### Per-pair notes (`results/pair_summary.csv`, `results/paired_deltas.csv`)

- On the aligned stages (Oracle / Auto / ZCA-only), all nine records lie
  within ±0.0135 and the means are near zero.
- Unrotated baseline: the three D2 seeds are consistently negative
  (−0.0152, −0.0270, −0.0155; pair mean −0.0192); D1/D3 stay within
  ±0.013.
- The rotated-baseline +0.0454 outlier is D2 seed 123
  (hist 0.4967 → union 0.5421); the other eight records lie in
  [−0.0135, +0.0067].
- Under both graph rules, Oracle and Auto exceed the baseline in all nine
  records; the donor-level method ordering does not reverse with the graph
  rule.

## Scope and boundaries

- This is a new paired-training graph-rule sensitivity comparison. Before
  comparison with the undelivered derived script `unified_fixed_lt_d2d3.py`
  and its historical outputs, the absolute LT values are **not** claimed to
  be an exact replay of Figures 2–4.
- The paired LGA pipeline uses full ZCA plus label-centroid Procrustes; the
  independent-arm Table S8 uses minimum-change completion. The two batches of
  Procrustes numbers are not interchangeable.
- Seeds are technical replicates; the three pairs come from three donors and
  must not be treated as nine independent donors for significance claims.
- The independent-arm GraphSAGE delta ranges (baseline to +0.2676,
  Procrustes-only to +0.1439) do not replace this paired-arm result, and
  vice versa.
- If the main conclusion is later judged sensitive to the graph rule, the
  affected pairs should be extended and the corresponding figures updated.

## Files

- `results/`: 18 `pair_*_seed*_{hist,union}.json`, `manifest.json`,
  `graph_stats.csv`, `pair_stage_summary.csv` (144 rows),
  `paired_deltas.csv` (72 rows), `pair_summary.csv` (24 rows),
  `overall_summary.csv` (8 rows).
- `code/`: sensitivity main script, pure-function core, summary script,
  regression test.
- `archived/`: hash-verified read-only copies of the archived main-model
  source and configuration.
- The server run log ships in the release archive; it is excluded from the
  git repository by `.gitignore`.
