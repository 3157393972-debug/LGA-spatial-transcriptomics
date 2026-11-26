# Table 1 archived comparators and unified-protocol replay

## Archived comparator records

`results/table1/*.json` are archived Table 1 comparator outputs retained with
their original labels: STAligner (`staligner_results.json`), baseline and
Harmony comparators. Scripts are in `src/historical/table1/`; the STAligner run
log was retained for the audit outside this minimal release.

`gslga_original/donor{1,2,3}_unified.json` are the recovered original paired
GraphSAGE LGA outputs. Each contains three adjacent pairs × three seeds × ten
rotations; the 27 pair–seed records reproduce the Table 1 Auto-GS values
0.444/0.551/0.409 and Oracle-GS values 0.509/0.620/0.548 after rounding.
The producer matches `src/archive_original/unified_experiment.py` byte for byte.
`gslga_original/summary_check.json` records the numerical reaggregation;
the historical run log was retained outside this release. The S1B Donor 1 export is a separate batch (0.446022 Auto-GT)
and must not be substituted for the Table 1 original (0.443667).

## Unified-protocol GraphSAGE/Harmony replay

`results/table1/gs_replay/` contains a corrected-protocol reanalysis, **not**
a replay of the unarchived historical Table 1 run. Per-record JSONs, summary and
protocol test are under that directory; see `gs_replay/REPLAY_REPORT.md`.

Under the unified protocol (three rotations per seed 42/123/456; fixed scoring
population of target spots whose true class also appears in the source; the same
population for both methods), only the Baseline-GraphSAGE D1 cell changes
relative to the published table:

| Method | Donor | Published | Replay (full precision) | Rounded |
| --- | --- | --- | --- | --- |
| Baseline GraphSAGE | D1 | 0.188 | 0.1374236 | **0.137** |
| Baseline GraphSAGE | D2 | 0.484 | 0.4837465 | 0.484 |
| Baseline GraphSAGE | D3 | 0.126 | 0.1264558 | 0.126 |
| Harmony GraphSAGE | D1 | 0.195 | 0.1945898 | 0.195 |
| Harmony GraphSAGE | D2 | 0.499 | 0.4991865 | 0.499 |
| Harmony GraphSAGE | D3 | 0.123 | 0.1233991 | 0.123 |

The archived 0.188 has no retained run record that can be checked against the
current protocol; the replay establishes only that the old cell cannot be
carried forward as a result of this protocol. Because the historical run was
not persisted, the replay does not establish that the old 0.188 was itself a
computational error.

This reanalysis was run and compared on the reproducibility server. The study
authors subsequently checked the revised Table 1 result and accepted the
updated cell. The archived
`code_versions.json` records `n_rotations: 10`, which differs from the replay
`N_ROTATIONS = 3`; do not mix the two configurations.
