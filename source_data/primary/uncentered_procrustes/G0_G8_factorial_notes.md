# G0–G8 factorial table from frozen Protocol v2 assets (original AutoDL host)

- Scope: 27 frozen pair-seed groups x 10 frozen source orthogonal rotations = 270 rotation-level observations per arm.
- Evaluation: identical frozen common-class target mask, source-to-target nearest-neighbor cosine LT.
- No retraining. No historical file overwritten.
- Host: 2.2.6 numpy; original AutoDL environment that produced the frozen Protocol v2 report.
- Procrustes-only (G3/G4) = raw group-centroid SVD with no centering and no ZCA.
- G6 = P4 Oracle. G8 = P2 Oracle. Same evaluation protocol, different preprocessing/alignment.
- Anchored arms G0/G2/G5/G6/G7/G8 match `posthoc_out/primary_v2_rotation_level.csv`; max absolute difference = 0.000e+00.

| Group | Centering | ZCA | Procrustes | Mode | Mean LT |
|---|---|---|---|---|---:|
| G0 | no | no | no | none | 0.2094 |
| G1 | yes | no | no | none | 0.2375 |
| G2 | yes | yes | no | none | 0.2390 |
| G3 | no | no | yes | auto | 0.5382 |
| G4 | no | no | yes | oracle | 0.5875 |
| G5 | yes | no | yes | auto | 0.5354 |
| G6 | yes | no | yes | oracle | 0.5764 |
| G7 | yes | yes | yes | auto | 0.4594 |
| G8 | yes | yes | yes | oracle | 0.5603 |
