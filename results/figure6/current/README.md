# Current manuscript Figure 6

The current 7 December 2026 manuscript uses the 12 pair records in `figure6_current_paired_records.csv` and 111 lower-level observations in `figure6_current_detail.csv`. The two files in `records_src/` are the archived result JSONs; `entry/` contains the training and alignment code. The GCN-AE runner imports the symmetric union-kNN implementation from `entry/union_graph.py`. Historical files in the parent `results/figure6/` directory are not the current figure's sources.

PCA has one deterministic fit and 10 rotations per pair (30 rows). Random projection, GCN-AE and VAE each have three seeds and three rotations per pair (27 rows each). Means and sample SD are calculated across the three pair-level summaries, matching the figure caption. Auto and Oracle use centered numerical-SVD Procrustes without ZCA and a fixed common-class target mask.

Run `python results/figure6/current/verify_figure6_current.py` from any working directory to check the archived JSON against the reported means. Run `python results/figure6/current/entry/test_union_graph.py` to test the graph implementation. The entry points need the four D3 H5AD inputs and the original training dependencies for a complete refit; set `DATA_DIR`, `OUT_DIR` and `OUT_JSON` as needed. The archived checks are not a fresh training run.
