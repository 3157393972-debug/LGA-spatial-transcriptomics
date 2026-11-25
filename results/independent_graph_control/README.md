# Independent GraphSAGE graph-rule control

This is the corrected 20 November matched experiment on three predetermined adjacent-section pairs (151507→151508, 151669→151670, 151673→151674), seeds 42/123/456, k=10 and 500 epochs. Only the within-section graph rule changes between historical index-dependent construction and symmetrized union-kNN. The first union-kNN run contained an incorrect weight for reverse-only edges and was withdrawn; **only this corrected package is used in the revision**.

`code/graph_rule_sensitivity_corrected.py` implements both rules and P1 fixed-neighbor/P2 stable-ID tie-controlled spot-order tests. `code/test_graph_rule_corrected.py` has two regression checks. `results/permutation_tests.json` gives all six per-section tests; P2 neighbor recovery and union graph Jaccard are 1.0, whereas historical-graph Jaccard is about 0.950–0.965. `results/graph_stats.csv` records connectivity and edge counts; `results/pair_lt.csv` and eighteen per-pair/seed/rule JSONs record downstream stages. The independent-arm graph control used numerical-SVD completion and is distinct from Table S8 minimum-change ablation and from the paired-training graph control.

To rerun on the verified DLPFC H5AD inputs (training requires an appropriate PyTorch/Scanpy environment):

```bash
python results/independent_graph_control/code/graph_rule_sensitivity_corrected.py \
  --data-dir /path/to/dlpfc --output outputs/independent_graph_control \
  --seeds 42 123 456 --epochs 500 --k 10
python results/independent_graph_control/code/test_graph_rule_corrected.py
```

The saved result records are a matched sensitivity analysis, not an exact replay of every historical figure value. The SHA-256 list covers the preserved code and result files in this directory.
