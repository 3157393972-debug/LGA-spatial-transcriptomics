# Figure 6 cross-representation archived results

- `cross_method_lga_results.json`, `cross_method_gcn_results.json`,
  `vae_lga_results.json` — archived result records for the LGA, GCN-AE and VAE
  paradigms.
- Entry scripts are in `src/historical/figure6/`. The scripts read the DLPFC
  H5AD inputs and do not access the D3 processed slots `X_C2L`, `X_scVI` or
  `CN_order`; those slots are not required inputs for this analysis.
- `data.py` in the same directory is the shared historical data module
  (`preprocess_st_adata`, `build_spatial_weighted_graph`) imported by
  `cross_method_lga.py` and `cross_method_gcn_v2.py`. Provenance: archived
  server copy `/root/autodl-tmp/j/data.py`, SHA256
  `e83d717d0679f378fb8db0aaf453efd6c70fb339d783e1140e8d5a2f38651c43`
  (identical to `/root/autodl-tmp/j/tdreg_final/code/data.py`). The archived
  scripts hardcode `sys.path.insert(0, '/root/autodl-tmp/j')`; in the release
  archive the module ships alongside the scripts for offline inspection.

Alignment protocol for this figure: no covariance whitening is applied in any
of the four paradigms (PCA, random projection, GCN-AE, VAE); Procrustes
completion is the numerical SVD solution (`U@Vt`), not the minimum-change
completion used in the independent-section Table S8–S9 reanalysis.

Figure 6 v2 per-seed detail was not archived; the archived JSONs retain the
published aggregate records. Historical run logs ship in the release archive.
