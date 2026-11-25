#!/usr/bin/env python3
"""Verify a rebuilt D3 H5AD against the archived original.

Compares shape, obs order/names/labels (including NaN positions and categories),
var names, X elementwise (sparse; nnz, total, max abs diff), obsm['spatial'],
and per-spot/per-gene totals. The processed slots `X_C2L`, `X_scVI`, `CN_order`
are expected to be absent from the rebuilt object and are listed separately;
they are not treated as content mismatches.

Usage:
  python3 verify_d3_rebuilt_h5ad.py --archived <archived.h5ad> \
      --rebuilt <rebuilt.h5ad> [--report out.json]
"""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import csr_matrix

warnings.filterwarnings("ignore")

PROCESSED_SLOTS = {
    "obsm": ["X_C2L", "X_scVI"],
    "uns": ["CN_order"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archived", required=True)
    ap.add_argument("--rebuilt", required=True)
    ap.add_argument("--report", default=None)
    a = ap.parse_args()

    arch = sc.read_h5ad(a.archived)
    reb = sc.read_h5ad(a.rebuilt)

    Xa, Xb = csr_matrix(arch.X), csr_matrix(reb.X)
    diff = Xa - Xb
    nan_a = pd.isna(arch.obs["layer_guess_reordered"].values)
    nan_b = pd.isna(reb.obs["layer_guess_reordered"].values)
    both = ~nan_a & ~nan_b

    rep = {
        "archived": a.archived,
        "rebuilt": a.rebuilt,
        "shape_equal": list(arch.shape) == list(reb.shape),
        "obs_names_equal_ordered": list(arch.obs_names) == list(reb.obs_names),
        "var_names_equal": list(arch.var_names) == list(reb.var_names),
        "obs_columns_equal": list(arch.obs.columns) == list(reb.obs.columns),
        "labels_equal": bool(
            (nan_a == nan_b).all()
            and (arch.obs["layer_guess_reordered"].astype(str).values[both]
                 == reb.obs["layer_guess_reordered"].astype(str).values[both]).all()),
        "label_categories_equal": list(
            arch.obs["layer_guess_reordered"].cat.categories) == list(
            reb.obs["layer_guess_reordered"].cat.categories),
        "nan_label_positions_equal": bool((nan_a == nan_b).all()),
        "spatial_maxdiff": float(np.abs(arch.obsm["spatial"] - reb.obsm["spatial"]).max()),
        "spatial_dtype_equal": str(arch.obsm["spatial"].dtype) == str(
            reb.obsm["spatial"].dtype),
        "x_nnz_diff": int((Xa != Xb).nnz),
        "x_maxdiff": float(np.abs(diff).max()),
        "x_nnz_arch": int(Xa.nnz),
        "x_nnz_rebuilt": int(Xb.nnz),
        "x_sum_arch": int(Xa.sum()),
        "x_sum_rebuilt": int(Xb.sum()),
        "x_dtype_arch": str(Xa.dtype),
        "x_dtype_rebuilt": str(Xb.dtype),
        "spot_totals_equal": bool(np.allclose(
            np.asarray(Xa.sum(axis=1)).ravel(),
            np.asarray(Xb.sum(axis=1)).ravel())),
        "gene_totals_equal": bool(np.allclose(
            np.asarray(Xa.sum(axis=0)).ravel(),
            np.asarray(Xb.sum(axis=0)).ravel())),
    }

    rep["processed_slots"] = {}
    for group, keys in PROCESSED_SLOTS.items():
        src = getattr(arch, group)
        dst = getattr(reb, group)
        rep["processed_slots"][group] = {
            k: {"in_archived": k in src, "in_rebuilt": k in dst} for k in keys
        }
    rep["rebuilt_extra_obsm"] = sorted(set(reb.obsm.keys()) - set(arch.obsm.keys()))
    rep["rebuilt_extra_uns"] = sorted(set(reb.uns.keys()) - set(arch.uns.keys()))

    rep["content_match"] = all([
        rep["shape_equal"], rep["obs_names_equal_ordered"], rep["var_names_equal"],
        rep["obs_columns_equal"], rep["labels_equal"], rep["label_categories_equal"],
        rep["nan_label_positions_equal"], rep["spatial_maxdiff"] == 0.0,
        rep["x_nnz_diff"] == 0, rep["x_maxdiff"] == 0.0,
        rep["spot_totals_equal"], rep["gene_totals_equal"]])

    print(json.dumps(rep, indent=1))
    if a.report:
        json.dump(rep, open(a.report, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
