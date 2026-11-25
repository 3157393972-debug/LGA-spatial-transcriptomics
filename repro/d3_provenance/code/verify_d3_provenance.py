#!/usr/bin/env python3
"""D3 (151673-151676) provenance verification against explicit public sources.

Checks, per slice, barcode-aligned against the archived D3 H5AD:
  * counts == public 10x filtered_feature_bc_matrix.h5 on the retained subset
  * retained spot set == LIBD manual layer-annotation map barcode set
  * labels match the map (Lk -> Layer_k), zero mismatch
  * spatial coords match tissue_positions_list fullres columns, axis order
    [pxl_col, pxl_row] (swapped relative to the standard row,col layout)
  * var gene symbols match the shared public feature table with `-1` dedup

Row (spot) order in the archived H5AD does not match the official matrix order,
the map order, sorted barcodes, Banksy raw matrix order, or spatial sorts; the
upstream object that imposed that order was not located. Content is verified
per barcode; order is not reconstructed.

Public sources
--------------
* Counts: https://spatial-dlpfc.s3.us-east-2.amazonaws.com/h5/<ID>_filtered_feature_bc_matrix.h5
* Annotation map: https://github.com/prabhakarlab/Banksy_py (data/DLPFC/
  barcode_level_layer_map.tsv; redistributed LIBD HumanPilot/spatialLIBD layer
  guesses). Local copy SHA256 recorded in the report.
* Positions: same repo, data/DLPFC/<ID>/tissue_positions_list.txt (10x spatial
  folder export).
"""
import argparse
import hashlib
import json
import os

import h5py
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import csc_matrix

D3 = ["151673", "151674", "151675", "151676"]
LAYER_MAP = {"L1": "Layer_1", "L2": "Layer_2", "L3": "Layer_3",
             "L4": "Layer_4", "L5": "Layer_5", "L6": "Layer_6", "WM": "WM"}


def vhash(row):
    i, j = row.nonzero()
    return hashlib.sha256(np.concatenate([i, j]).tobytes()).hexdigest()[:16]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5ad-dir", required=True)
    ap.add_argument("--official-dir", required=True, help="Public filtered h5 per sample")
    ap.add_argument("--positions-dir", required=True, help="tissue_positions_<sid>.txt")
    ap.add_argument("--map-tsv", required=True)
    ap.add_argument("--sidecar", required=True, help="Feature id/name sidecar JSON")
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    feat = json.load(open(args.sidecar, encoding="utf-8"))["features"]["name"]
    seen, var_names = {}, []
    for n in feat:
        if n in seen:
            seen[n] += 1
            var_names.append(f"{n}-1")
        else:
            seen[n] = 1
            var_names.append(n)

    bmap = pd.read_csv(args.map_tsv, sep="\t", header=None,
                       names=["barcode", "sample", "layer"])
    rows = []
    for sid in D3:
        a = sc.read_h5ad(os.path.join(args.h5ad_dir, f"dlpfc_{sid}.h5ad"))
        with h5py.File(os.path.join(args.official_dir, f"{sid}.h5"), "r") as f:
            bar = [x.decode() for x in f["matrix/barcodes"][:]]
            M = csc_matrix((f["matrix/data"][:], f["matrix/indices"][:],
                            f["matrix/indptr"][:]),
                           shape=tuple(f["matrix/shape"])).T.tocsr()
        off = {vhash(M[k]): bar[k] for k in range(M.shape[0])}
        h5_bar = [off[vhash(r)] for r in a.X]
        assert all(h5_bar), f"{sid}: unmatched row"

        sub = bmap[bmap["sample"].astype(str) == sid].set_index("barcode")
        h5_set, map_set, off_set = set(h5_bar), set(sub.index), set(bar)

        # Counts equality on retained subset, aligned by barcode
        off_idx = {b: k for k, b in enumerate(bar)}
        rows_idx = [off_idx[b] for b in h5_bar]
        subM = M[rows_idx]
        diff = (subM != a.X).nnz

        # Labels
        h5_lab = dict(zip(h5_bar, a.obs["layer_guess_reordered"].astype(str)))
        lab_mism = [b for b in h5_set
                    if h5_lab[b] != LAYER_MAP[sub.loc[b, "layer"]]]

        # Coords, both axis orders
        pos = pd.read_csv(os.path.join(args.positions_dir, f"tissue_positions_{sid}.txt"),
                          header=None,
                          names=["barcode", "in_tissue", "row", "col", "pr", "pc"]).set_index("barcode")
        p = pos.loc[h5_bar]
        xy = a.obsm["spatial"]
        d_rc = float(np.abs(xy - p[["pr", "pc"]].values).max())
        d_cr = float(np.abs(xy - p[["pc", "pr"]].values).max())

        rows.append({
            "id": sid,
            "n_archived": a.n_obs,
            "n_official": len(bar),
            "n_map": len(map_set),
            "h5ad_set_equals_map": h5_set == map_set,
            "h5ad_only_in_map": sorted(h5_set - map_set),
            "map_only_in_h5ad": sorted(map_set - h5_set),
            "official_not_in_map": len(off_set - map_set),
            "x_nnz_diff": int(diff),
            "x_max_abs_diff": float(abs(subM - a.X).max()),
            "label_mismatch": len(lab_mism),
            "coord_maxdiff_row_col": d_rc,
            "coord_maxdiff_col_row": d_cr,
            "coord_axis_order": "col,row" if d_cr < d_rc else "row,col",
            "all_in_tissue": bool((p["in_tissue"] == 1).all()),
            "var_names_equal": list(a.var_names) == var_names,
            "positions_sha256": sha256_file(
                os.path.join(args.positions_dir, f"tissue_positions_{sid}.txt")),
        })

    report = {
        "note": "D3 content verified per barcode against explicit public sources; "
                "archived spot order not reconstructed (upstream object unlocated).",
        "map_sha256": sha256_file(args.map_tsv),
        "files": rows,
    }
    json.dump(report, open(args.report, "w", encoding="utf-8"), indent=2)
    for r in rows:
        print(r["id"], "set_eq:", r["h5ad_set_equals_map"], "x_diff:", r["x_nnz_diff"],
              "lab_mism:", r["label_mismatch"], "coord:", r["coord_axis_order"],
              "maxdiff:", min(r["coord_maxdiff_row_col"], r["coord_maxdiff_col_row"]),
              "var:", r["var_names_equal"])


if __name__ == "__main__":
    main()
