#!/usr/bin/env python3
"""D3 ordered-barcode export and row-order provenance analysis.

Per archived D3 slice (151673-151676):
  1. Export the archived spot sequence (barcode, layer, coords, per-spot counts)
     to a CSV in archived row order. This CSV is the row-order template needed to
     rebuild an H5AD whose spot sequence matches the archived file.
  2. Assemble the equivalent per-barcode input from public sources (official 10x
     filtered h5, LIBD label map, public positions) and verify X/labels/coords
     match the archived file on a barcode-aligned basis.
  3. Test whether any public-derived candidate order reproduces the archived
     sequence: official h5 order, label-map file order, positions file order,
     lexicographic barcode order, spatial (row, col) sort, Banksy raw matrix
     order (where available).

Boundary: the archived internal spot order cannot be reconstructed from public
sources if none of the candidates matches; the archived barcode-order CSV itself
is then the only row-order reference. Content equality is assessed per barcode
and does not depend on row order.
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
from scipy.stats import spearmanr

D3 = ["151673", "151674", "151675", "151676"]
LAYER_MAP = {"L1": "Layer_1", "L2": "Layer_2", "L3": "Layer_3",
             "L4": "Layer_4", "L5": "Layer_5", "L6": "Layer_6", "WM": "WM"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_official(h5_path):
    with h5py.File(h5_path, "r") as f:
        bar = [x.decode() for x in f["matrix/barcodes"][:]]
        M = csc_matrix((f["matrix/data"][:], f["matrix/indices"][:],
                        f["matrix/indptr"][:]),
                       shape=tuple(f["matrix/shape"])).T.tocsr()
    return bar, M


def order_metrics(archived, candidate):
    """archived/candidate: barcode lists sharing the same set."""
    pos = {b: i for i, b in enumerate(candidate)}
    ranks_a = np.arange(len(archived))
    ranks_c = np.array([pos[b] for b in archived])
    exact = float(np.mean(ranks_a == ranks_c))
    rho = float(spearmanr(ranks_a, ranks_c).statistic)
    return {"exact_position_match": exact, "spearman_rho": rho}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad-dir", required=True)
    ap.add_argument("--official-dir", required=True)
    ap.add_argument("--positions-dir", required=True)
    ap.add_argument("--map-tsv", required=True)
    ap.add_argument("--banksy-h5", default=None,
                    help="Optional Banksy raw matrix h5 (151673)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    bmap = pd.read_csv(args.map_tsv, sep="\t", header=None,
                       names=["barcode", "sample", "layer"])
    report = {"note": "", "files": []}

    for sid in D3:
        a = sc.read_h5ad(os.path.join(args.h5ad_dir, f"dlpfc_{sid}.h5ad"))
        arch_obs = list(a.obs_names)
        # Archived D3 obs names carry a `-<sid>` suffix; public sources use the
        # plain 10x barcode. Strip it for barcode-aligned joins.
        suffix = "-" + sid
        arch_bar = [b[:-len(suffix)] if b.endswith(suffix) else b for b in arch_obs]
        arch_set = set(arch_bar)

        off_bar, M = load_official(os.path.join(args.official_dir, f"{sid}.h5"))
        off_idx = {b: k for k, b in enumerate(off_bar)}

        sub = bmap[bmap["sample"].astype(str) == sid].set_index("barcode")
        pos = pd.read_csv(os.path.join(args.positions_dir, f"tissue_positions_{sid}.txt"),
                          header=None,
                          names=["barcode", "in_tissue", "row", "col", "pr", "pc"]
                          ).set_index("barcode")

        # 1. archived ordered-barcode CSV
        totals = np.asarray(a.X.sum(1)).ravel()
        ngene = np.asarray((a.X > 0).sum(1)).ravel()
        csv_df = pd.DataFrame({
            "archived_row": np.arange(a.n_obs),
            "archived_obs_name": arch_obs,
            "barcode": arch_bar,
            "layer_guess_reordered": a.obs["layer_guess_reordered"].astype(str).values,
            "spatial_col": a.obsm["spatial"][:, 0],
            "spatial_row": a.obsm["spatial"][:, 1],
            "total_counts": totals.astype(np.int64),
            "n_genes": ngene.astype(np.int64),
            "official_h5_row": [off_idx[b] for b in arch_bar],
        })
        csv_path = os.path.join(args.out_dir, f"d3_ordered_barcodes_{sid}.csv")
        csv_df.to_csv(csv_path, index=False)

        # 2. barcode-aligned rebuilt-input content check
        rows_idx = [off_idx[b] for b in arch_bar]
        subM = M[rows_idx]
        x_nnz_diff = int((subM != a.X).nnz)
        x_maxdiff = float(abs(subM - a.X).max())
        lab = dict(zip(arch_bar, a.obs["layer_guess_reordered"].astype(str)))
        lab_mism = [b for b in arch_bar if lab[b] != LAYER_MAP[sub.loc[b, "layer"]]]
        p = pos.loc[arch_bar]
        d_cr = float(np.abs(a.obsm["spatial"] - p[["pc", "pr"]].values).max())

        # 3. candidate orders restricted to archived set
        pp = pos.loc[arch_bar]
        candidates = {
            "official_h5": [b for b in off_bar if b in arch_set],
            "label_map_file": [b for b in sub.index if b in arch_set],
            "positions_file": [b for b in pos.index if b in arch_set],
            "lexicographic": sorted(arch_bar),
            "spatial_row_col": [b for _, b in sorted(
                zip(zip(pp["row"].values, pp["col"].values), arch_bar))],
        }
        if args.banksy_h5 and sid == "151673":
            with h5py.File(args.banksy_h5, "r") as f:
                bk = [x.decode() for x in f["matrix/barcodes"][:]]
            candidates["banksy_raw_matrix"] = [b for b in bk if b in arch_set]

        order = {name: order_metrics(arch_bar, cand)
                 for name, cand in candidates.items()}
        exact_match = [k for k, v in order.items()
                       if v["exact_position_match"] == 1.0]

        report["files"].append({
            "id": sid,
            "n_archived": a.n_obs,
            "ordered_barcode_csv": os.path.basename(csv_path),
            "ordered_barcode_csv_sha256": sha256_file(csv_path),
            "rebuilt_input_check": {
                "x_nnz_diff": x_nnz_diff,
                "x_max_abs_diff": x_maxdiff,
                "label_mismatch": len(lab_mism),
                "coord_maxdiff_col_row": d_cr,
            },
            "candidate_order_metrics": order,
            "exact_order_match_candidates": exact_match,
            "order_reconstructable_from_public": bool(exact_match),
        })

    report["note"] = (
        "If order_reconstructable_from_public is false for a slice, public sources "
        "cannot reproduce its archived spot sequence; the archived ordered-barcode CSV "
        "is the only row-order reference. Per-barcode X/labels/coords still match the "
        "public sources as recorded in rebuilt_input_check.")
    out_json = os.path.join(args.out_dir, "d3_order_analysis.json")
    json.dump(report, open(out_json, "w", encoding="utf-8"), indent=2)
    for r in report["files"]:
        print(r["id"], "exact:", r["exact_order_match_candidates"],
              "x_diff:", r["rebuilt_input_check"]["x_nnz_diff"],
              "lab_mism:", r["rebuilt_input_check"]["label_mismatch"],
              "coord:", r["rebuilt_input_check"]["coord_maxdiff_col_row"])


if __name__ == "__main__":
    main()
