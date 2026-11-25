#!/usr/bin/env python3
"""Rebuilt-and-verified D3 H5AD builder from public sources + archived order template.

Honest provenance note
----------------------
The original D3 writer was not archived and is not claimed to be recovered. This
entry reconstructs the archived D3 schema that can be rebuilt from public sources:

  public 10x filtered_feature_bc_matrix.h5 (counts)
    + LIBD barcode-level layer map (labels)
    + public tissue_positions_list.txt (fullres coords, axis [pxl_col, pxl_row])
    + shared 10x feature table (gene symbols, `-1` duplicate disambiguation)
    + minimal archived-order barcode CSV (row order; no labels or coordinates)

The archived D3 H5AD also carries processed slots `obsm['X_C2L']`,
`obsm['X_scVI']` and `uns['CN_order']` from an unarchived cell2location/scVI
pipeline. They are NOT regenerated here; the verifier reports them as expected-absent.

Usage:
  python3 d3_public_to_h5ad.py \
    --official-h5 <sid>.h5 --map-tsv barcode_level_layer_map.tsv \
    --positions-txt tissue_positions_<sid>.txt --feature-json dlpfc_feature_names.json \
    --ordered-csv d3_ordered_barcodes_<sid>.csv --sample-id <sid> --out <out.h5ad>
"""
import argparse
import json
import os

import h5py
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import csc_matrix

LAYER_MAP = {"L1": "Layer_1", "L2": "Layer_2", "L3": "Layer_3",
             "L4": "Layer_4", "L5": "Layer_5", "L6": "Layer_6", "WM": "WM"}
CANONICAL = ["Layer_1", "Layer_2", "Layer_3", "Layer_4",
             "Layer_5", "Layer_6", "WM"]


def load_official(h5_path):
    with h5py.File(h5_path, "r") as f:
        bar = [x.decode() for x in f["matrix/barcodes"][:]]
        M = csc_matrix((f["matrix/data"][:], f["matrix/indices"][:],
                        f["matrix/indptr"][:]),
                       shape=tuple(f["matrix/shape"])).T.tocsr()
    return bar, M


def dedup_symbols(names):
    seen, out = {}, []
    for n in names:
        if n in seen:
            seen[n] += 1
            out.append(f"{n}-1")
        else:
            seen[n] = 1
            out.append(n)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--official-h5", required=True)
    ap.add_argument("--map-tsv", required=True)
    ap.add_argument("--positions-txt", required=True)
    ap.add_argument("--feature-json", required=True)
    ap.add_argument("--ordered-csv", required=True,
                    help="Archived-order barcode list exported from the archived H5AD")
    ap.add_argument("--sample-id", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sid = args.sample_id
    order = pd.read_csv(args.ordered_csv)
    barcodes = order["barcode"].tolist()
    obs_names = (order["archived_obs_name"].tolist()
                 if "archived_obs_name" in order.columns
                 else [f"{b}-{sid}" for b in barcodes])

    off_bar, M = load_official(args.official_h5)
    off_idx = {b: k for k, b in enumerate(off_bar)}
    missing = [b for b in barcodes if b not in off_idx]
    assert not missing, f"{sid}: barcodes absent from official h5: {missing[:5]}"
    X = M[[off_idx[b] for b in barcodes]].astype(np.float32)

    feat = json.load(open(args.feature_json, encoding="utf-8"))
    var_names = dedup_symbols(list(feat["features"]["name"]))

    bmap = pd.read_csv(args.map_tsv, sep="\t", header=None,
                       names=["barcode", "sample", "layer"])
    sub = bmap[bmap["sample"].astype(str) == sid].set_index("barcode")
    labels = [LAYER_MAP[sub.loc[b, "layer"]] for b in barcodes]
    # Cross-check against the archived label carried in the order template.
    if "layer_guess_reordered" in order.columns:
        arch_lab = order["layer_guess_reordered"].astype(str).tolist()
        mism = [(b, a, n) for b, a, n in zip(barcodes, arch_lab, labels) if a != n]
        assert not mism, f"{sid}: label mismatch vs archived CSV: {mism[:5]}"
    # Archived D3 label categorical retains the full canonical level set; keep
    # all seven levels so category order/set matches the archived schema.
    label_cat = pd.Categorical(labels, categories=CANONICAL)

    pos = pd.read_csv(args.positions_txt, header=None,
                      names=["barcode", "in_tissue", "row", "col", "pr", "pc"]
                      ).set_index("barcode")
    p = pos.loc[barcodes]
    spatial = p[["pc", "pr"]].values.astype(np.int64)

    adata = sc.AnnData(
        X=X,
        obs=pd.DataFrame({"layer_guess_reordered": label_cat}, index=obs_names),
        var=pd.DataFrame(index=var_names),
        obsm={"spatial": spatial},
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    adata.write_h5ad(args.out)
    print(f"BUILT {sid}: {adata.n_obs} spots x {adata.n_vars} genes, "
          f"nnz={adata.X.nnz}, total={int(adata.X.sum())} -> {args.out}")


if __name__ == "__main__":
    main()
