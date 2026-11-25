#!/usr/bin/env python3
"""Rebuild DLPFC H5AD inputs from archived MTX/coords/labels intermediates.

Honest provenance note
----------------------
This is a *rebuilt and verified* converter. The original builder script was not
archived; we did not recover it. The script below reconstructs the H5AD schema
observed in the archived inputs and reproduces their content exactly on the
archived intermediates (see verify_rebuilt_h5ad.py).

Input chain (recovered producer scripts, 2026-11-25):
  spatialLIBD spot-level SCE (archived Rdata or a public fetch)
    -> archived dlpfc_<sid>_raw.rds (counts matrix, coords, layer_labels,
       sample_id; original SCE column order, no barcode or gene-ID fields)
      -> dlpfc_<sid>_counts.mtx (genes x spots, spot order preserved; verified
         by column sums against the RDS matrix),
         dlpfc_<sid>_coords.csv (imagerow, imagecol),
         dlpfc_<sid>_labels.csv (layer; blank = unlabelled)
        -> this script rebuilds the AnnData H5AD.

Gene symbols are assigned positionally from a separately checked 10x feature
table. A fresh public SCE has not yet been verified against the archived Rdata.

Gene symbols: the public 10x feature `name` array (identical for all eight
D1/D2 slices), aligned positionally to the MTX gene axis. Duplicated symbols are
disambiguated by appending `-1` to the second occurrence, matching the archived
H5AD var_names exactly (24 features affected).

Spot index: synthetic `spot_{i}_{sid}`, matching the archived H5AD (real
barcodes were not carried into the archived inputs).
Labels: categorical, categories Layer_1..Layer_6 + WM; missing labels kept as NaN.
X: raw UMI counts, CSR, spots x genes, int64.

Outputs are written to a separate directory; archived original H5ADs are never
overwritten.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.io import mmread
from scipy.sparse import csr_matrix

D1D2 = ["151507", "151508", "151509", "151510",
        "151669", "151670", "151671", "151672"]

# Public 10x Spatial DLPFC matrix bucket (per BIB audit2 provenance note).
OFFICIAL_URL_TMPL = (
    "https://spatial-dlpfc.s3.us-east-2.amazonaws.com/h5/"
    "{sid}_filtered_feature_bc_matrix.h5"
)


def load_feature_names(sidecar_path: str | None, official_dir: str | None,
                       sid: str) -> list[str]:
    """Return positional feature symbols, disambiguated with `-1` on dupes."""
    if sidecar_path:
        obj = json.load(open(sidecar_path, encoding="utf-8"))
        names = list(obj["features"]["name"])
        ids = list(obj["features"]["id"])
    else:
        import h5py
        with h5py.File(os.path.join(official_dir, f"{sid}.h5"), "r") as f:
            ids = [x.decode() for x in f["matrix/features/id"][:]]
            names = [x.decode() for x in f["matrix/features/name"][:]]
    seen: dict[str, int] = {}
    out: list[str] = []
    for n in names:
        if n in seen:
            seen[n] += 1
            out.append(f"{n}-1")
        else:
            seen[n] = 1
            out.append(n)
    return ids, out


def build_one(sid: str, data_dir: str, out_dir: str,
               feature_ids: list[str], feature_symbols: list[str]) -> dict:
    mtx_path = os.path.join(data_dir, f"dlpfc_{sid}_counts.mtx")
    coords_path = os.path.join(data_dir, f"dlpfc_{sid}_coords.csv")
    labels_path = os.path.join(data_dir, f"dlpfc_{sid}_labels.csv")

    counts = mmread(mtx_path).tocsr()  # genes x spots
    n_genes, n_spots = counts.shape
    assert n_genes == len(feature_symbols), (
        f"{sid}: MTX genes {n_genes} != feature table {len(feature_symbols)}")

    coords = pd.read_csv(coords_path)
    labels = pd.read_csv(labels_path)["layer"]
    assert len(coords) == n_spots, f"{sid}: coords length {len(coords)}"
    assert len(labels) == n_spots, f"{sid}: labels length {len(labels)}"

    X = counts.T.tocsr().astype(np.int64)  # spots x genes
    obs_names = [f"spot_{i}_{sid}" for i in range(n_spots)]
    canonical = ["Layer_1", "Layer_2", "Layer_3", "Layer_4",
                 "Layer_5", "Layer_6", "WM"]
    observed = set(labels.dropna())
    cats = [c for c in canonical if c in observed]
    label_cat = pd.Categorical(labels, categories=cats)

    adata = sc.AnnData(
        X=X,
        obs=pd.DataFrame({"layer_guess_reordered": label_cat}, index=obs_names),
        var=pd.DataFrame(index=feature_symbols),
        obsm={"spatial": coords[["imagerow", "imagecol"]].values.astype("float32")},
    )

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"dlpfc_{sid}.h5ad")
    adata.write_h5ad(out_path)
    return {"id": sid, "n_spots": n_spots, "n_genes": n_genes,
            "nnz": int(X.nnz), "total_counts": int(X.sum()),
            "out_path": out_path}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True,
                    help="Directory with dlpfc_<sid>_{counts.mtx,coords.csv,labels.csv}")
    ap.add_argument("--out-dir", required=True,
                    help="Output directory for rebuilt H5ADs (originals untouched)")
    ap.add_argument("--sidecar", help="JSON sidecar with public feature id/name table")
    ap.add_argument("--official-dir", help="Dir with public <sid>.h5 matrices (if no sidecar)")
    ap.add_argument("--sce-gene-ids", help="Ordered gene IDs from public_sce_to_intermediates.R; verify against the feature sidecar")
    ap.add_argument("--samples", nargs="*", default=D1D2)
    ap.add_argument("--report", help="Write build report JSON to this path")
    args = ap.parse_args()

    # Feature table is identical across the eight slices; load once from first
    # available source.
    sid0 = args.samples[0]
    feature_ids, feature_symbols = load_feature_names(
        args.sidecar, args.official_dir, sid0)
    if args.sce_gene_ids:
        with open(args.sce_gene_ids, encoding="utf-8") as handle:
            sce_gene_ids = [line.rstrip("\n") for line in handle]
        if sce_gene_ids != feature_ids:
            raise ValueError("SCE gene order/IDs differ from the 10x feature sidecar")

    rows = []
    for sid in args.samples:
        info = build_one(sid, args.data_dir, args.out_dir,
                         feature_ids, feature_symbols)
        print(f"BUILT {sid}: {info['n_spots']} spots x {info['n_genes']} genes, "
              f"nnz={info['nnz']}, total={info['total_counts']}")
        rows.append(info)

    report = {"converter": "dlpfc_mtx_to_h5ad.py",
              "note": "Rebuilt-and-verified converter; original builder was not archived.",
              "official_url_template": OFFICIAL_URL_TMPL,
              "features_shared_across_samples": True,
              "files": rows}
    if args.report:
        json.dump(report, open(args.report, "w", encoding="utf-8"), indent=2)
    print(f"\nWrote {len(rows)} rebuilt H5ADs to {args.out_dir}")


if __name__ == "__main__":
    main()
