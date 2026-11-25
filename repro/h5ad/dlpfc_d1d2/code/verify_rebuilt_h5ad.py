#!/usr/bin/env python3
"""Verify rebuilt DLPFC H5ADs against the archived original inputs.

Checks (per slice, D1/D2 eight slices):
  * matrix shape and CSR layout
  * X elementwise equality (raw UMI counts; nnz, total, max abs diff)
  * gene (var) order and spot (obs) index order, exact string match
  * layer labels exact, including the missing-label (NaN) positions
  * obsm['spatial'] coordinates allclose (float32)
  * per-spot and per-gene count totals equal

Content equality does NOT imply identical bytes: H5AD container metadata and
compression may differ, so rebuilt-file SHA256 is expected to differ from the
archived original. Original SHA256 is read from the repository input manifest
for reference only.
"""
import argparse
import hashlib
import json
import os

import h5py
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import csr_matrix

D1D2 = ["151507", "151508", "151509", "151510",
        "151669", "151670", "151671", "151672"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_h5ad(path: str):
    return sc.read_h5ad(path)


def compare_one(sid: str, orig_path: str, rebuilt_path: str,
                manifest_row: dict | None) -> dict:
    a = load_h5ad(orig_path)
    b = load_h5ad(rebuilt_path)
    res: dict = {"id": sid}

    res["shape_orig"] = list(a.shape)
    res["shape_rebuilt"] = list(b.shape)
    res["shape_equal"] = a.shape == b.shape

    # X equality
    Xa, Xb = csr_matrix(a.X), csr_matrix(b.X)
    diff = (Xa != Xb)
    res["x_dtype_orig"] = str(Xa.dtype)
    res["x_dtype_rebuilt"] = str(Xb.dtype)
    res["nnz_orig"] = int(Xa.nnz)
    res["nnz_rebuilt"] = int(Xb.nnz)
    res["nnz_equal"] = Xa.nnz == Xb.nnz
    res["nnz_of_difference"] = int(diff.nnz)
    res["total_orig"] = float(Xa.sum())
    res["total_rebuilt"] = float(Xb.sum())
    res["x_equal"] = diff.nnz == 0

    # Order / names
    res["var_names_equal"] = list(a.var_names) == list(b.var_names)
    res["obs_names_equal"] = list(a.obs_names) == list(b.obs_names)

    # Labels incl NaN mask (compare as plain strings; categoricals with
    # different category sets cannot be compared directly).
    la = a.obs["layer_guess_reordered"].astype(str).values
    lb = b.obs["layer_guess_reordered"].astype(str).values
    nan_a = pd.isna(a.obs["layer_guess_reordered"].values)
    nan_b = pd.isna(b.obs["layer_guess_reordered"].values)
    res["label_nan_positions_equal"] = bool((nan_a == nan_b).all())
    both = ~nan_a & ~nan_b
    res["labels_equal"] = bool((nan_a == nan_b).all() and (la[both] == lb[both]).all())
    res["label_categories_equal"] = (
        list(a.obs["layer_guess_reordered"].cat.categories)
        == list(b.obs["layer_guess_reordered"].cat.categories))

    # Spatial
    sa, sb = a.obsm["spatial"], b.obsm["spatial"]
    res["spatial_shape_equal"] = list(sa.shape) == list(sb.shape)
    res["spatial_allclose"] = bool(np.allclose(sa, sb, atol=1e-6))

    # Totals per spot / per gene
    res["spot_totals_equal"] = bool(
        np.allclose(np.asarray(Xa.sum(axis=1)).ravel(),
                    np.asarray(Xb.sum(axis=1)).ravel()))
    res["gene_totals_equal"] = bool(
        np.allclose(np.asarray(Xa.sum(axis=0)).ravel(),
                    np.asarray(Xb.sum(axis=0)).ravel()))

    # Hashes (content match expected; byte/SHA difference expected)
    res["sha256_orig"] = sha256_file(orig_path)
    res["sha256_rebuilt"] = sha256_file(rebuilt_path)
    res["sha256_equal"] = res["sha256_orig"] == res["sha256_rebuilt"]
    if manifest_row:
        res["manifest_sha256_orig"] = manifest_row["sha256"]
        res["orig_matches_manifest"] = res["sha256_orig"] == manifest_row["sha256"]

    res["content_match"] = all([
        res["shape_equal"], res["x_equal"], res["nnz_equal"],
        res["var_names_equal"], res["obs_names_equal"], res["labels_equal"],
        res["label_nan_positions_equal"], res["label_categories_equal"],
        res["spatial_shape_equal"], res["spatial_allclose"],
        res["spot_totals_equal"], res["gene_totals_equal"]])
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--orig-dir", required=True, help="Archived original H5AD dir")
    ap.add_argument("--rebuilt-dir", required=True, help="Rebuilt H5AD dir")
    ap.add_argument("--manifest", help="Repo paper1_input_manifest.json (optional)")
    ap.add_argument("--samples", nargs="*", default=D1D2)
    ap.add_argument("--report", required=True, help="Write verification JSON")
    args = ap.parse_args()

    manifest = {}
    if args.manifest and os.path.isfile(args.manifest):
        obj = json.load(open(args.manifest, encoding="utf-8"))
        manifest = {str(r["id"]): r for r in obj["files"]}

    rows = []
    for sid in args.samples:
        orig = os.path.join(args.orig_dir, f"dlpfc_{sid}.h5ad")
        rebuilt = os.path.join(args.rebuilt_dir, f"dlpfc_{sid}.h5ad")
        r = compare_one(sid, orig, rebuilt, manifest.get(sid))
        rows.append(r)
        print(f"{sid}: content_match={r['content_match']} "
              f"X_equal={r['x_equal']} var={r['var_names_equal']} "
              f"obs={r['obs_names_equal']} labels={r['labels_equal']} "
              f"spatial={r['spatial_allclose']} sha_equal={r['sha256_equal']}")

    summary = {"all_content_match": all(r["content_match"] for r in rows),
               "note": "Content verified against archived originals; rebuilt SHA "
                       "is expected to differ (container/compression), not a provenance claim.",
               "files": rows}
    json.dump(summary, open(args.report, "w", encoding="utf-8"), indent=2)
    print("\nALL CONTENT MATCH:", summary["all_content_match"])


if __name__ == "__main__":
    main()
