#!/usr/bin/env python3
"""Rebuilt-and-verified converter: 10x Visium spatial package -> H5AD (mouse sagittal).

This converter was reconstructed from the archived H5AD schema; the original builder
script was NOT archived and is not claimed to be recovered. Verified content match
against archived `sagittal_anterior.h5ad` / `sagittal_posterior.h5ad` (X, obs, var,
obsm['spatial'], embedded images, scalefactors, metadata); rebuilt file SHA256 differs
from the archived container because HDF5 writes are not byte-deterministic here.

Recipe (matches observed archived schema):
  1. sc.read_visium(<visium_dir>)  # filtered_feature_bc_matrix.h5 + spatial/
  2. var_names_make_unique()       # -1/-2/... suffix on repeated gene symbols
  3. write H5AD

Usage:
  python3 mouse_visium_to_h5ad.py --visium-dir <dir> --out <out.h5ad>
"""
import argparse
import warnings

import scanpy as sc

warnings.filterwarnings("ignore")


def convert(visium_dir: str, out_path: str) -> sc.AnnData:
    adata = sc.read_visium(visium_dir)
    adata.var_names_make_unique()
    sc.write(out_path, adata)
    return adata


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--visium-dir", required=True,
                   help="Directory containing filtered_feature_bc_matrix.h5 and spatial/")
    p.add_argument("--out", required=True, help="Output .h5ad path")
    a = p.parse_args()
    adata = convert(a.visium_dir, a.out)
    print(f"Wrote {a.out} shape={adata.shape} X={adata.X.dtype} "
          f"nnz={adata.X.nnz} sum={int(adata.X.sum())}")


if __name__ == "__main__":
    main()
