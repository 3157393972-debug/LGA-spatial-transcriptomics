#!/usr/bin/env python3
"""Verify a rebuilt mouse sagittal H5AD against the archived original.

Compares shape, obs order/frame, var names/gene_ids, X elementwise, obsm['spatial'],
embedded hires/lowres images, scalefactors and metadata. Reports SHA256 separately;
a differing SHA256 is expected if the HDF5 container write is not byte-deterministic.

Usage:
  python3 verify_mouse_h5ad.py --archived <archived.h5ad> --rebuilt <rebuilt.h5ad> \
      [--report out.json]
"""
import argparse
import hashlib
import json
import warnings

import numpy as np
import scanpy as sc

warnings.filterwarnings("ignore")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--archived", required=True)
    p.add_argument("--rebuilt", required=True)
    p.add_argument("--report", default=None)
    a = p.parse_args()

    arch = sc.read_h5ad(a.archived)
    reb = sc.read_h5ad(a.rebuilt)

    rep = {
        "archived": a.archived,
        "rebuilt": a.rebuilt,
        "shape_equal": list(arch.shape) == list(reb.shape),
        "obs_names_equal": list(arch.obs_names) == list(reb.obs_names),
        "var_names_equal": list(arch.var_names) == list(reb.var_names),
        "var_gene_ids_equal": list(arch.var["gene_ids"]) == list(reb.var["gene_ids"]),
        "obs_frame_equal": arch.obs.equals(reb.obs),
        "spatial_maxdiff": float(
            np.abs(arch.obsm["spatial"] - reb.obsm["spatial"]).max()
        ),
        "x_maxdiff": float(np.abs(arch.X.toarray() - reb.X.toarray()).max()),
        "x_nnz_arch": int(arch.X.nnz),
        "x_nnz_rebuilt": int(reb.X.nnz),
        "x_sum_arch": int(arch.X.sum()),
        "x_sum_rebuilt": int(reb.X.sum()),
        "x_dtype_arch": str(arch.X.dtype),
        "x_dtype_rebuilt": str(reb.X.dtype),
    }

    sk = list(arch.uns["spatial"].keys())[0]
    rep["uns_sample_keys_equal"] = list(arch.uns["spatial"].keys()) == list(
        reb.uns["spatial"].keys()
    )
    rep["scalefactors_equal"] = dict(
        arch.uns["spatial"][sk]["scalefactors"]
    ) == dict(reb.uns["spatial"][sk]["scalefactors"])
    rep["metadata_equal"] = dict(
        arch.uns["spatial"][sk]["metadata"]
    ) == dict(reb.uns["spatial"][sk]["metadata"])
    rep["images"] = {}
    for im in ["hires", "lowres"]:
        ia = arch.uns["spatial"][sk]["images"][im]
        ib = reb.uns["spatial"][sk]["images"][im]
        rep["images"][im] = {
            "shape_equal": list(ia.shape) == list(ib.shape),
            "maxdiff": float(np.abs(ia - ib).max()),
        }
    rep["arch_sha256"] = sha256(a.archived)
    rep["rebuilt_sha256"] = sha256(a.rebuilt)
    rep["sha256_equal"] = rep["arch_sha256"] == rep["rebuilt_sha256"]

    print(json.dumps(rep, indent=1))
    if a.report:
        with open(a.report, "w") as f:
            json.dump(rep, f, indent=1)


if __name__ == "__main__":
    main()
