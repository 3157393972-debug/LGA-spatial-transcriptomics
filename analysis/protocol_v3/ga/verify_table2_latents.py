#!/usr/bin/env python3
"""Verify that every Table 2 row's latent_sha256 resolves to a real frozen NPZ.

The 567 rows come from two latent stores:
  - shared-HVG runs  -> GA_SUPPLEMENT_20261206/OUT/paired/*.npz         (189 rows)
  - frozen v3 runs   -> FINAL_GATE_66b8928_20261206/OFFICIAL_BATCH     (378 rows)
Point --latent-dir at both (repeatable); both live inside
frozen_latents_20261207.tar.gz.

usage:
  python verify_table2_latents.py \
      --csv THREE_GROUP_OUT/three_group_level_full.csv \
      --latent-dir /path/to/GA_SUPPLEMENT_20261206/OUT/paired \
      --latent-dir /path/to/OFFICIAL_BATCH \
      --out table2_latent_resolution.json
"""
import argparse, collections, csv, hashlib, json
from pathlib import Path


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--latent-dir", action="append", required=True)
    ap.add_argument("--out", default="table2_latent_resolution.json")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.csv, encoding="utf-8-sig")))
    idx, per_dir = {}, {}
    for d in a.latent_dir:
        files = sorted(Path(d).rglob("*.npz"))
        per_dir[d] = len(files)
        for f in files:
            idx.setdefault(sha256(f), str(f))

    unresolved = [r for r in rows if r["latent_sha256"] not in idx]
    by_cond = collections.Counter(r["condition"] for r in rows)
    res = {
        "csv": a.csv,
        "rows": len(rows),
        "distinct_latents": len({r["latent_sha256"] for r in rows}),
        "distinct_masks": len({r["mask_sha256"] for r in rows}),
        "latent_dirs": per_dir,
        "npz_indexed": len(idx),
        "unresolved_rows": len(unresolved),
        "unresolved_examples": [
            {k: r[k] for k in ("group", "condition", "arm", "pair", "seed", "latent_sha256")}
            for r in unresolved[:5]
        ],
        "rows_by_condition": dict(by_cond),
        "rows_by_train_config": dict(collections.Counter(r["train_config_sha256"][:12] for r in rows)),
        "status": "PASS" if not unresolved else "FAIL",
    }
    Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: res[k] for k in ("rows", "npz_indexed", "unresolved_rows", "status")}, ensure_ascii=False))
    print("RESULT:", res["status"])


if __name__ == "__main__":
    main()
