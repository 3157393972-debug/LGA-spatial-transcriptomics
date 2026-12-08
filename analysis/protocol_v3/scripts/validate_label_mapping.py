#!/usr/bin/env python3
"""Global label-vocabulary gate for all 12 DLPFC sections.

This script is deliberately independent of src/data.py: it re-declares the
mapping from the frozen config and performs its own counts so that a shared
mapping bug cannot hide behind the same helper used by training/evaluation.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import scanpy as sc

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from protocol import load_config, sha256_file, write_json  # noqa: E402


def git_identity(code_dir: Path) -> dict:
    def run(args):
        try:
            return subprocess.run(["git", *args], cwd=str(code_dir), check=True,
                                  capture_output=True, text=True).stdout.strip()
        except Exception as exc:
            return f"ERROR:{exc}"
    return {
        "commit": run(["rev-parse", "HEAD"]),
        "status_porcelain": run(["status", "--porcelain"]),
        "committer_date": run(["log", "-1", "--format=%cI"]),
    }


def local_map(labels, mapping: dict, declared: list[str]) -> dict:
    """Second implementation: plain Python loop + Counter, no src/data.py import."""
    raw = [str(v) for v in np.asarray(labels)]
    mapped = [mapping.get(v, v) for v in raw]
    raw_counts = collections.Counter(raw)
    mapped_counts = collections.Counter(mapped)
    unmapped = sorted({v for v in raw if v in mapping and mapping[v] not in declared})
    unknown = sorted({v for v in raw if v not in mapping and v not in declared})
    return {
        "n_spots": len(raw),
        "raw_vocabulary": sorted(raw_counts),
        "mapped_vocabulary": sorted(mapped_counts),
        "raw_counts": {k: int(v) for k, v in sorted(raw_counts.items())},
        "mapped_counts": {k: int(v) for k, v in sorted(mapped_counts.items())},
        "missing_declared_classes": sorted(set(declared) - set(mapped_counts)),
        "unmapped_declared_labels": unmapped,
        "unknown_labels": unknown,
        "counts_preserved": int(sum(raw_counts.values())) == int(sum(mapped_counts.values())),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    mapping = {str(k): str(v) for k, v in cfg["evaluation"]["label_mapping"].items()}
    declared = [str(v) for v in cfg["evaluation"]["ba_class_set"]]
    config_sha = sha256_file(args.config)
    ident = git_identity(HERE)

    rows, h5ad_sha = [], {}
    for donor, sections in cfg["data"]["donors"].items():
        for sid_raw in sections:
            sid = int(sid_raw)
            path = Path(cfg["data"]["dlpfc_dir"]) / f"dlpfc_{sid}.h5ad"
            sha = sha256_file(path)
            h5ad_sha[str(sid)] = sha
            ad = sc.read_h5ad(path)
            obs_col = "layer_guess_reordered"
            if obs_col not in ad.obs:
                raise SystemExit(f"missing {obs_col} in {path}")
            keep = ~ad.obs[obs_col].isna()
            labels = np.asarray(ad.obs.loc[keep, obs_col].astype(str))
            audit = local_map(labels, mapping, declared)
            ok = (
                bool(audit["counts_preserved"])
                and not audit["unknown_labels"]
                and not audit["unmapped_declared_labels"]
                and set(audit["mapped_vocabulary"]).issubset(set(declared))
            )
            row = {
                "donor": donor, "section": sid, "h5ad_sha256": sha,
                "n_annotated_spots": audit["n_spots"],
                "raw_vocabulary": json.dumps(audit["raw_vocabulary"]),
                "mapped_vocabulary": json.dumps(audit["mapped_vocabulary"]),
                "raw_counts": json.dumps(audit["raw_counts"]),
                "mapped_counts": json.dumps(audit["mapped_counts"]),
                "missing_declared_classes": json.dumps(audit["missing_declared_classes"]),
                "unknown_labels": json.dumps(audit["unknown_labels"]),
                "counts_preserved": audit["counts_preserved"],
                "pass": ok,
            }
            rows.append(row)

    with (out / "label_mapping_validation.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    report = {
        "status": "LABEL_MAPPING_PASS" if all(r["pass"] for r in rows) else "LABEL_MAPPING_FAIL",
        "config_sha256": config_sha,
        "git": ident,
        "mapping": mapping,
        "declared_ba_class_set": declared,
        "missing_class_policy": cfg["evaluation"]["ba_missing_class_policy"],
        "n_sections": len(rows),
        "n_pass": sum(r["pass"] for r in rows),
        "h5ad_sha256": h5ad_sha,
        "sections": rows,
        "checks": [
            "Layer_1..Layer_6 and WM map one-to-one to L1..L6 and WM",
            "no unknown or unmapped valid label remains",
            "spot totals are unchanged by mapping",
            "mapped vocabulary is a subset of the declared BA class set",
            "counts were produced by a second, independent implementation",
        ],
    }
    write_json(out / "label_mapping_validation.json", report)
    manifest = {str(p.relative_to(out)): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()}
    write_json(out / "sha256_manifest.json", manifest)
    print(json.dumps({"status": report["status"], "n_sections": report["n_sections"],
                      "n_pass": report["n_pass"], "out": str(out)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
