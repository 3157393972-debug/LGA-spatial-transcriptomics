#!/usr/bin/env python3
"""Post-hoc evaluation of the 36 frozen single-section fits.

Produces 27 pair-seed x 9 arms = 243 Table3/S1/S2 raw records without any
additional training. Uses only saved latents, saved group assignments and the
frozen config.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from evaluate import (align_procrustes, all_annotated_mask, balanced_accuracy_report,
                      center, conditional_trigger, frozen_common_mask, lt_accuracy,
                      short_labels, transfer_predictions)  # noqa: E402
from posthoc_v2 import compute_mdiag  # noqa: E402
from protocol import load_config, sha256_file, write_json  # noqa: E402

PAIR_NAMES = ["AB", "BC", "CD"]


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


def latent_path(batch_root: Path, sid: int, seed: int) -> Path:
    return batch_root / "independent" / str(sid) / f"seed{seed}" / "representations" / \
        f"section_{sid}_seed{seed}_independent.npz"


def all_annotated_values(Hs, Ht, ys, yt, layers, cfg):
    pred, _ = transfer_predictions(Hs, Ht, ys)
    meta = all_annotated_mask(yt, layers, cfg)
    idx = meta["indices"]
    pred_s, yt_s = short_labels(pred)[idx], short_labels(yt)[idx]
    ba = balanced_accuracy_report(pred_s, yt_s, layers)
    return (float((pred_s == yt_s).mean()) if len(idx) else None, ba["BA"], meta, ba)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--batch-root", required=True)
    ap.add_argument("--out", required=True, help="output CSV path for 243 raw records")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg_sha = sha256_file(args.config)
    ident = git_identity(HERE)
    batch_root = Path(args.batch_root)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    layers = [str(v) for v in cfg["alignment"]["oracle_class_order"]]
    tau = float(cfg["experiments"]["table3_table_s1_s2"]["conditional_tau"])

    records, checks = [], []
    for donor, sections in cfg["data"]["donors"].items():
        sids = [int(s) for s in sections]
        for pname, (a, b) in zip(PAIR_NAMES, zip(sids[:-1], sids[1:])):
            for seed in [int(s) for s in cfg["graphsage"]["seeds"]]:
                za_path, zb_path = latent_path(batch_root, a, seed), latent_path(batch_root, b, seed)
                for p in (za_path, zb_path):
                    if not p.exists():
                        raise SystemExit(f"missing frozen latent: {p}")
                za, zb = np.load(za_path, allow_pickle=True), np.load(zb_path, allow_pickle=True)
                Hs, Ht = np.asarray(za["H"], float), np.asarray(zb["H"], float)
                ys, yt = za["y"], zb["y"]
                gs_a, gs_b = np.asarray(za["oracle"]), np.asarray(zb["oracle"])
                au_a, au_b = np.asarray(za["auto"]), np.asarray(zb["auto"])
                frozen = frozen_common_mask(ys, yt)
                legacy_meta = all_annotated_mask(yt, layers, cfg)
                trig = {
                    "single_slice_vs_identity": conditional_trigger(
                        Hs, Ht, tau, "single_slice_vs_identity"),
                    "inter_slice": conditional_trigger(Hs, Ht, tau, "inter_slice"),
                }
                arms = [
                    ("B", False, "none", "baseline"),
                    ("N", False, "never", "no_zca"),
                    ("C_v3", trig["inter_slice"]["active"], "inter_slice", "conditional_zca"),
                    ("C_control", trig["single_slice_vs_identity"]["active"],
                     "single_slice_vs_identity", "conditional_zca_control"),
                    ("A", True, "always", "always_zca"),
                ]
                for arm, use_zca, rule, role in arms:
                    group_names = ("none",) if arm == "B" else ("oracle", "auto")
                    for gname in group_names:
                        if arm == "B":
                            As, Bt = center(Hs), center(Ht)
                            al = {"common_groups": 0, "rank": 0}
                        else:
                            ga_s, ga_t = (gs_a, gs_b) if gname == "oracle" else (au_a, au_b)
                            al = align_procrustes(Hs, Ht, ga_s, ga_t, use_zca, cfg)
                            As, Bt = al["H_s_aligned"], al["H_t_aligned"]
                        lt = lt_accuracy(As, Bt, ys, yt, "frozen_common_class", frozen)
                        llt, lba, lmeta, lba_report = all_annotated_values(
                            As, Bt, ys, yt, layers, cfg)
                        fba = balanced_accuracy_report(
                            short_labels(lt["pred"])[frozen["indices"]],
                            short_labels(yt)[frozen["indices"]], layers)
                        records.append({
                            "batch_id": "UNIFIED_V3_INDEP_BATCH",
                            "table_scope": "Table3_S1_S2",
                            "donor": donor, "pair_id": f"{a}_to_{b}", "pair_name": pname,
                            "source": a, "target": b, "seed": int(seed),
                            "condition": "independent_fit", "arm": arm, "group_rule": gname,
                            "zca": bool(use_zca), "conditional_rule": rule,
                            "direction": cfg["evaluation"]["direction"],
                            "mask_rule": "frozen_common_class", "LT": lt["LT"],
                            "n_evaluable": lt["n_evaluable"], "mask_sha256": lt["mask_sha256"],
                            "Mdiag": compute_mdiag(As, Bt, ys, yt),
                            "legacy_all_annotated_LT": llt,
                            "legacy_all_annotated_BA": lba,
                            "legacy_all_annotated_n": lmeta["n_evaluable"],
                            "legacy_all_annotated_mask_sha256": lmeta["sha256"],
                            "legacy_all_annotated_class_counts": json.dumps(lmeta["class_counts"]),
                            "legacy_all_annotated_missing_classes": json.dumps(lmeta["missing_classes"]),
                            "legacy_all_annotated_unmapped_labels": json.dumps(lmeta["unmapped_labels"]),
                            "frozen_BA": fba["BA"],
                            "frozen_class_counts": json.dumps(
                                {c: int(np.sum(short_labels(yt)[frozen["indices"]] == c))
                                 for c in frozen["classes"]}),
                            "ba_class_set": json.dumps(layers),
                            "ba_missing_class_policy": cfg["evaluation"]["ba_missing_class_policy"],
                            "ba_present_classes_legacy": json.dumps(lba_report["present_classes"]),
                            "ba_missing_classes_legacy": json.dumps(lba_report["missing_classes"]),
                            "ba_per_class_recall_legacy": json.dumps(lba_report["per_class_recall"]),
                            "ba_present_classes_frozen": json.dumps(fba["present_classes"]),
                            "ba_missing_classes_frozen": json.dumps(fba["missing_classes"]),
                            "ba_per_class_recall_frozen": json.dumps(fba["per_class_recall"]),
                            "common_groups": al["common_groups"], "rank": al["rank"],
                            "latent_source_sha256": sha256_file(za_path),
                            "latent_target_sha256": sha256_file(zb_path),
                            "graph_source_sha256": za["graph_sha256"].item(),
                            "graph_target_sha256": zb["graph_sha256"].item(),
                            "config_sha256": cfg_sha, "git_commit": ident["commit"],
                        })
                checks.append({
                    "donor": donor, "pair": pname, "seed": int(seed),
                    "inter_slice_trigger": trig["inter_slice"]["active"],
                    "single_slice_trigger": trig["single_slice_vs_identity"]["active"],
                    "legacy_mask_sha256": legacy_meta["sha256"],
                    "legacy_n_evaluable": legacy_meta["n_evaluable"],
                    "frozen_mask_sha256": frozen["sha256"],
                    "frozen_n_evaluable": len(frozen["indices"]),
                    "records": 9,
                })

    if len(records) != 243:
        raise SystemExit(f"expected 243 Table3 records, got {len(records)}")
    cols = list(records[0].keys())
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(records)
    manifest = {
        "status": "POSTHOC_DONE", "config_sha256": cfg_sha, "git": ident,
        "batch_root": str(batch_root), "raw_record": str(out),
        "n_records": len(records), "n_pair_seeds": len(checks),
        "checks": checks, "raw_record_sha256": sha256_file(out),
    }
    write_json(out.with_suffix(".manifest.json"), manifest)
    print(json.dumps({"status": manifest["status"], "n_records": len(records),
                      "n_pair_seeds": len(checks)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
