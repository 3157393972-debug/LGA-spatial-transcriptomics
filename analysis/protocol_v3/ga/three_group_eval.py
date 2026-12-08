#!/usr/bin/env python3
"""Three-group unified evaluation: G-A/G-B/G-C x 7 arms x 3 metrics.

Run on the ORIGINAL AutoDL host with frozen commit 66b8928 code.
Metrics: normalized covariance Frobenius distance (Eq.12), Mdiag, LT.
Arms: G0/G1/G2/G5/G6/G7/G8 (same definitions as seven-arm posthoc).

Inputs:
  G-A  /root/autodl-tmp/GA_SUPPLEMENT_20261206/OUT/paired/shared_hvg
  G-B  FINAL_GATE_66b8928.../OFFICIAL_BATCH/paired/indep_hvg
  G-C  FINAL_GATE_66b8928.../OFFICIAL_BATCH/paired/indep_enc

No historical asset is written; outputs go to a new directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

REPO = Path("/root/autodl-tmp/FINAL_GATE_66b8928_20261206/unified_rebuild_20261206")
sys.path.insert(0, str(REPO / "src"))
from evaluate import align_procrustes, center, frozen_common_mask, lt_accuracy, zca_whiten  # noqa: E402
from posthoc_v2 import compute_mdiag  # noqa: E402
from protocol import load_config, sha256_file  # noqa: E402

BASE = Path("/root/autodl-tmp/FINAL_GATE_66b8928_20261206/OFFICIAL_BATCH/paired")
GA = Path("/root/autodl-tmp/GA_SUPPLEMENT_20261206/OUT/paired/shared_hvg")
EXPECTED_COMMIT = "66b89287097753375243305d4675862d938049b1"
BASE_CONFIG = "7a127271dfe6844de410c87e33a65b02b1fe04ebc7777bf0ceba9bc31c1aa934"
GA_CONFIG = "a686e779e07f2c6bebe7ac5531ddd3110b07990b985ed27f9d2d3f0735688499"
T975_DF2 = 4.302652729911275

ROOTS = {"G-A": GA, "G-B": BASE / "indep_hvg", "G-C": BASE / "indep_enc"}
ARMS = ["G0", "G1", "G2", "G5", "G6", "G7", "G8"]
COLS = ["group", "condition", "donor", "pair", "seed", "arm", "dF", "LT", "Mdiag",
        "n_evaluable", "mask_sha256", "latent_sha256", "train_config_sha256",
        "posthoc_config_sha256", "git_commit", "hvg_scope", "shared_encoder",
        "group_rule", "zca", "completion"]


def code_version() -> str:
    h = hashlib.sha256()
    for p in sorted((REPO / "src").glob("*.py")):
        h.update(p.name.encode())
        h.update(sha256_file(str(p)).encode())
    h.update(sha256_file(str(REPO / "config" / "unified_protocol_v3.yaml")).encode())
    return h.hexdigest()


def cov_dist(Hs: np.ndarray, Ht: np.ndarray) -> dict:
    cs = np.cov(Hs, rowvar=False)
    ct = np.cov(Ht, rowvar=False)
    num = float(np.linalg.norm(cs - ct, "fro"))
    den = max(float(np.linalg.norm(cs, "fro")), float(np.linalg.norm(ct, "fro")), 1e-12)
    return {"dF": num / den, "cov_s_fro": float(np.linalg.norm(cs, "fro")),
            "cov_t_fro": float(np.linalg.norm(ct, "fro"))}


def donor_stats(values: dict[str, float]) -> dict:
    v = [values[d] for d in ("D1", "D2", "D3")]
    m = statistics.mean(v)
    sd = statistics.stdev(v)
    half = T975_DF2 * sd / math.sqrt(3)
    return {"donor_mean": m, "donor_sd": sd, "ci95_low": m - half, "ci95_high": m + half,
            "excludes_zero": (m - half > 0) or (m + half < 0)}


def evaluate_rep(rep: Path, group: str, cfg: dict) -> list[dict]:
    z = np.load(rep, allow_pickle=True)
    Hs, Ht = np.asarray(z["H_s"], float), np.asarray(z["H_t"], float)
    ys, yt = z["y_s"], z["y_t"]
    frozen = frozen_common_mask(ys, yt)
    run_dir = rep.parents[1]  # .../donor/pair/seedXX
    donor, pair, seed_dir = run_dir.relative_to(ROOTS[group]).parts
    tr = json.loads((run_dir / "trial_result.json").read_text(encoding="utf-8"))
    if tr["git_commit"] != EXPECTED_COMMIT:
        raise SystemExit(f"git commit mismatch: {run_dir}")
    expected_cfg = GA_CONFIG if group == "G-A" else BASE_CONFIG
    if tr["config_sha256"] != expected_cfg:
        raise SystemExit(f"config sha mismatch: {run_dir} {tr['config_sha256']}")
    eps = float(cfg["alignment"]["zca_epsilon"])
    meta = {
        "group": group, "condition": tr["condition"],
        "donor": donor, "pair": pair, "seed": int(seed_dir.replace("seed", "")),
        "latent_sha256": sha256_file(str(rep)),
        "train_config_sha256": tr["config_sha256"],
        "posthoc_config_sha256": BASE_CONFIG, "git_commit": tr["git_commit"],
        "hvg_scope": str(z["hvg_scope"]), "shared_encoder": bool(z["shared_encoder"]),
    }
    rows = []
    variants = []
    variants.append(("G0", Hs, Ht, "none", False, "none", "raw"))
    variants.append(("G1", center(Hs), center(Ht), "none", False, "none", "centering"))
    variants.append(("G2", zca_whiten(Hs, eps), zca_whiten(Ht, eps),
                     "none", True, "full_zca", "zca_only"))
    for arm, gs, gt, use_zca in (("G5", "auto_s", "auto_t", False),
                                 ("G6", "oracle_s", "oracle_t", False),
                                 ("G7", "auto_s", "auto_t", True),
                                 ("G8", "oracle_s", "oracle_t", True)):
        a = align_procrustes(Hs, Ht, z[gs], z[gt], use_zca, cfg)
        gr = "auto" if gs == "auto_s" else "oracle"
        variants.append((arm, a["H_s_aligned"], a["H_t_aligned"], gr, bool(use_zca),
                         "numerical_svd", "zca_procrustes" if use_zca else "centered_procrustes"))
    for arm, A, B, gr, zca, completion, alignment in variants:
        lt = lt_accuracy(A, B, ys, yt, "frozen_common_class", frozen)
        rec = dict(meta)
        rec.update({"arm": arm, "dF": cov_dist(A, B)["dF"], "LT": lt["LT"],
                    "Mdiag": compute_mdiag(A, B, ys, yt), "n_evaluable": lt["n_evaluable"],
                    "mask_sha256": lt["mask_sha256"], "group_rule": gr, "zca": zca,
                    "completion": completion})
        rows.append(rec)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = load_config(str(REPO / "config" / "unified_protocol_v3.yaml"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    counts = {}
    for group, root in ROOTS.items():
        reps = sorted(root.glob("*/*/seed*/representations/*.npz"))
        counts[group] = len(reps)
        for rep in reps:
            rows += evaluate_rep(rep, group, cfg)
    if counts != {"G-A": 27, "G-B": 27, "G-C": 27}:
        raise SystemExit(f"unexpected representation counts: {counts}")
    with (out / "three_group_level_full.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

    # condition summary: group x arm x metric, 27 pair-seed mean +/- sample SD
    with (out / "three_group_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["group", "arm", "n", "metric", "mean", "sample_sd"])
        for group in ROOTS:
            for arm in ARMS:
                sub = [r for r in rows if r["group"] == group and r["arm"] == arm]
                for metric in ("dF", "LT", "Mdiag"):
                    v = [float(r[metric]) for r in sub]
                    w.writerow([group, arm, len(v), metric,
                                f"{statistics.mean(v):.8f}", f"{statistics.stdev(v):.8f}"])

    # donor-level contrasts, keyed by (group, arm, metric, donor)
    by = {}
    for r in rows:
        k = (r["group"], r["arm"], r["metric"] if "metric" in r else None)
        key = (r["group"], r["arm"], r["donor"])
        by.setdefault(key, {})  # placeholder
    with (out / "three_group_donor_contrasts.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["group", "metric", "contrast", "donor_mean_diff", "donor_sd",
                    "ci95_low", "ci95_high", "excludes_zero", "donor_values"])
        for group in ROOTS:
            for metric in ("dF", "LT", "Mdiag"):
                def dm(arm):
                    d = {}
                    for donor in ("D1", "D2", "D3"):
                        v = [float(r[metric]) for r in rows if r["group"] == group
                             and r["arm"] == arm and r["donor"] == donor]
                        d[donor] = statistics.mean(v)
                    return d
                base = dm("G0")
                for arm in ARMS[1:]:
                    vals = {d: dm(arm)[d] - base[d] for d in ("D1", "D2", "D3")}
                    st = donor_stats(vals)
                    w.writerow([group, metric, f"{arm}_minus_G0",
                                f"{st['donor_mean']:.8f}", f"{st['donor_sd']:.8f}",
                                f"{st['ci95_low']:.8f}", f"{st['ci95_high']:.8f}",
                                st["excludes_zero"],
                                ";".join(f"{d}={vals[d]:+.8f}" for d in ("D1", "D2", "D3"))])

    # cross-group contrasts at matched pair-seed (same donor/pair/seed)
    with (out / "cross_group_contrasts.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["metric", "arm", "contrast", "n", "pair_seed_mean_diff",
                    "donor_mean_diff", "donor_sd", "ci95_low", "ci95_high", "excludes_zero"])
        idx = {(r["group"], r["arm"], r["donor"], r["pair"], r["seed"]): r for r in rows}
        for metric in ("dF", "LT", "Mdiag"):
            for arm in ARMS:
                for a, b in (("G-A", "G-B"), ("G-A", "G-C")):
                    diffs = {}
                    for r in rows:
                        if r["group"] != a or r["arm"] != arm:
                            continue
                        k = (b, arm, r["donor"], r["pair"], r["seed"])
                        if k in idx:
                            diffs[(r["donor"], r["pair"], r["seed"])] = (
                                float(r[metric]) - float(idx[k][metric]))
                    assert len(diffs) == 27, (metric, arm, a, b, len(diffs))
                    dv = list(diffs.values())
                    bydonor = {d: statistics.mean([v for (dd, _, _), v in diffs.items() if dd == d])
                               for d in ("D1", "D2", "D3")}
                    st = donor_stats(bydonor)
                    w.writerow([metric, arm, f"{a}_minus_{b}", len(dv),
                                f"{statistics.mean(dv):.8f}", f"{st['donor_mean']:.8f}",
                                f"{st['donor_sd']:.8f}", f"{st['ci95_low']:.8f}",
                                f"{st['ci95_high']:.8f}", st["excludes_zero"]])

    audit = {"status": "PASS", "group_counts": counts, "rows": len(rows),
             "expected_rows": 81 * 7, "arms": ARMS, "metrics": ["dF", "LT", "Mdiag"],
             "equation": "dF = ||Sigma_s-Sigma_t||_F / max(||Sigma_s||_F,||Sigma_t||_F,1e-12)",
             "git_commit": EXPECTED_COMMIT, "code_version": code_version(),
             "base_config_sha256": BASE_CONFIG, "ga_config_sha256": GA_CONFIG,
             "same_pair_seed_across_groups": True}
    if len(rows) != 81 * 7:
        raise SystemExit(f"row count mismatch: {len(rows)}")
    (out / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
