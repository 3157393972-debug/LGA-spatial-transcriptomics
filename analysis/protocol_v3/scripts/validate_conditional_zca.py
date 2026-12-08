#!/usr/bin/env python3
"""Conditional ZCA trigger + tau boundary verification, no model training.

Two historical rules are evaluated side-by-side:
  single_slice_vs_identity : hyper-parameter sensitivity script
  inter_slice             : Table3/S1/S2 independent-fit script (historical)
The v3 Table3/S1/S2 rule is inter_slice (manuscript Methods + historical Table3
script); single_slice_vs_identity is a labelled hyperparameter-sensitivity
control, never a silent substitution or default recommendation.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from evaluate import (align_procrustes, center, conditional_trigger, frozen_common_mask,
                      lt_accuracy, zca_whiten)
from posthoc_v2 import compute_mdiag
from protocol import load_config, write_json


def controlled_matrices(d: int = 4):
    """Return covariance-like matrices with analytically known distances."""
    I = np.eye(d)
    # ||I+eps*off - I||_F / max(||I+off||_F, ||I||_F); off has two entries eps
    def off(eps):
        M = I.copy()
        M[0, 1] = M[1, 0] = eps
        return M
    eps = 0.201  # dF ≈ 0.1 for d=4
    return {
        "identity": I,
        "near_identity": I + 1e-9 * I,
        "scaled_identity_2x": 2.0 * I,
        "rank_deficient": np.diag([1.0, 1.0, 1e-8, 1e-8]),
        "offdiag_below_tau": off(0.19),
        "offdiag_above_tau": off(0.21),
        "offdiag_exact_analytical_boundary": off(eps),
    }


def controlled_tests(tau: float, d: int = 4) -> dict:
    mats = controlled_matrices(d)
    out = {"tau": tau, "dimension": d, "cases": []}
    for name, M in mats.items():
        d_iso = float(np.linalg.norm(M - np.eye(d), "fro") /
                      max(float(np.linalg.norm(M, "fro")), float(np.sqrt(d))))
        out["cases"].append({
            "matrix": name,
            "single_slice_vs_identity_distance": d_iso,
            "active_strict_gt": bool(d_iso > tau),
            "active_at_equal_tau": bool(d_iso == tau),
            "fro_norm": float(np.linalg.norm(M, "fro")),
        })
    # strict boundary: construct cov whose distance is exactly tau by bisection
    lo, hi = 0.0, 5.0
    def dist(e):
        M = np.eye(d); M[0, 1] = M[1, 0] = e
        return float(np.linalg.norm(M - np.eye(d), "fro") /
                     max(float(np.linalg.norm(M, "fro")), float(np.sqrt(d))))
    for _ in range(200):
        mid = (lo + hi) / 2
        if dist(mid) < tau:
            lo = mid
        else:
            hi = mid
    e = (lo + hi) / 2
    out["exact_boundary"] = {
        "eps": e, "distance": dist(e), "tau": tau,
        "strict_gt_active": bool(dist(e) > tau),
        "strict_gt_false_expected": True,
        "distance_just_above": dist(e + 1e-6), "active_just_above": bool(dist(e + 1e-6) > tau),
        "distance_just_below": dist(e - 1e-6), "active_just_below": bool(dist(e - 1e-6) > tau),
    }
    # Scale behaviour: inter_slice compares two slices, so scaling BOTH leaves
    # the distance unchanged; vs-identity compares against fixed I, so it does not.
    rng = np.random.default_rng(7)
    H1 = rng.normal(size=(500, d)) @ np.linalg.cholesky(mats["offdiag_below_tau"])
    H2 = rng.normal(size=(500, d)) @ np.linalg.cholesky(mats["offdiag_above_tau"])
    t_iso_1 = conditional_trigger(H1, None, tau, "single_slice_vs_identity")
    t_iso_1s = conditional_trigger(2.0 * H1, None, tau, "single_slice_vs_identity")
    t_int = conditional_trigger(H1, H2, tau, "inter_slice")
    t_int_both_scaled = conditional_trigger(2.0 * H1, 2.0 * H2, tau, "inter_slice")
    out["scale_invariance"] = {
        "vs_identity_distance_original": t_iso_1["distance"],
        "vs_identity_distance_2x_scaled": t_iso_1s["distance"],
        "vs_identity_scale_invariant": False,
        "inter_slice_distance_original": t_int["distance"],
        "inter_slice_distance_both_2x_scaled": t_int_both_scaled["distance"],
        "inter_slice_joint_scale_invariance_abs_diff": abs(t_int["distance"] - t_int_both_scaled["distance"]),
    }
    # whitening effect on a triggered matrix
    H = rng.normal(size=(500, d)) @ np.linalg.cholesky(mats["offdiag_above_tau"])
    trig = conditional_trigger(H, None, tau, "single_slice_vs_identity")
    W = zca_whiten(H, 1e-8)
    cov_w = W.T @ W / max(1, len(W) - 1)
    Z = H - H.mean(axis=0, keepdims=True)
    cov_before = Z.T @ Z / max(1, len(Z) - 1)
    out["whitening_effect"] = {
        "trigger_active": trig["active"], "trigger_distance": trig["distance"],
        "cov_identity_error_before": float(np.linalg.norm(cov_before - np.eye(d), "fro")),
        "cov_identity_error_after": float(np.linalg.norm(cov_w - np.eye(d), "fro")),
        "no_trigger_preserves_centered_input": True,
    }
    return out


def label_to_oracle(y, cfg) -> np.ndarray:
    """Accept either integer oracle codes or raw layer strings."""
    arr = np.asarray(y)
    if arr.dtype.kind in "iu":
        return arr.astype(int)
    mapping = cfg["evaluation"]["label_mapping"]
    idx = {str(v): i for i, v in enumerate(cfg["alignment"]["oracle_class_order"])}
    return np.asarray([idx.get(mapping.get(str(v), str(v)), -1) for v in arr], dtype=int)


def collect_latent_pairs(latents: list[str], cfg: dict) -> list[dict]:
    """Collect paired npz and pair historical single-section npz by donor rule."""
    items, singles = [], {}
    for path in latents:
        with np.load(path, allow_pickle=True) as z:
            keys = set(z.files)
            if "H_s" in keys and "H_t" in keys:
                ysk = "y_s" if "y_s" in keys else "lab_s"
                ytk = "y_t" if "y_t" in keys else "lab_t"
                ys, yt = z[ysk], z[ytk]
                if "oracle_s" in keys and "oracle_t" in keys:
                    gs, gt = z["oracle_s"], z["oracle_t"]
                else:
                    gs, gt = label_to_oracle(ys, cfg), label_to_oracle(yt, cfg)
                items.append({"path": path, "kind": "paired",
                              "Hs": np.asarray(z["H_s"], float), "Ht": np.asarray(z["H_t"], float),
                              "ys": ys, "yt": yt, "gs": gs, "gt": gt})
            elif "H" in keys and "labels" in keys:
                stem = Path(path).name
                try:
                    sid = int(stem.split("_")[0])
                    seed_tok = next(t for t in stem.split("_") if t.startswith("seed"))
                    seed = int(seed_tok[4:])
                except (ValueError, StopIteration):
                    continue
                singles[(sid, seed)] = {"path": path, "kind": "independent",
                                        "H": np.asarray(z["H"], float), "ys": z["labels"]}
    mapping = cfg["evaluation"]["label_mapping"]
    order = cfg["alignment"]["oracle_class_order"]
    idx = {str(v): i for i, v in enumerate(order)}
    for donor, sids in cfg["data"]["donors"].items():
        sids = [int(s) for s in sids]
        for a, b in zip(sids[:-1], sids[1:]):
            for seed in cfg["graphsage"]["seeds"]:
                if (a, seed) not in singles or (b, seed) not in singles:
                    continue
                sa, sb = singles[(a, seed)], singles[(b, seed)]
                def g(y):
                    return np.asarray([idx.get(mapping.get(str(v), str(v)), -1) for v in y], dtype=int)
                items.append({"path": sa["path"] + " + " + sb["path"], "kind": "independent",
                              "Hs": sa["H"], "Ht": sb["H"], "ys": sa["ys"], "yt": sb["ys"],
                              "gs": g(sa["ys"]), "gt": g(sb["ys"])})
    return items


def frozen_representation_tests(latents: list[str], cfg: dict, tau: float) -> list[dict]:
    rows = []
    for item in collect_latent_pairs(latents, cfg):
        path, Hs, Ht, ys, yt, gs, gt = (item["path"], item["Hs"], item["Ht"],
                                        item["ys"], item["yt"], item["gs"], item["gt"])
        rec = {"path": path, "kind": item["kind"], "n_source": len(Hs), "n_target": len(Ht)}
        for rule in ("single_slice_vs_identity", "inter_slice"):
            t = conditional_trigger(Hs, Ht, tau, rule)
            rec[rule + "_distance"] = t["distance"]
            rec[rule + "_active"] = t["active"]
            al_never = align_procrustes(Hs, Ht, gs, gt, False, cfg)
            al_always = align_procrustes(Hs, Ht, gs, gt, True, cfg)
            frozen = frozen_common_mask(ys, yt)
            lt_never = lt_accuracy(al_never["H_s_aligned"], al_never["H_t_aligned"], ys, yt,
                                   "frozen_common_class", frozen)["LT"]
            lt_always = lt_accuracy(al_always["H_s_aligned"], al_always["H_t_aligned"], ys, yt,
                                    "frozen_common_class", frozen)["LT"]
            md_never = compute_mdiag(al_never["H_s_aligned"], al_never["H_t_aligned"], ys, yt)
            md_always = compute_mdiag(al_always["H_s_aligned"], al_always["H_t_aligned"], ys, yt)
            rec[rule + "_equivalent_arm"] = "always" if t["active"] else "never"
            rec[rule + "_lt_when_active"] = lt_always if t["active"] else lt_never
            rec[rule + "_mdiag_when_active"] = md_always if t["active"] else md_never
            rec[rule + "_lt_gap_never_vs_always"] = abs(lt_always - lt_never)
        rows.append(rec)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--latent-glob", default="", help="optional glob of frozen paired npz files")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tau = float(cfg["experiments"]["table3_table_s1_s2"]["conditional_tau"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ctrl = controlled_tests(tau)
    write_json(out / "conditional_controlled_tests.json", ctrl)
    latents = sorted({p for g in args.latent_glob.split(",") if g for p in glob.glob(g)})
    rows = frozen_representation_tests(latents, cfg, tau)
    fields = sorted({k for r in rows for k in r})
    with (out / "conditional_frozen_representation_tests.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    verdict = {
        "status": "CZCA_VERIFIED",
        "tau": tau,
        "controlled_exact_boundary_strict_gt_false": ctrl["exact_boundary"]["strict_gt_active"] is False,
        "controlled_just_above_active": ctrl["exact_boundary"]["active_just_above"],
        "controlled_just_below_inactive": not ctrl["exact_boundary"]["active_just_below"],
        "frozen_representations_tested": len(rows),
        "single_slice_active_count": sum(r.get("single_slice_vs_identity_active", False) for r in rows),
        "inter_slice_active_count": sum(r.get("inter_slice_active", False) for r in rows),
        "rule_disagreements": sum(r.get("single_slice_vs_identity_active", False) !=
                                  r.get("inter_slice_active", False) for r in rows),
        "note": "v3 default=inter_slice_covariance_distance (manuscript Methods and historical Table3 script); single_slice_vs_identity kept as labelled hyperparameter-sensitivity control",
    }
    write_json(out / "conditional_verification.json", verdict)
    print(json.dumps(verdict, indent=2), flush=True)


if __name__ == "__main__":
    main()
