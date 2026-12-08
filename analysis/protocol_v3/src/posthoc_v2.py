"""Post-hoc matched controls on the 27 frozen protocol-v2 groups.

Computes, per (group, rotation): Original/Rotated baseline, P1-P4 (Oracle/Auto),
ZCA-only, Harmony; LT under both mask rules, probe and Mdiag at applicable stages.
Every method uses the SAME frozen representation, the SAME 10 orthogonal source
perturbations and the SAME frozen common-class target mask.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from evaluate import (align_procrustes, center, frozen_common_mask, lt_accuracy,
                      probe_accuracy, transfer_predictions, zca_whiten)
from protocol import config_fingerprint, load_config, write_json


def harmony_align(Hs: np.ndarray, Ht: np.ndarray, seed: int, sigma: float,
                  nclust, max_iter: int, ncores: int) -> tuple[np.ndarray, np.ndarray, dict]:
    import pandas as pd
    import harmonypy
    S, T = center(Hs), center(Ht)
    X = np.vstack([S, T]).astype(np.float32)
    meta = pd.DataFrame({"batch": np.r_[np.zeros(len(S)), np.ones(len(T))].astype(int).astype(str)})
    h = harmonypy.run_harmony(X, meta, "batch", sigma=sigma, nclust=nclust,
                              max_iter_harmony=max_iter, random_state=int(seed),
                              verbose=False, ncores=ncores)
    Z = np.asarray(h.Z_corr, dtype=np.float64)
    if Z.shape == X.T.shape:
        Z = Z.T
    return Z[:len(S)], Z[len(S):], {
        "align_nclust": int(h.K), "align_iter": int(max_iter),
        "objective_harmony": float(np.asarray(h.objective_harmony)[-1]),
    }


def compute_mdiag(Hs: np.ndarray, Ht: np.ndarray, ys: np.ndarray, yt: np.ndarray) -> float:
    """Mean diagonal of the true-common-class cross-centroid cosine matrix."""
    from sklearn.preprocessing import normalize
    S, T = normalize(Hs, norm="l2", axis=1), normalize(Ht, norm="l2", axis=1)
    ys, yt = np.asarray(ys, dtype=str), np.asarray(yt, dtype=str)
    common = sorted(set(ys) & set(yt))
    if len(common) < 2:
        return 0.0
    M = np.zeros((len(common), len(common)))
    for i, li in enumerate(common):
        cs = S[ys == li].mean(axis=0)
        for j, lj in enumerate(common):
            ct = T[yt == lj].mean(axis=0)
            M[i, j] = float(np.dot(cs, ct) / (np.linalg.norm(cs) * np.linalg.norm(ct) + 1e-8))
    return float(np.diag(M).mean())


def score_pair(Hs: np.ndarray, Ht: np.ndarray, y_s: np.ndarray, y_t: np.ndarray,
               frozen: dict, row: dict) -> list[dict]:
    """Emit one row per mask rule for a given (stage, alignment, group, rotation)."""
    out = []
    for rule in row["_mask_rules"]:
        res = lt_accuracy(Hs, Ht, y_s, y_t, rule, frozen)
        d = {k: v for k, v in row.items() if not k.startswith("_")}
        d.update({
            "mask_rule": rule, "LT": res["LT"], "n_evaluable": res["n_evaluable"],
            "mask_sha256": res["mask_sha256"], "probe": row["_probe"],
            "mdiag": row["_mdiag"], "common_groups": row.get("common_groups"),
            "rank": row.get("rank"),
        })
        out.append(d)
    return out


def process_group(rep_path: Path, ctrl: dict, main_cfg: dict, code_fp: dict) -> list[dict]:
    z = np.load(rep_path, allow_pickle=True)
    H_s = np.asarray(z["H_s"], dtype=np.float64)
    H_t = np.asarray(z["H_t"], dtype=np.float64)
    y_s, y_t = z["y_s"], z["y_t"]
    auto_s, auto_t = z["auto_s"], z["auto_t"]
    oracle_s, oracle_t = z["oracle_s"], z["oracle_t"]
    q_path = rep_path.parents[1] / "perturbations" / "source_rotations.npz"
    Qs = np.load(q_path)["Q"]
    frozen = frozen_common_mask(y_s, y_t)

    stem = rep_path.stem  # <src>_to_<tgt>_seed<seed>
    donor = code_fp["_donor_of"][stem]
    src, tgt, seed = code_fp["_coords"][stem]

    mask_rules = ctrl["mask_rules"]
    groups = ctrl["groups"]
    arms = ctrl["arms"]
    rows: list[dict] = []

    def base(rotation_id, arm, alignment, group, rules=None):
        return {
            "donor": donor, "pair_id": f"{src}_to_{tgt}", "source": src, "target": tgt,
            "seed": seed, "rotation_id": int(rotation_id), "arm": arm,
            "alignment": alignment, "group": group,
            "_mask_rules": rules if rules is not None else mask_rules,
            "config_sha256": code_fp["config_sha256"],
        }

    # ---- Original baseline (rotation 0) ----
    probe_orig = probe_accuracy(H_s, y_s, seed)
    r = base(0, "baseline", "none", "none")
    r.update({"_probe": probe_orig, "_mdiag": compute_mdiag(H_s, H_t, y_s, y_t)})
    rows += score_pair(H_s, H_t, y_s, y_t, frozen, r)

    # ---- Rotations 1..10 ----
    for rid, q in enumerate(Qs, start=1):
        Hs_rot = H_s @ q
        probe_r = probe_accuracy(Hs_rot, y_s, seed)

        # baseline
        r = base(rid, "baseline", "none", "none")
        r.update({"_probe": probe_r, "_mdiag": compute_mdiag(Hs_rot, H_t, y_s, y_t)})
        rows += score_pair(Hs_rot, H_t, y_s, y_t, frozen, r)

        # P1-P4 (zca_svd / centered_svd) x Oracle/Auto
        for arm, spec in arms.items():
            use_zca = spec["alignment"] == "zca_svd"
            for gname, gs, gt in (("oracle", oracle_s, oracle_t), ("auto", auto_s, auto_t)):
                aligned = align_procrustes(Hs_rot, H_t, gs, gt, use_zca, main_cfg)
                r = base(rid, arm, spec["alignment"], gname)
                r.update({
                    "common_groups": aligned["common_groups"], "rank": aligned["rank"],
                    "_probe": probe_accuracy(aligned["H_s_aligned"], y_s, seed),
                    "_mdiag": compute_mdiag(aligned["H_s_aligned"], aligned["H_t_aligned"], y_s, y_t),
                })
                rows += score_pair(aligned["H_s_aligned"], aligned["H_t_aligned"],
                                   y_s, y_t, frozen, r)

        # ZCA-only stage
        zc = ctrl["zca_only"]
        if zc["enabled"]:
            eps = float(zc["epsilon"])
            Hs_z = zca_whiten(Hs_rot, eps)
            Ht_z = zca_whiten(H_t, eps)
            r = base(rid, "zca_only", "zca_only", "none")
            r.update({"_probe": probe_accuracy(Hs_z, y_s, seed),
                      "_mdiag": compute_mdiag(Hs_z, Ht_z, y_s, y_t)})
            rows += score_pair(Hs_z, Ht_z, y_s, y_t, frozen, r)

        # Harmony stage (parameters locked in posthoc_controls_v2.yaml)
        hc = ctrl["harmony"]
        if hc["enabled"]:
            Ha, Hta, info = harmony_align(
                Hs_rot, H_t, seed=hc["seed"], sigma=hc["sigma"], nclust=hc["nclust"],
                max_iter=hc["max_iter_harmony"], ncores=hc["ncores"])
            r = base(rid, "harmony", "harmony", "none")
            r.update({"_probe": probe_accuracy(Ha, y_s, seed),
                      "_mdiag": compute_mdiag(Ha, Hta, y_s, y_t),
                      "align_nclust": info["align_nclust"],
                      "objective_harmony": info["objective_harmony"]})
            rows += score_pair(Ha, Hta, y_s, y_t, frozen, r)

    print(f"POSTHOC_DONE {stem}: {len(rows)} rows", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--posthoc-config", required=True)
    parser.add_argument("--full-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import yaml
    cfg = load_config(args.config)
    ctrl_all = yaml.safe_load(Path(args.posthoc_config).read_text(encoding="utf-8"))
    ctrl = ctrl_all["posthoc"]
    full_root = Path(args.full_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    code_fp = {"config_sha256": code_fp_sha(args.config),
               "_donor_of": {}, "_coords": {}}
    for donor, sids in cfg["data"]["donors"].items():
        for a, b in zip([int(x) for x in sids][:-1], [int(x) for x in sids][1:]):
            for seed in cfg["graphsage"]["seeds"]:
                stem = f"{a}_to_{b}_seed{seed}"
                code_fp["_donor_of"][stem] = donor
                code_fp["_coords"][stem] = (a, b, int(seed))

    all_rows = []
    rep_paths = sorted(full_root.glob("*/representations/*.npz"))
    for rp in rep_paths:
        all_rows += process_group(rp, ctrl, cfg, code_fp)

    cols = ["donor", "pair_id", "source", "target", "seed", "rotation_id", "arm",
            "alignment", "group", "mask_rule", "LT", "n_evaluable", "mask_sha256",
            "probe", "mdiag", "common_groups", "rank", "align_nclust",
            "objective_harmony", "config_sha256"]
    long_path = out / "primary_v2_rotation_level.csv"
    with long_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)

    write_json(out / "posthoc_effective_config.json", config_fingerprint(
        cfg, args.config, [Path(args.posthoc_config)]))
    print(json.dumps({"status": "POSTHOC_DONE", "rows": len(all_rows),
                      "groups": len(rep_paths), "out": str(long_path)}, indent=2), flush=True)


def code_fp_sha(path: str) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
