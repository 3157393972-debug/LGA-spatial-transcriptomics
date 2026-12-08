"""Remote-side G0-G8 factorial computation on frozen Protocol v2 assets.

Run only on the AutoDL host where the frozen Procrustes report was generated.
No training. No historical file modification.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/root/autodl-tmp/lga_protocol_v2")
SRC = ROOT / "code/src"
CFG_PATH = ROOT / "code/config/primary_protocol_v2.yaml"
FULL = ROOT / "full"
REF_CSV = ROOT / "posthoc_out/primary_v2_rotation_level.csv"
OUT = ROOT / "g0_g8_out"
sys.path.insert(0, str(SRC))

from protocol import load_config  # noqa: E402
from evaluate import align_procrustes, center, lt_accuracy, zca_whiten  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
cfg = load_config(str(CFG_PATH))
EVAL_EPS = float(cfg["alignment"]["zca_epsilon"])
T_DF2 = 4.302652729911275


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def align_raw_procrustes(Hs: np.ndarray, Ht: np.ndarray,
                         gs: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    gs = np.asarray(gs).astype(str)
    gt = np.asarray(gt).astype(str)
    common = sorted(set(gs.tolist()) & set(gt.tolist()))
    if len(common) < 2:
        raise ValueError("insufficient common groups")
    Cs = np.asarray([Hs[gs == g].mean(axis=0) for g in common])
    Ct = np.asarray([Ht[gt == g].mean(axis=0) for g in common])
    U, _, Vt = np.linalg.svd(Cs.T @ Ct, full_matrices=True)
    rot = U @ Vt
    return Hs @ rot, Ht, len(common)


def group_arrays(z, kind: str) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(z[f"{kind}_s"]).astype(str), np.asarray(z[f"{kind}_t"]).astype(str)


def donor_summary(rows: list[dict]) -> tuple[dict[str, float], float, float]:
    per_pair: dict[tuple[str, str, int], list[float]] = {}
    for r in rows:
        per_pair.setdefault((r["donor"], r["pair_id"], r["seed"]), []).append(float(r["LT"]))
    per_donor: dict[str, list[float]] = {}
    for (donor, _, _), vals in per_pair.items():
        per_donor.setdefault(donor, []).append(float(np.mean(vals)))
    donor_means = {d: float(np.mean(v)) for d, v in sorted(per_donor.items())}
    overall = float(np.mean(list(donor_means.values())))
    sd = float(np.std(list(donor_means.values()), ddof=1))
    return donor_means, overall, sd


GROUPS = [
    ("G0", "Baseline", False, False, False, "none"),
    ("G1", "Centering-only", True, False, False, "none"),
    ("G2", "ZCA-only", True, True, False, "none"),
    ("G3", "Procrustes-only", False, False, True, "auto"),
    ("G4", "Procrustes-only", False, False, True, "oracle"),
    ("G5", "Centered Procrustes", True, False, True, "auto"),
    ("G6", "Centered Procrustes", True, False, True, "oracle"),
    ("G7", "ZCA-assisted Procrustes", True, True, True, "auto"),
    ("G8", "ZCA-assisted Procrustes", True, True, True, "oracle"),
]

rep_paths = sorted(FULL.glob("*/representations/*.npz"))
if len(rep_paths) != 27:
    raise RuntimeError(f"Expected 27 frozen representation files, got {len(rep_paths)}")

config_sha = sha256_file(CFG_PATH)
evaluate_sha = sha256_file(SRC / "evaluate.py")
long_rows: list[dict] = []

for rp in rep_paths:
    folder = rp.parent.parent.name
    donor, stem = folder.split("_", 1)
    src, tgt_seed = stem.split("_to_", 1)
    tgt, seed_part = tgt_seed.split("_seed", 1)
    seed = int(seed_part)
    q_path = rp.parents[1] / "perturbations" / "source_rotations.npz"
    mask_path = rp.parents[1] / "masks" / "frozen_common_class_indices.npy"
    z = np.load(rp, allow_pickle=True)
    Hs = np.asarray(z["H_s"], dtype=np.float64)
    Ht = np.asarray(z["H_t"], dtype=np.float64)
    y_s, y_t = np.asarray(z["y_s"]).astype(str), np.asarray(z["y_t"]).astype(str)
    idx = np.asarray(np.load(mask_path), dtype=np.int64)
    frozen = {"indices": idx, "sha256": hashlib.sha256(np.ascontiguousarray(idx).tobytes()).hexdigest()}
    Qs = np.asarray(np.load(q_path)["Q"], dtype=np.float64)
    if Qs.shape != (10, Hs.shape[1], Hs.shape[1]):
        raise RuntimeError(f"Unexpected Q shape {Qs.shape} for {rp}")
    gs_auto, gt_auto = group_arrays(z, "auto")
    gs_orc, gt_orc = group_arrays(z, "oracle")

    for rid, q in enumerate(Qs, start=1):
        Hs_rot = Hs @ q
        for code, label, do_center, do_zca, do_proc, mode in GROUPS:
            S, T = Hs_rot, Ht
            common_n = 0
            if do_center and not do_zca:
                S, T = center(S), center(T)
            elif do_zca:
                S, T = zca_whiten(S, EVAL_EPS), zca_whiten(T, EVAL_EPS)
            if do_proc:
                gs, gt = (gs_orc, gt_orc) if mode == "oracle" else (gs_auto, gt_auto)
                if do_zca or do_center:
                    al = align_procrustes(Hs_rot, Ht, gs, gt, do_zca, cfg)
                    S, T = al["H_s_aligned"], al["H_t_aligned"]
                    common_n = int(al["common_groups"])
                else:
                    S, T, common_n = align_raw_procrustes(Hs_rot, Ht, gs, gt)
            res = lt_accuracy(S, T, y_s, y_t, "frozen_common_class", frozen)
            long_rows.append({
                "group_code": code,
                "group_label": label,
                "donor": donor,
                "pair_id": stem.replace("_seed", "|seed"),
                "seed": seed,
                "rotation_id": rid,
                "centering": int(do_center),
                "zca": int(do_zca),
                "procrustes": int(do_proc),
                "mode": mode,
                "LT": float(res["LT"]),
                "n_evaluable": int(res["n_evaluable"]),
                "mask_sha256": res["mask_sha256"],
                "common_groups": common_n,
                "config_sha256": config_sha,
                "evaluate_sha256": evaluate_sha,
            })

long_path = OUT / "G0_G8_factorial_long.csv"
with long_path.open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(long_rows[0].keys()))
    w.writeheader()
    w.writerows(long_rows)

with REF_CSV.open(encoding="utf-8-sig", newline="") as f:
    ref_rows = [r for r in csv.DictReader(f)
                if r["mask_rule"] == "frozen_common_class" and int(r["rotation_id"]) >= 1]

ref_map = {
    "G0": ("baseline", "none"),
    "G2": ("zca_only", "none"),
    "G5": ("P4", "auto"),
    "G6": ("P4", "oracle"),
    "G7": ("P2", "auto"),
    "G8": ("P2", "oracle"),
}
ref_values = {}
for code, (arm, group) in ref_map.items():
    sub = [{"donor": r["donor"], "pair_id": r["pair_id"], "seed": int(r["seed"]), "LT": float(r["LT"])}
           for r in ref_rows if r["arm"] == arm and r["group"] == group]
    _, overall, _ = donor_summary(sub)
    ref_values[code] = overall

summary = []
for code, label, do_center, do_zca, do_proc, mode in GROUPS:
    rows = [r for r in long_rows if r["group_code"] == code]
    donors, overall, sd = donor_summary(rows)
    ref_val = ref_values.get(code)
    summary.append({
        "group_code": code,
        "group_label": label,
        "centering": "yes" if do_center else "no",
        "zca": "yes" if do_zca else "no",
        "procrustes": "yes" if do_proc else "no",
        "mode": mode,
        "mean_LT": f"{overall:.8f}",
        "mean_LT_4dp": f"{overall:.4f}",
        "donor_sd": f"{sd:.8f}",
        "ci95_t_df2_low": f"{overall - T_DF2 * sd / np.sqrt(3):.8f}",
        "ci95_t_df2_high": f"{overall + T_DF2 * sd / np.sqrt(3):.8f}",
        "D1": f"{donors['D1']:.8f}",
        "D2": f"{donors['D2']:.8f}",
        "D3": f"{donors['D3']:.8f}",
        "reference_value": "" if ref_val is None else f"{ref_val:.8f}",
        "abs_diff_to_reference": "" if ref_val is None else f"{abs(overall - ref_val):.3e}",
        "n_donors": 3,
        "n_pair_seed": 27,
        "n_rotation_level": len(rows),
        "evaluation": "frozen common-class target mask; source-to-target nearest-neighbor cosine",
        "source": "Protocol v2 frozen representations + frozen source rotations, computed on original AutoDL host",
    })

summary_path = OUT / "G0_G8_factorial_from_frozen.csv"
with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    w.writeheader()
    w.writerows(summary)

maxdiff = max((float(r["abs_diff_to_reference"]) for r in summary if r["abs_diff_to_reference"]), default=0.0)
notes = f"""# G0–G8 factorial table from frozen Protocol v2 assets (original AutoDL host)

- Scope: 27 frozen pair-seed groups x 10 frozen source orthogonal rotations = 270 rotation-level observations per arm.
- Evaluation: identical frozen common-class target mask, source-to-target nearest-neighbor cosine LT.
- No retraining. No historical file overwritten.
- Host: {np.__version__} numpy; original AutoDL environment that produced the frozen Protocol v2 report.
- Procrustes-only (G3/G4) = raw group-centroid SVD with no centering and no ZCA.
- G6 = P4 Oracle. G8 = P2 Oracle. Same evaluation protocol, different preprocessing/alignment.
- Anchored arms G0/G2/G5/G6/G7/G8 match `posthoc_out/primary_v2_rotation_level.csv`; max absolute difference = {maxdiff:.3e}.

| Group | Centering | ZCA | Procrustes | Mode | Mean LT |
|---|---|---|---|---|---:|
"""
for r in summary:
    notes += f"| {r['group_code']} | {r['centering']} | {r['zca']} | {r['procrustes']} | {r['mode']} | {r['mean_LT_4dp']} |\n"
(OUT / "G0_G8_factorial_notes.md").write_text(notes, encoding="utf-8")

meta = {
    "generated_at": __import__("datetime").datetime.now().astimezone().isoformat(),
    "no_retraining": True,
    "historical_files_overwritten": False,
    "host": "AutoDL original Protocol v2 environment",
    "numpy_version": np.__version__,
    "n_groups": 27,
    "n_rotations_per_group": 10,
    "n_rows_per_arm": 270,
    "arms": len(GROUPS),
    "long_rows": len(long_rows),
    "config_sha256": config_sha,
    "evaluate_sha256": evaluate_sha,
    "max_abs_diff_to_existing_anchors": maxdiff,
    "outputs": [long_path.name, summary_path.name, "G0_G8_factorial_notes.md"],
}
(OUT / "G0_G8_factorial_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

print(json.dumps({
    "summary": summary,
    "max_abs_diff_to_existing_anchors": maxdiff,
    "out": str(OUT),
    "experiments_stopped": True,
}, indent=2, ensure_ascii=False))
