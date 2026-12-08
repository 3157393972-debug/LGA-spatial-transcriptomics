#!/usr/bin/env python3
"""Verify G-A supplement completeness and G-B/G-C identity with frozen Table 2."""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

BASE = Path("/root/autodl-tmp/FINAL_GATE_66b8928_20261206")
GA = Path("/root/autodl-tmp/GA_SUPPLEMENT_20261206/OUT")
GA_CFG = "a686e779e07f2c6bebe7ac5531ddd3110b07990b985ed27f9d2d3f0735688499"
BASE_CFG = "7a127271dfe6844de410c87e33a65b02b1fe04ebc7777bf0ceba9bc31c1aa934"
COMMIT = "66b89287097753375243305d4675862d938049b1"
REQ_KEYS = {"H_s", "H_t", "X_pca_s", "X_pca_t", "y_s", "y_t", "coords_s", "coords_t",
            "spot_ids_s", "spot_ids_t", "auto_s", "auto_t", "oracle_s", "oracle_t",
            "donor_axis", "seed", "condition", "hvg_scope", "shared_encoder"}


def main():
    import numpy as np
    errors = []

    # G-A: 27 runs, all fields / config / commit
    ga_runs = sorted(glob.glob(str(GA / "paired" / "shared_hvg" / "*" / "*" / "seed*")))
    if len(ga_runs) != 27:
        errors.append(f"G-A run count {len(ga_runs)} != 27")
    for d in ga_runs:
        p = Path(d)
        if not (p / "trial_result.json").exists():
            errors.append(f"missing trial_result: {d}"); continue
        tr = json.loads((p / "trial_result.json").read_text())
        if tr["config_sha256"] != GA_CFG or tr["git_commit"] != COMMIT:
            errors.append(f"bad provenance: {d}")
        if tr.get("hvg_scope") != "shared_pair" or tr.get("shared_encoder") is not True:
            errors.append(f"bad condition semantics: {d}")
        reps = list((p / "representations").glob("*.npz"))
        if len(reps) != 1:
            errors.append(f"bad rep count {len(reps)}: {d}"); continue
        z = np.load(reps[0], allow_pickle=True)
        missing = REQ_KEYS - set(z.files)
        if missing:
            errors.append(f"missing npz keys {missing}: {d}")
        if str(z["hvg_scope"]) != "shared_pair" or bool(z["shared_encoder"]) is not True:
            errors.append(f"npz semantics mismatch: {d}")
        rec = list(csv.DictReader(open(p / "results" / "trial_raw_records.csv", encoding="utf-8-sig")))
        if len(rec) != 4:
            errors.append(f"trial records {len(rec)} != 4: {d}")

    # G-B/G-C identity with frozen Table 2 seven-arm records.
    # trial_run.py arms use the OFFICIAL 3-arm naming:
    #   trial G0 = centered raw      -> seven-arm G1 (centering only)
    #   trial G7 = centered Auto     -> seven-arm G5 (centered Auto)
    #   trial G8 = centered Oracle   -> seven-arm G6 (centered Oracle)
    # Do NOT compare same-named arms across the two naming schemes.
    TRIAL_TO_SEVEN = {"G0": "G1", "G7": "G5", "G8": "G6"}
    ref = {}
    rp = BASE / "SEVEN_ARM_FULL" / "condition_level_full.csv"
    for r in csv.DictReader(open(rp, encoding="utf-8-sig")):
        if r["arm"] in TRIAL_TO_SEVEN.values():
            ref[(r["condition"], r["donor"], r["pair"], int(r["seed"]), r["arm"])] = (
                float(r["LT"]), float(r["Mdiag"]), r["latent_sha256"])
    max_lt = max_md = 0.0
    n = 0
    for cond in ("indep_hvg", "indep_enc"):
        for d in glob.glob(str(BASE / "OFFICIAL_BATCH" / "paired" / cond / "*" / "*" / "seed*")):
            p = Path(d)
            tr = json.loads((p / "trial_result.json").read_text())
            if tr["config_sha256"] != BASE_CFG or tr["git_commit"] != COMMIT:
                errors.append(f"bad frozen provenance: {d}")
            parts = p.relative_to(BASE / "OFFICIAL_BATCH" / "paired" / cond).parts
            donor, pair, seed_dir = parts
            seed = int(seed_dir.replace("seed", ""))
            for r in csv.DictReader(open(p / "results" / "trial_raw_records.csv", encoding="utf-8-sig")):
                seven_arm = TRIAL_TO_SEVEN.get(r["arm"])
                if seven_arm is None:
                    continue
                k = (cond, donor, pair, seed, seven_arm)
                if k in ref:
                    lt, md, sha = ref[k]
                    max_lt = max(max_lt, abs(float(r["LT"]) - lt))
                    max_md = max(max_md, abs(float(r["Mdiag"]) - md))
                    if r["latent_sha256"] != sha:
                        errors.append(f"latent sha mismatch {k}")
                    n += 1
    if n != 162:
        errors.append(f"Table2 identity records {n} != 162")
    if max_lt != 0 or max_md != 0:
        errors.append(f"Table2 numeric drift LT={max_lt} Mdiag={max_md}")

    audit = {"status": "PASS" if not errors else "FAIL",
             "ga_runs": len(ga_runs), "table2_identity_records": n,
             "max_lt_abs_diff_vs_table2": max_lt, "max_mdiag_abs_diff_vs_table2": max_md,
             "errors": errors[:30], "errors_total": len(errors)}
    out = Path("/root/autodl-tmp/GA_SUPPLEMENT_20261206/ga_acceptance.json")
    out.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
