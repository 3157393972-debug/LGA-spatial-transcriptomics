#!/usr/bin/env python3
"""Verify the recovered Table 1 G3/G4 uncentered-Procrustes source records.

Checks record completeness, protocol flags, frozen-asset identity and all
published/donor-level statistics without retraining or recomputing the LT values.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import statistics

T_CRIT_DF2 = 4.302652729911275
SUB = Path("source_data/primary/uncentered_procrustes")
CODE = Path("analysis/protocol_v2/g0_g8")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_csv(root: Path, rel: Path):
    with (root / rel).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def ci(vals):
    a = list(map(float, vals))
    m = statistics.mean(a)
    sd = statistics.stdev(a)
    h = T_CRIT_DF2 * sd / math.sqrt(len(a))
    return m, sd, m - h, m + h


def eq(name, got, expected, tol=1e-8):
    if not math.isfinite(float(got)) or not math.isfinite(float(expected)) or abs(float(got) - float(expected)) > tol:
        raise AssertionError(f"{name}: got {got}, expected {expected}, tol {tol}")


def main(root: Path) -> int:
    checks = []
    full = read_csv(root, SUB / "G0_G8_factorial_long.csv")
    g34 = read_csv(root, SUB / "G3_G4_rotation_level.csv")
    summary = {r["group_code"]: r for r in read_csv(root, SUB / "G0_G8_factorial_from_frozen.csv")}
    assets = {(r["pair_id"], int(r["seed"])): r
              for r in read_csv(root, SUB / "asset_index_sha256.csv")}
    meta = json.loads((root / SUB / "G0_G8_factorial_meta.json").read_text(encoding="utf-8"))
    prov = json.loads((root / SUB / "REMOTE_DOWNLOAD_PROVENANCE.json").read_text(encoding="utf-8"))
    ci_rows = {r["contrast"]: r for r in read_csv(
        root, SUB / "G3_vs_G5_G4_vs_G6_donor_paired_ci.csv")}

    # Archived original is intact and the 540-row file is a verbatim subset.
    eq("archived long row count", len(full), 2430)
    eq("G3/G4 rotation row count", len(g34), 540)
    for filename, digest in prov["files"].items():
        if sha256(root / SUB / filename) != digest:
            raise AssertionError(f"original output SHA mismatch: {filename}")
    raw = (root / SUB / "G0_G8_factorial_long.csv").read_bytes().splitlines(keepends=True)
    raw_subset = raw[0] + b"".join(line for line in raw[1:] if line.startswith((b"G3,", b"G4,")))
    if raw_subset != (root / SUB / "G3_G4_rotation_level.csv").read_bytes():
        raise AssertionError("G3/G4 byte-for-byte subset mismatch")
    checks.append("recovered original SHA matches REMOTE_DOWNLOAD_PROVENANCE")
    full_keys = {(r["group_code"], r["donor"], r["pair_id"], r["seed"], r["rotation_id"]) for r in full}
    g34_keys = {(r["group_code"], r["donor"], r["pair_id"], r["seed"], r["rotation_id"]) for r in g34}
    if len(full_keys) != 2430 or len(g34_keys) != 540:
        raise AssertionError("duplicate rotation-level records")
    expected_subset = {(r["group_code"], r["donor"], r["pair_id"], r["seed"], r["rotation_id"])
                       for r in full if r["group_code"] in ("G3", "G4")}
    if g34_keys != expected_subset:
        raise AssertionError("540-row file is not a verbatim G3/G4 subset")
    checks.append("540/540 unique; verbatim subset of the 2430-row original")

    # Protocol flags and 27 x 10 grid.
    by_group = Counter(r["group_code"] for r in g34)
    if by_group != Counter({"G3": 270, "G4": 270}):
        raise AssertionError(f"group counts {by_group}")
    expected_groups = {f"G{i}" for i in range(9)}
    if Counter(r["group_code"] for r in full) != Counter({g: 270 for g in expected_groups}):
        raise AssertionError("all nine arms must contain 270 records")
    if len(assets) != 27:
        raise AssertionError("expected 27 distinct assets")
    all_grid = defaultdict(set)
    for r in full:
        pair, seed_s = r["pair_id"].split("|")
        seed = int(seed_s.removeprefix("seed"))
        if int(r["seed"]) != seed or not 0 <= float(r["LT"]) <= 1:
            raise AssertionError("invalid seed or LT")
        all_grid[(r["group_code"], pair, seed)].add(int(r["rotation_id"]))
    if set(all_grid) != {(g, p, s) for g in expected_groups for p, s in assets} or any(v != set(range(1, 11)) for v in all_grid.values()):
        raise AssertionError("incomplete nine-arm rotation grid")
    grid = defaultdict(set)
    for r in g34:
        pair, seed_s = r["pair_id"].split("|")
        if r["seed"] != seed_s.replace("seed", ""):
            raise AssertionError(f"seed mismatch in {r}")
        grid[(pair, int(r["seed"]))].add(int(r["rotation_id"]))
        if r["group_code"] == "G3":
            if (r["mode"], r["centering"], r["zca"], r["procrustes"]) != ("auto", "0", "0", "1"):
                raise AssertionError("G3 protocol flags wrong")
        else:
            if (r["mode"], r["centering"], r["zca"], r["procrustes"]) != ("oracle", "0", "0", "1"):
                raise AssertionError("G4 protocol flags wrong")
    if set(grid) != set(assets) or any(v != set(range(1, 11)) for v in grid.values()):
        raise AssertionError("expected 27 pair-seed groups x rotations 1..10")
    checks.append("27 pair-seed x 10 rotations; G3 auto / G4 oracle; no centering, no ZCA")

    # Frozen assets and producer code identities.
    cfg_sha = sha256(root / CODE / "config/primary_protocol_v2.yaml")
    eval_sha = sha256(root / CODE / "src/evaluate.py")
    if cfg_sha != meta["config_sha256"] or eval_sha != meta["evaluate_sha256"]:
        raise AssertionError("included config/evaluate SHA does not match producer meta")
    for r in g34:
        pair, seed_s = r["pair_id"].split("|")
        a = assets[(pair, int(seed_s.replace("seed", "")))]
        if r["mask_sha256"] != a["frozen_mask_index_sha256"]:
            raise AssertionError(f"mask mismatch {r['pair_id']}")
        if int(r["n_evaluable"]) != int(a["n_evaluable"]):
            raise AssertionError(f"population mismatch {r['pair_id']}")
        if r["config_sha256"] != cfg_sha or r["evaluate_sha256"] != eval_sha:
            raise AssertionError(f"code SHA mismatch {r['pair_id']}")
        expected_common = 5 if (r["group_code"] == "G4" and r["donor"] == "D2") else 7
        if int(r["common_groups"]) != expected_common:
            raise AssertionError(f"common group count mismatch {r['pair_id']} {r['group_code']}")
    checks.append("all 540 rows match archived mask/population/rotation-count index and code SHA; NPZ bytes not read")

    # Donor/overall statistics recomputed from the archived rotation-level rows.
    stats = {}
    for code in (f"G{i}" for i in range(9)):
        sub = [r for r in full if r["group_code"] == code]
        per_pair = defaultdict(list)
        for r in sub:
            per_pair[(r["donor"], r["pair_id"], int(r["seed"]))].append(float(r["LT"]))
        per_donor = defaultdict(list)
        for (donor, _, _), vals in per_pair.items():
            per_donor[donor].append(statistics.mean(vals))
        donors = [statistics.mean(per_donor[d]) for d in ("D1", "D2", "D3")]
        m, sd, lo, hi = ci(donors)
        stats[code] = {"donors": donors, "mean": m, "sd": sd, "lo": lo, "hi": hi}
        if code not in summary:
            raise AssertionError(f"missing summary: {code}")
        if code in summary:
            for d, val in zip(("D1", "D2", "D3"), donors):
                eq(f"{code} {d}", val, summary[code][d])
            eq(f"{code} mean vs summary", m, summary[code]["mean_LT"])
            eq(f"{code} donor SD vs summary", sd, summary[code]["donor_sd"])
            eq(f"{code} CI low vs summary", lo, summary[code]["ci95_t_df2_low"])
            eq(f"{code} CI high vs summary", hi, summary[code]["ci95_t_df2_high"])
    eq("G3 manuscript rounding", round(stats["G3"]["mean"], 4), 0.5382, 0)
    eq("G4 manuscript rounding", round(stats["G4"]["mean"], 4), 0.5875, 0)
    checks.append("All nine arms: 27 donor means, nine overall means, SDs and CIs reproduced; G3 0.5382, G4 0.5875")

    # Paired uncentered-minus-centered contrasts.
    for name, u, c in (("G3_minus_G5", "G3", "G5"), ("G4_minus_G6", "G4", "G6")):
        uu = {(r["pair_id"], int(r["seed"]), int(r["rotation_id"])): float(r["LT"])
              for r in full if r["group_code"] == u}
        cc = {(r["pair_id"], int(r["seed"]), int(r["rotation_id"])): float(r["LT"])
              for r in full if r["group_code"] == c}
        if set(uu) != set(cc):
            raise AssertionError(f"{name} rotation keys differ")
        diffs = defaultdict(list)
        for k in uu:
            pair, seed_s = k[0].split("|")
            donor = next(d for d, ps in {"D1": ("151507", "151508", "151509", "151510"),
                                          "D2": ("151669", "151670", "151671", "151672"),
                                          "D3": ("151673", "151674", "151675", "151676")}.items()
                         if pair.split("_to_")[0] in ps)
            diffs[donor].append(uu[k] - cc[k])
        vals = [statistics.mean(diffs[d]) for d in ("D1", "D2", "D3")]
        m, sd, lo, hi = ci(vals)
        row = ci_rows[name]
        for d, key in zip(("D1", "D2", "D3"), ("D1_paired_diff", "D2_paired_diff", "D3_paired_diff")):
            eq(f"{name} {d}", vals[("D1", "D2", "D3").index(d)], row[key])
        eq(f"{name} mean", m, row["mean_paired_diff"])
        eq(f"{name} sd", sd, row["donor_sd"])
        eq(f"{name} ci low", lo, row["ci95_low"])
        eq(f"{name} ci high", hi, row["ci95_high"])
        if not (lo < 0 < hi):
            raise AssertionError(f"{name} CI unexpectedly excludes zero")
    checks.append("G3-G5 and G4-G6 donor paired contrasts and CIs reproduced; both cross zero")

    report = {"status": "PASS", "checks": checks,
              "all_arms": stats, "G3": stats["G3"], "G4": stats["G4"],
              "paired_G3_minus_G5": ci_rows["G3_minus_G5"]["mean_paired_diff"],
              "paired_G4_minus_G6": ci_rows["G4_minus_G6"]["mean_paired_diff"]}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    raise SystemExit(main(root))
