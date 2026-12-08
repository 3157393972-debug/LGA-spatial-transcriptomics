#!/usr/bin/env python3
"""Collect 162 + 243 formal raw records and regenerate all five tables.

No historical raw record is read. The paired G8_ZCA validation arm is kept in
each run directory but excluded from the formal 162-record Table2 set.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from protocol import load_config, sha256_file, write_json  # noqa: E402


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--batch-root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    batch_root = Path(args.batch_root)

    paired_paths = sorted(batch_root.glob("paired/*/*/*/seed*/results/trial_raw_records.csv"))
    paired = []
    for p in paired_paths:
        if not (p.parent.parent / "trial_result.json").exists():
            raise SystemExit(f"FAIL_FAST paired run missing trial_result.json: {p.parent.parent}")
        paired.extend(read_csv(p))
    formal_paired = [r for r in paired if r.get("arm") in ("G0", "G8", "G7")
                     and r.get("cond") in cfg["experiments"]["table2_table_s4"]["conditions"]]

    seeds = [int(s) for s in cfg["graphsage"]["seeds"]]
    conditions = list(cfg["experiments"]["table2_table_s4"]["conditions"])
    expected_pair_ids = set()
    expected_independent = set()
    for sections in cfg["data"]["donors"].values():
        sids = [int(s) for s in sections]
        for a, b in zip(sids[:-1], sids[1:]):
            expected_pair_ids.add(f"{a}_to_{b}")
        for sid in sids:
            for seed in seeds:
                expected_independent.add((sid, seed))
    expected_paired_keys = {
        (cond, pid, seed, arm)
        for cond in conditions for pid in expected_pair_ids
        for seed in seeds for arm in ("G0", "G8", "G7")
    }
    actual_paired_keys = Counter(
        (r.get("cond"), r.get("pair_id"), int(r.get("seed", -1)), r.get("arm"))
        for r in formal_paired)
    if len(paired_paths) != 54:
        raise SystemExit(f"FAIL_FAST expected 54 paired run directories, got {len(paired_paths)}")
    if len(formal_paired) != 162 or set(actual_paired_keys) != expected_paired_keys \
            or any(v != 1 for v in actual_paired_keys.values()):
        raise SystemExit("FAIL_FAST paired records are not exactly 54 runs x 3 formal arms; "
                         f"rows={len(formal_paired)}, unique_keys={len(actual_paired_keys)}")

    indep_results = sorted(batch_root.glob("independent/*/seed*/trial_result.json"))
    if len(indep_results) != 36:
        raise SystemExit(f"FAIL_FAST expected 36 independent runs, got {len(indep_results)}")
    actual_independent = set()
    for p in indep_results:
        sid, seed_dir = p.parent.parent.name, p.parent.name
        if not seed_dir.startswith("seed"):
            raise SystemExit(f"FAIL_FAST bad independent run directory: {p.parent}")
        actual_independent.add((int(sid), int(seed_dir[4:])))
        if not list(p.parent.glob("representations/*_independent.npz")):
            raise SystemExit(f"FAIL_FAST independent run missing frozen latent: {p.parent}")
    if actual_independent != expected_independent:
        raise SystemExit("FAIL_FAST independent run set does not match frozen design matrix")

    t2_raw = out / "unified_v3_table2_raw_records.csv"
    write_csv(t2_raw, formal_paired)

    t3_raw = out / "unified_v3_table3_raw_records.csv"
    subprocess.run([sys.executable, str(HERE / "scripts" / "posthoc_independent.py"),
                    "--config", args.config, "--batch-root", str(batch_root),
                    "--out", str(t3_raw)], cwd=str(HERE), check=True)
    n_t3 = len(read_csv(t3_raw))
    if n_t3 != 243:
        raise SystemExit(f"FAIL_FAST expected 243 Table3 records, got {n_t3}")

    subprocess.run([sys.executable, str(HERE / "scripts" / "build_all_tables.py"),
                    "--t2-raw", str(t2_raw), "--t3-raw", str(t3_raw),
                    "--t3-mask", "both", "--strict", "--out", str(out / "generated_tables")],
                   cwd=str(HERE), check=True)

    manifest = {
        "status": "FIVE_TABLES_GENERATED",
        "config_sha256": sha256_file(args.config),
        "batch_root": str(batch_root),
        "n_paired_run_files": len(paired_paths),
        "n_paired_raw_rows_found": len(paired),
        "n_paired_formal_rows": len(formal_paired),
        "n_independent_runs": len(indep_results),
        "n_independent_formal_rows": n_t3,
        "design_matrix_check": "PASS",
        "raw_sha256": {t2_raw.name: sha256_file(t2_raw), t3_raw.name: sha256_file(t3_raw)},
    }
    write_json(out / "collect_and_summarize_manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
