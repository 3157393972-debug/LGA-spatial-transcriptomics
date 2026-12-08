#!/usr/bin/env python3
"""Official unified-v3 batch runner: 54 paired + 36 independent fits.

The runner is idempotent: complete run directories are skipped and logged,
incomplete directories are refused, and no historical asset is written.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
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


def build_plan(cfg: dict) -> dict:
    seeds = [int(s) for s in cfg["graphsage"]["seeds"]]
    conditions = cfg["experiments"]["table2_table_s4"]["conditions"]
    paired, independent = [], []
    for donor, sections in cfg["data"]["donors"].items():
        sids = [int(s) for s in sections]
        for pname, (a, b) in zip(PAIR_NAMES, zip(sids[:-1], sids[1:])):
            for cond in conditions:
                for seed in seeds:
                    paired.append({
                        "donor": donor, "pair": pname, "source": a, "target": b,
                        "condition": cond, "seed": seed,
                    })
    for donor, sections in cfg["data"]["donors"].items():
        for sid_raw in sections:
            for seed in seeds:
                independent.append({"donor": donor, "section": int(sid_raw), "seed": seed})
    return {"paired": paired, "independent": independent}


def run_one(cmd: list[str], log_path: Path, entry: dict) -> dict:
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True)
    rec = dict(entry)
    rec.update({
        "command": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout[-4000:],
        "stderr": proc.stderr[-4000:],
        "elapsed_sec": round(time.time() - t0, 2),
    })
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if proc.returncode != 0:
        raise SystemExit(f"batch step failed: {' '.join(cmd)}\n{proc.stderr[-2000:]}")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", choices=["all", "paired", "independent"], default="all")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ident = git_identity(HERE)
    plan = build_plan(cfg)
    manifest = {
        "status": "BATCH_PLANNED" if args.dry_run else "BATCH_RUNNING",
        "config_sha256": sha256_file(args.config),
        "git": ident,
        "expected": {
            "paired_runs": len(plan["paired"]),
            "independent_fits": len(plan["independent"]),
            "paired_records": 162,
            "independent_records": 243,
            "total_records": 405,
        },
        "plan": plan,
        "output_root": str(out),
        "dry_run": args.dry_run,
        "only": args.only,
    }
    write_json(out / "batch_manifest.json", manifest)
    log_path = out / "batch_log.jsonl"
    if args.dry_run:
        print(json.dumps(manifest["expected"], indent=2))
        return

    if args.only in ("all", "paired"):
        for e in plan["paired"]:
            target = out / "paired" / e["condition"] / e["donor"] / e["pair"] / f"seed{e['seed']}"
            if (target / "trial_result.json").exists():
                print(f"SKIP_COMPLETE paired {target}", flush=True)
                continue
            if target.exists() and any(target.iterdir()):
                raise SystemExit(f"REFUSE incomplete existing run: {target}")
            target.mkdir(parents=True)
            cmd = [sys.executable, str(HERE / "scripts" / "trial_run.py"),
                   "--config", args.config, "--out", str(target),
                   "--source", str(e["source"]), "--target", str(e["target"]),
                   "--seed", str(e["seed"]), "--condition", e["condition"]]
            run_one(cmd, log_path, {"kind": "paired", **e, "out": str(target)})

    if args.only in ("all", "independent"):
        for e in plan["independent"]:
            target = out / "independent" / str(e["section"]) / f"seed{e['seed']}"
            if (target / "trial_result.json").exists():
                print(f"SKIP_COMPLETE independent {target}", flush=True)
                continue
            if target.exists() and any(target.iterdir()):
                raise SystemExit(f"REFUSE incomplete existing run: {target}")
            target.mkdir(parents=True)
            cmd = [sys.executable, str(HERE / "scripts" / "trial_independent.py"),
                   "--config", args.config, "--out", str(target),
                   "--source", str(e["section"]), "--seed", str(e["seed"]),
                   "--single-section"]
            run_one(cmd, log_path, {"kind": "independent", **e, "out": str(target)})

    manifest["status"] = "BATCH_DONE"
    write_json(out / "batch_manifest.json", manifest)
    print(json.dumps(manifest["expected"], indent=2), flush=True)


if __name__ == "__main__":
    main()
