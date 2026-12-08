#!/usr/bin/env python3
"""G-A supplement: 27 paired runs (shared_pair HVG + shared encoder).

Uses frozen code commit 66b8928. Writes ONLY to a new output root.
Never touches OFFICIAL_BATCH or any frozen asset.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE_FROZEN = Path("/root/autodl-tmp/FINAL_GATE_66b8928_20261206/unified_rebuild_20261206")
sys.path.insert(0, str(HERE_FROZEN / "src"))
from protocol import load_config, sha256_file, write_json  # noqa: E402

PAIR_NAMES = ["AB", "BC", "CD"]
CONDITION = "shared_hvg"


def git_identity() -> dict:
    def run(args):
        return subprocess.run(["git", *args], cwd=str(HERE_FROZEN), check=True,
                              capture_output=True, text=True).stdout.strip()
    return {"commit": run(["rev-parse", "HEAD"]),
            "status_porcelain": run(["status", "--porcelain"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    spec = cfg["experiments"]["table2_table_s4"]["conditions"][CONDITION]
    assert spec["hvg_scope"] == "shared_pair" and spec["shared_encoder"] is True

    plan = []
    for donor, sections in cfg["data"]["donors"].items():
        sids = [int(s) for s in sections]
        for pname, (a, b) in zip(PAIR_NAMES, zip(sids[:-1], sids[1:])):
            for seed in (42, 123, 456):
                plan.append({"donor": donor, "pair": pname, "source": a, "target": b,
                             "condition": CONDITION, "seed": seed})
    assert len(plan) == 27

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ident = git_identity()
    manifest = {
        "status": "GA_PLANNED" if args.dry_run else "GA_RUNNING",
        "purpose": "G-A shared_pair HVG + shared encoder, 27 paired representations",
        "condition": CONDITION, "condition_spec": spec,
        "config_path": args.config, "config_sha256": sha256_file(args.config),
        "base_config_sha256": "7a127271dfe6844de410c87e33a65b02b1fe04ebc7777bf0ceba9bc31c1aa934",
        "git": ident, "expected_runs": len(plan), "plan": plan,
        "output_root": str(out), "dry_run": args.dry_run,
        "note": "Only new output root is written. Frozen Table2 assets are read-only inputs.",
    }
    write_json(out / "ga_batch_manifest.json", manifest)
    if args.dry_run:
        print(json.dumps({"expected_runs": len(plan), "config_sha256": manifest["config_sha256"],
                          "git": ident}, indent=2), flush=True)
        return

    log = out / "ga_batch_log.jsonl"
    done = 0
    for e in plan:
        target = out / "paired" / CONDITION / e["donor"] / e["pair"] / f"seed{e['seed']}"
        if (target / "trial_result.json").exists():
            print(f"SKIP_COMPLETE {target}", flush=True)
            done += 1
            continue
        if target.exists() and any(target.iterdir()):
            raise SystemExit(f"REFUSE incomplete existing run: {target}")
        target.mkdir(parents=True)
        cmd = [sys.executable, str(HERE_FROZEN / "scripts" / "trial_run.py"),
               "--config", args.config, "--out", str(target),
               "--source", str(e["source"]), "--target", str(e["target"]),
               "--seed", str(e["seed"]), "--condition", CONDITION]
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=str(HERE_FROZEN), capture_output=True, text=True)
        rec = dict(e)
        rec.update({"returncode": proc.returncode, "elapsed_sec": round(time.time() - t0, 2),
                    "stdout": proc.stdout[-3000:], "stderr": proc.stderr[-3000:]})
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if proc.returncode != 0:
            raise SystemExit(f"GA step failed: {target}\n{proc.stderr[-3000:]}")
        done += 1
        print(f"DONE {done}/27 {e['donor']}/{e['pair']}/seed{e['seed']} "
              f"{round(time.time()-t0,1)}s", flush=True)

    manifest["status"] = "GA_DONE"
    manifest["completed_runs"] = done
    write_json(out / "ga_batch_manifest.json", manifest)
    print(json.dumps({"status": "GA_DONE", "completed_runs": done}, indent=2), flush=True)


if __name__ == "__main__":
    main()
