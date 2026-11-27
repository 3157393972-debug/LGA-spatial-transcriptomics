#!/usr/bin/env python3
"""Check and summarize matched paired-training union-minus-hist outcomes."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SEEDS = (42, 123, 456)
STAGES = ("unrotated_baseline", "unrotated_oracle", "rotation_mean_rotated",
          "rotation_mean_zca_only", "rotation_mean_oracle", "rotation_mean_auto_gt",
          "rotation_mean_auto_pseudo", "rotation_mean_source")


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    root = args.result_dir
    manifest = json.loads((root / "manifest.json").read_text())
    pairs = tuple(manifest["pairs"])
    assert len(pairs) in (3, 9) and manifest["seeds"] == list(SEEDS)
    records = list(csv.DictReader((root / "pair_stage_summary.csv").open()))
    assert len(records) == len(pairs) * len(SEEDS) * 2 * 8, len(records)
    lookup = {}
    for row in records:
        key = (row["pair"], int(row["seed"]), row["rule"], row["stage"])
        assert key not in lookup, key
        lookup[key] = row
    expected = {(p, s, rule, stage) for p in pairs for s in SEEDS
                for rule in ("hist", "union") for stage in STAGES}
    assert set(lookup) == expected, "Missing or extra stage records"

    for pair in pairs:
        source, target = pair.split('->')
        for seed in SEEDS:
            for rule in ('hist', 'union'):
                path = root / f'pair_{source}_{target}_seed{seed}_{rule}.json'
                record = json.loads(path.read_text())
                assert (record['pair'], record['seed'], record['rule']) == (pair, seed, rule)
                rotations = record['metrics']['rotations']
                assert len(rotations) == manifest['rotations_per_run'] == 10
                for stage, key in (('rotation_mean_auto_gt', 'auto_gt'),
                                   ('rotation_mean_oracle', 'oracle'),
                                   ('rotation_mean_rotated', 'rotated')):
                    raw = float(np.mean([x[key]['lt_fixed'] for x in rotations]))
                    summary = float(lookup[pair, seed, rule, stage]['lt_fixed'])
                    assert abs(raw - summary) <= 1e-12, (path, stage)

    deltas = []
    for pair in pairs:
        for seed in SEEDS:
            for stage in STAGES:
                h, u = (lookup[pair, seed, rule, stage] for rule in ("hist", "union"))
                assert h["n_target_fixed"] == u["n_target_fixed"], (pair, seed, stage)
                for field in ("lt_fixed", "lt_archived_dynamic", "mdiag"):
                    if (h[field] == "") != (u[field] == ""):
                        raise ValueError(f"Missing paired {field}: {pair}, {seed}, {stage}")
                deltas.append({"pair": pair, "seed": seed, "stage": stage,
                               "n_target_fixed": int(h["n_target_fixed"]),
                               "hist_LT": float(h["lt_fixed"]), "union_LT": float(u["lt_fixed"]),
                               "delta_LT": float(u["lt_fixed"]) - float(h["lt_fixed"]),
                               "hist_Mdiag": h["mdiag"], "union_Mdiag": u["mdiag"],
                               "delta_Mdiag": (float(u["mdiag"]) - float(h["mdiag"]))
                               if h["mdiag"] else ""})
    write_csv(root / "paired_deltas.csv", deltas)

    by_pair = defaultdict(list)
    by_stage = defaultdict(list)
    for r in deltas:
        by_pair[r["pair"], r["stage"]].append(r)
        by_stage[r["stage"]].append(r)

    def aggregate(key, group):
        a = [r["delta_LT"] for r in group]
        b = [r["delta_Mdiag"] for r in group if r["delta_Mdiag"] != ""]
        return {"pair": key[0] if isinstance(key, tuple) else f"ALL_{len(pairs)}_PAIRS",
                "stage": key[1] if isinstance(key, tuple) else key,
                "n_pair_seed": len(a),
                "mean_delta_LT": float(np.mean(a)), "min_delta_LT": float(np.min(a)),
                "max_delta_LT": float(np.max(a)), "n_positive_LT": int(sum(x > 0 for x in a)),
                "mean_delta_Mdiag": float(np.mean(b)) if b else "",
                "min_delta_Mdiag": float(np.min(b)) if b else "",
                "max_delta_Mdiag": float(np.max(b)) if b else ""}

    write_csv(root / "pair_summary.csv", [aggregate(k, v) for k, v in sorted(by_pair.items())])
    write_csv(root / "overall_summary.csv", [aggregate(k, v) for k, v in sorted(by_stage.items())])
    print(f"Verified {len(pairs)*len(SEEDS)*2} model records, {len(records)} stage records and {len(deltas)} paired differences")
    for r in [aggregate(k, v) for k, v in sorted(by_stage.items())]:
        print(r["stage"], f"mean ΔLT={r['mean_delta_LT']:+.4f}",
              f"range=[{r['min_delta_LT']:+.4f},{r['max_delta_LT']:+.4f}]")


if __name__ == "__main__":
    main()
