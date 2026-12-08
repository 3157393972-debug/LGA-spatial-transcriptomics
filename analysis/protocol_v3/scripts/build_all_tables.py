#!/usr/bin/env python3
"""Generate every affected formal table cell from raw records only.

Published manuscript values are audit anchors; they are never used as inputs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

T975_DF2 = 4.302652729911275
T2_CELLS = [(cond, code, metric)
            for cond in ("indep_hvg", "indep_enc")
            for code in ("G0", "G8", "G7")
            for metric in ("LT_frozen", "Mdiag")]
# build_table2 consumes the paired raw-record column name LT, so map explicitly.
T2_METRIC_TO_RAW = {"LT_frozen": "LT", "Mdiag": "Mdiag"}


def mean_sd(values):
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def ci95_from_donor_diffs(diffs):
    if len(diffs) < 2:
        return None, None
    m, s = mean_sd(diffs)
    return m - T975_DF2 * s / math.sqrt(len(diffs)), m + T975_DF2 * s / math.sqrt(len(diffs))


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def record_code(row: dict) -> str:
    """Formal paired records use 'arm'; legacy synthetic checks used 'code'."""
    return str(row.get("code") or row.get("arm") or "")


def build_table2(raw, out, mapping):
    rows = list(csv.DictReader(open(raw, encoding="utf-8-sig")))
    gen, s4 = [], []
    for cond, code, metric in T2_CELLS:
        raw_col = T2_METRIC_TO_RAW[metric]
        vals = [float(r[raw_col]) for r in rows if r.get("cond") == cond and record_code(r) == code]
        m, s = mean_sd(vals)
        gen.append({"table": "Table2", "cell": f"{cond}/{code}/{metric}", "n": len(vals),
                    "mean": f"{m:.6f}" if m is not None else "", "sample_sd": f"{s:.6f}" if s is not None else "",
                    "filter": f"cond={cond} AND code={code}",
                    "formula": "mean and ddof=1 SD over pair-seed records"})
        mapping.append({"table": "Table2", "cell": gen[-1]["cell"], "source_file": raw,
                        "filter": gen[-1]["filter"], "aggregation": gen[-1]["formula"],
                        "n": len(vals), "published_value": "audit_anchor_only"})

    def pair_key(r):
        return r.get("pair_id") or r.get("pair") or ""

    for cond in ("indep_hvg", "indep_enc"):
        for pair in sorted({pair_key(r) for r in rows}):
            sub = [r for r in rows if r.get("cond") == cond and pair_key(r) == pair]
            if not sub:
                continue
            rec = {"table": "TableS4", "condition": cond, "pair": pair, "n_seeds": 0}
            for code in ("G0", "G8", "G7"):
                arm_rows = [r for r in sub if record_code(r) == code]
                if not arm_rows:
                    continue
                rec["n_seeds"] = max(rec["n_seeds"], len(arm_rows))
                rec[f"LT_{code}"] = f"{statistics.mean(float(r['LT']) for r in arm_rows):.6f}"
                rec[f"Mdiag_{code}"] = f"{statistics.mean(float(r['Mdiag']) for r in arm_rows):.6f}"
            s4.append(rec)
            mapping.append({"table": "TableS4", "cell": f"{cond}/{pair}", "source_file": raw,
                            "filter": f"cond={cond} AND pair_id={pair}",
                            "aggregation": "3-seed mean", "n": len(sub),
                            "published_value": "audit_anchor_only"})
    write_csv(out / "table2_generated.csv", gen)
    write_csv(out / "table_s4_generated.csv", s4)


def build_table3(raw, out, mapping, mask_metrics):
    rows = list(csv.DictReader(open(raw, encoding="utf-8-sig")))
    if not rows:
        for name in ("table3_generated.csv", "table_s1_generated.csv", "table_s2_generated.csv"):
            (out / name).write_text("", encoding="utf-8-sig")
        return
    all_gen, all_donor, all_s2 = [], [], []
    for mask_metric in mask_metrics:
        ba_metric = ("legacy_all_annotated_BA" if mask_metric == "legacy_all_annotated_LT"
                     else "frozen_BA")
        base_col = mask_metric

        def arm_mean(rs, arm):
            v = [float(r[base_col]) for r in rs if r.get("arm") == arm]
            return statistics.mean(v) if v else None

        def arm_ba(rs, arm):
            v = [float(r[ba_metric]) for r in rs if r.get("arm") == arm and r.get(ba_metric)]
            return statistics.mean(v) if v else None

        donors = sorted({r.get("donor") for r in rows if r.get("donor")})
        d_records = []
        for d in donors:
            auto = [r for r in rows if r.get("donor") == d and r.get("group_rule") in ("auto", "none")]
            oracle = [r for r in rows if r.get("donor") == d and r.get("group_rule") == "oracle"]
            b, c = arm_mean(auto, "B"), arm_mean(auto, "C_v3")
            n, o = arm_mean(auto, "N"), arm_mean(oracle, "N")
            d_records.append({
                "mask_metric": mask_metric, "donor": d,
                "baseline": b, "auto_zca": c, "auto_no_zca": n, "oracle_no_zca": o,
                "baseline_BA": arm_ba(auto, "B"), "auto_zca_BA": arm_ba(auto, "C_v3"),
                "auto_no_zca_BA": arm_ba(auto, "N"), "oracle_no_zca_BA": arm_ba(oracle, "N"),
                "default_delta": None if (b is None or n is None) else n - b,
            })
            mapping.append({"table": "TableS1", "cell": f"{mask_metric}/{d}", "source_file": raw,
                            "filter": f"donor={d} AND mask_metric={mask_metric}",
                            "aggregation": "mean over 9 pair-seed observations per arm",
                            "n": len(auto) + len(oracle), "published_value": "audit_anchor_only"})

        def avg(key):
            v = [r[key] for r in d_records if r[key] is not None]
            return statistics.mean(v) if v else None

        diffs = [r["default_delta"] for r in d_records if r["default_delta"] is not None]
        lo, hi = ci95_from_donor_diffs(diffs)
        gen = {"table": "Table3", "representation": "GraphSAGE", "mask_metric": mask_metric,
               "baseline": f"{avg('baseline'):.6f}" if avg('baseline') is not None else "",
               "auto_zca": f"{avg('auto_zca'):.6f}" if avg('auto_zca') is not None else "",
               "auto_no_zca": f"{avg('auto_no_zca'):.6f}" if avg('auto_no_zca') is not None else "",
               "oracle_no_zca": f"{avg('oracle_no_zca'):.6f}" if avg('oracle_no_zca') is not None else "",
               "baseline_BA": f"{avg('baseline_BA'):.6f}" if avg('baseline_BA') is not None else "",
               "auto_zca_BA": f"{avg('auto_zca_BA'):.6f}" if avg('auto_zca_BA') is not None else "",
               "auto_no_zca_BA": f"{avg('auto_no_zca_BA'):.6f}" if avg('auto_no_zca_BA') is not None else "",
               "oracle_no_zca_BA": f"{avg('oracle_no_zca_BA'):.6f}" if avg('oracle_no_zca_BA') is not None else "",
               "default_delta": f"{statistics.mean(diffs):.6f}" if diffs else "",
               "ci95_low": f"{lo:.6f}" if lo is not None else "",
               "ci95_high": f"{hi:.6f}" if hi is not None else "",
               "n_donors": len(diffs)}
        all_gen.append(gen)
        mapping.append({"table": "Table3", "cell": f"GraphSAGE/4 columns + CI/{mask_metric}",
                        "source_file": raw,
                        "filter": f"group_rule=auto AND mask_metric={mask_metric}",
                        "aggregation": "unweighted mean of 3 donor means; donor paired t CI df=2",
                        "n": len(diffs), "published_value": "audit_anchor_only"})

        s2 = []
        for pair in sorted({r.get("pair_id") for r in rows if r.get("pair_id")}):
            b = [r for r in rows if r.get("pair_id") == pair and r.get("arm") == "B"
                 and r.get("group_rule") == "none"]
            c = [r for r in rows if r.get("pair_id") == pair and r.get("arm") == "C_v3"
                 and r.get("group_rule") == "auto"]
            if not b or not c:
                continue
            bm = statistics.mean(float(r[base_col]) for r in b)
            cm = statistics.mean(float(r[base_col]) for r in c)
            bba = statistics.mean(float(r[ba_metric]) for r in b) if all(r.get(ba_metric) for r in b) else None
            cba = statistics.mean(float(r[ba_metric]) for r in c) if all(r.get(ba_metric) for r in c) else None
            s2.append({"mask_metric": mask_metric, "table": "TableS2",
                       "representation": "GraphSAGE", "pair": pair,
                       "n_seeds": len(b), "baseline_LT": f"{bm:.6f}", "auto_zca_LT": f"{cm:.6f}",
                       "zca_delta_LT": f"{cm-bm:.6f}",
                       "baseline_BA": f"{bba:.6f}" if bba is not None else "NOT_IN_RAW",
                       "auto_zca_BA": f"{cba:.6f}" if cba is not None else "NOT_IN_RAW"})
            mapping.append({"table": "TableS2", "cell": f"{mask_metric}/{pair}", "source_file": raw,
                            "filter": f"pair_id={pair} AND group_rule=auto AND mask_metric={mask_metric}",
                            "aggregation": "3-seed mean", "n": len(b),
                            "published_value": "audit_anchor_only"})
        all_donor.extend(d_records)
        all_s2.extend(s2)
    write_csv(out / "table3_generated.csv", all_gen)
    write_csv(out / "table_s1_generated.csv", all_donor)
    write_csv(out / "table_s2_generated.csv", all_s2)


def completeness_report(out: Path) -> dict:
    """Report, never silently accept, incomplete generated tables."""
    def load(name):
        p = out / name
        if not p.exists():
            return []
        with p.open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    t2, s4 = load("table2_generated.csv"), load("table_s4_generated.csv")
    t3, s1, s2 = (load("table3_generated.csv"), load("table_s1_generated.csv"),
                  load("table_s2_generated.csv"))
    t2_ok = (len(t2) == 12 and all(int(r.get("n") or 0) > 0 and r.get("mean")
                                   and r.get("sample_sd") for r in t2))
    s4_ok = (len(s4) > 0 and all(int(r.get("n_seeds") or 0) > 0
                                 and all(r.get(f"LT_{c}") and r.get(f"Mdiag_{c}")
                                         for c in ("G0", "G8", "G7")) for r in s4))
    t3_ok = (len(t3) == 2 and all(
        r.get("baseline") and r.get("auto_zca") and r.get("auto_no_zca")
        and r.get("oracle_no_zca") and int(r.get("n_donors") or 0) >= 3
        and r.get("ci95_low") and r.get("ci95_high") for r in t3))
    s1_ok = len(s1) > 0 and all(r.get("default_delta") is not None for r in s1)
    s2_ok = len(s2) > 0 and all(r.get("baseline_LT") and r.get("auto_zca_LT") for r in s2)
    checks = [
        {"table": "Table2", "pass": t2_ok, "rows": len(t2)},
        {"table": "TableS4", "pass": s4_ok, "rows": len(s4)},
        {"table": "Table3", "pass": t3_ok, "rows": len(t3)},
        {"table": "TableS1", "pass": s1_ok, "rows": len(s1)},
        {"table": "TableS2", "pass": s2_ok, "rows": len(s2)},
    ]
    report = {"status": "COMPLETE" if all(c["pass"] for c in checks) else "INCOMPLETE",
              "checks": checks}
    (out / "completeness_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2-raw", default="")
    ap.add_argument("--t3-raw", default="")
    ap.add_argument("--t3-mask", default="both",
                    choices=["both", "legacy_all_annotated_LT", "LT"])
    ap.add_argument("--strict", action="store_true",
                    help="fail fast if any generated table is incomplete (formal batch use)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mapping = []
    if args.t2_raw:
        build_table2(args.t2_raw, out, mapping)
    if args.t3_raw:
        metrics = (["legacy_all_annotated_LT", "LT"] if args.t3_mask == "both"
                   else [args.t3_mask])
        build_table3(args.t3_raw, out, mapping, metrics)
    write_csv(out / "table_cell_mapping.csv", mapping)
    report = completeness_report(out)
    if args.strict and report["status"] != "COMPLETE":
        failed = [c["table"] for c in report["checks"] if not c["pass"]]
        raise SystemExit(f"FAIL_FAST incomplete generated tables: {failed}; "
                         f"see {out / 'completeness_report.json'}")
    print(f"generated mapping rows={len(mapping)} status={report['status']} out={out}")


if __name__ == "__main__":
    main()
