#!/usr/bin/env python3
"""Build a table-cell -> raw-record mapping from explicit filters.

No value is hand-filled into the mapping: every recomputed mean/SD comes from
the raw CSV selected by the recorded filter. Published values are carried only
as audit anchors, never as computation inputs.
"""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

# Published Table 2 anchors extracted from the manuscript audit (2026-12-06).
PUBLISHED_T2 = [
    ("Table 2", "indep_hvg", "G0", "LT", 0.468, 0.141),
    ("Table 2", "indep_hvg", "G8", "LT", 0.563, 0.065),
    ("Table 2", "indep_hvg", "G7", "LT", 0.462, 0.064),
    ("Table 2", "indep_hvg", "G0", "Mdiag", 0.546, 0.330),
    ("Table 2", "indep_hvg", "G8", "Mdiag", 0.953, 0.027),
    ("Table 2", "indep_hvg", "G7", "Mdiag", 0.596, 0.104),
    ("Table 2", "indep_enc", "G0", "LT", 0.387, 0.150),
    ("Table 2", "indep_enc", "G8", "LT", 0.557, 0.069),
    ("Table 2", "indep_enc", "G7", "LT", 0.436, 0.072),
    ("Table 2", "indep_enc", "G0", "Mdiag", 0.361, 0.401),
    ("Table 2", "indep_enc", "G8", "Mdiag", 0.959, 0.029),
    ("Table 2", "indep_enc", "G7", "Mdiag", 0.553, 0.146),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="condition-level CSV with cond/code/LT_frozen/Mdiag")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.raw, encoding="utf-8-sig")))
    out_rows = []
    for table, cond, code, metric, pub_m, pub_s in PUBLISHED_T2:
        col = "LT_frozen" if metric == "LT" else metric
        vals = [float(r[col]) for r in rows if r["cond"] == cond and r["code"] == code]
        if not vals:
            out_rows.append({"table": table, "condition": cond, "arm": code, "metric": metric,
                             "published_mean": pub_m, "published_sd": pub_s,
                             "filter": f"cond={cond} AND code={code}",
                             "n": 0, "recomputed_mean": "", "recomputed_sample_sd": "",
                             "mean_match_3dp": "False", "sd_match_3dp": "False",
                             "note": "no raw records for this cell"})
            continue
        m = statistics.mean(vals)
        s = statistics.stdev(vals) if len(vals) > 1 else 0.0
        out_rows.append({
            "table": table, "condition": cond, "arm": code, "metric": metric,
            "published_mean": pub_m, "published_sd": pub_s,
            "filter": f"cond={cond} AND code={code}",
            "n": len(vals), "recomputed_mean": f"{m:.10f}",
            "recomputed_sample_sd": f"{s:.10f}",
            "mean_match_3dp": round(m, 3) == pub_m,
            "sd_match_3dp": round(s, 3) == pub_s,
            "note": "recomputed from raw records; published values are audit anchors only",
        })
    fields = list(out_rows[0].keys())
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    n_both = sum(r["mean_match_3dp"] == "True" and r["sd_match_3dp"] == "True" for r in out_rows)
    print(f"mapping rows={len(out_rows)} exact_mean_sd_3dp={n_both} out={args.out}")


if __name__ == "__main__":
    main()
