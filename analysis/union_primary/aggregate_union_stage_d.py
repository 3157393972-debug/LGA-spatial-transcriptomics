#!/usr/bin/env python3
"""Independently aggregate the verified Stage-D JSON/CSV records for revision."""
from __future__ import annotations

import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).parent / "union_primary_stage_d_out_20261128"
OUT = Path(__file__).parent / "union_revision_numeric_audit.json"


def mean(rows, key):
    return st.mean(float(r[key]) for r in rows)


def pop_sd(values):
    return st.pstdev(values)


def main():
    out = {"archive_sha256": "10edf48c16e3081aa33f59a85e9e2dfe2a8219e292b8d1ba1d8988e37a2870ba"}
    paired = {}
    keys = ("probe_orig", "probe_rot", "lt_orig", "lt_rot", "lt_zca_only", "lt_lga_oracle",
            "lt_lga_auto_gt", "lt_lga_auto", "lt_lga_source", "mdiag_orig", "mdiag_rot",
            "mdiag_lga_oracle", "mdiag_lga_auto")
    for d in (1, 2, 3):
        records = json.loads((ROOT / "paired" / f"donor{d}_unified.json").read_text())
        assert len(records) == 9 and len({(r["pair"], r["seed"]) for r in records}) == 9
        assert all(len(r["rotations"]) == 10 for r in records)
        donor = {k: {"mean": mean(records,k),"sd9":pop_sd([r[k] for r in records])} for k in keys}
        donor["recovery_auto"] = (donor["lt_lga_auto_gt"]["mean"] - donor["lt_rot"]["mean"]) / (donor["lt_lga_oracle"]["mean"] - donor["lt_rot"]["mean"])
        donor["gain_auto"] = donor["lt_lga_auto_gt"]["mean"] - donor["lt_rot"]["mean"]
        denom=donor["lt_lga_oracle"]["mean"]-donor["lt_rot"]["mean"]
        donor["fraction_zca"]=(donor["lt_zca_only"]["mean"]-donor["lt_rot"]["mean"])/denom
        donor["fraction_proc"]=(donor["lt_lga_oracle"]["mean"]-donor["lt_zca_only"]["mean"])/denom
        donor["pair_seed"]=[{k:r[k] for k in ("pair","seed",*keys)} for r in records]
        paired[f"D{d}"]=donor
    out["paired"] = paired
    out["table1"] = {}
    table = json.loads((ROOT / "table1_graphsage" / "table1_gs_summary.json").read_text())
    for d in (1,2,3):
        rows = [json.loads(p.read_text()) for p in (ROOT/"table1_graphsage").glob("*_seed*.json") if p.name.startswith({1:"15150",2:"151669",3:"151673"}[d])]
        assert len(rows) == (9 if d==1 else 3)
        first_pair = {1:"151507->151508",2:"151669->151670",3:"151673->151674"}[d]
        base = [q["baseline_LT"] for r in rows if r["pair"] == first_pair for q in r["rotations"]]
        harm = [q["harmony_LT"] for r in rows for q in r["rotations"]]
        assert len(base) == 9 and len(harm) == (27 if d==1 else 9)
        assert abs(st.mean(base)-table[f"D{d}"]["baseline_GS"])<1e-12
        assert abs(st.mean(harm)-table[f"D{d}"]["harmony_GS"])<1e-12
        out["table1"][f"D{d}"]={**table[f"D{d}"],"LGA_oracle":paired[f"D{d}"]["lt_lga_oracle"]["mean"],"LGA_auto":paired[f"D{d}"]["lt_lga_auto_gt"]["mean"]}
    canonical=list(csv.DictReader((ROOT/"independent_canonical"/"CANONICAL_ALL_54.csv").open()))
    assert len(canonical)==54
    out["independent"]={}
    for model in ("graphsage","pca"):
        subset=[r for r in canonical if r["model"]==model]
        out["independent"][model]={}
        for d in (1,2,3):
            rs=[r for r in subset if r["donor"]==str(d)]
            assert len(rs)==9
            out["independent"][model][f"D{d}"]={k:mean(rs,k) for k in ("baseline","Auto_conditional","Auto_procrustes_only","Oracle_conditional","Auto_conditional_old","Auto_procrustes_only_old")}
        out["independent"][model]["overall"]={k:mean(subset,k) for k in ("baseline","Auto_conditional","Auto_procrustes_only","Oracle_conditional","Auto_conditional_old","Auto_procrustes_only_old")}
        deltas=[float(r["Auto_conditional_change"]) for r in subset]
        out["independent"][model]["completion_change"]={"mean":st.mean(deltas),"range":[min(deltas),max(deltas)],"records":len(deltas)}
    gcn=json.loads((ROOT/"figure6"/"cross_method_gcn_results.json").read_text())
    out["figure6_gcn"]={"pair_results":gcn}
    for k in ("probe","lt_original","lt_post_rotation","lt_lga_oracle","lt_lga_auto"):
        vals=[v[k] for v in gcn.values()]
        out["figure6_gcn"][k]={"mean":st.mean(vals),"sd3":pop_sd(vals)}
    s1b=json.loads((ROOT/"s1b_group_count_relative.json").read_text())
    out["s1b"]={"input_count":s1b["input_count"],"summary":s1b["summary"]}
    mismatch=json.loads((ROOT/"diagnostics"/"natural_mismatch_lga_full.json").read_text())
    assert len(mismatch)==54
    out["natural_mismatch"]={}
    for condition in ("A_independent_HVG","B_independent_encoder"):
        rs=[r for r in mismatch if r["experiment"]==condition]
        assert len(rs)==27
        out["natural_mismatch"][condition]={stage+"_"+metric:st.mean(r[stage][metric] for r in rs) for stage in ("before","lga_oracle","lga_auto") for metric in ("LT","Mdiag")}
        out["natural_mismatch"][condition]["pairs"]={r["donor"]+"_"+r["pair"]:{stage:st.mean(x[stage]["LT"] for x in rs if x["donor"]==r["donor"] and x["pair"]==r["pair"]) for stage in ("before","lga_oracle","lga_auto")} for r in rs}
    out["mouse"] = json.loads((ROOT/"mouse"/"mouse_cortex_sagittal_full_target_checked.json").read_text())["aggregate"]
    out["s7"] = json.loads((ROOT/"s7_union_six_completions.json").read_text())["summary"]
    OUT.write_text(json.dumps(out,indent=2)+"\n")
    print(OUT)

if __name__=="__main__":
    main()
