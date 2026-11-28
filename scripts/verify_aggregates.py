#!/usr/bin/env python3
"""Recalculate the released union-kNN summary values from per-record outputs."""
from __future__ import annotations
import csv,json,statistics as st
from pathlib import Path

root=Path(__file__).resolve().parents[1]
res=root/'results'/'union_primary'
records=list(csv.DictReader((res/'independent_canonical'/'CANONICAL_ALL_54.csv').open()))
assert len(records)==54
assert len({(r['source'],r['target'],r['seed'],r['model']) for r in records})==54
donors=list(csv.DictReader((res/'independent_canonical'/'CANONICAL_DONOR_MEANS.csv').open()))
assert len(donors)==6
for model in ('graphsage','pca'):
    allrows=[r for r in records if r['model']==model]
    for key in ('baseline','Auto_conditional','Auto_procrustes_only','Oracle_conditional'):
        for row in (r for r in donors if r['model']==model):
            vals=[float(r[key]) for r in allrows if r['donor']==row['donor']]
            assert len(vals)==9 and abs(st.mean(vals)-float(row[key]))<1e-12
    expected={'graphsage':(.24309527865775443,.4502535449606235,.5866732452889921),
              'pca':(.4325468419357522,.47328557971786633,.5449239287052215)}[model]
    got=[st.mean(float(r[key]) for r in allrows) for key in ('baseline','Auto_conditional','Auto_procrustes_only')]
    assert max(abs(a-b) for a,b in zip(got,expected))<1e-12
    print(model,'baseline/conditional/Procrustes-only',*(f'{v:.6f}' for v in got))

for d in (1,2,3):
    x=json.loads((res/'paired'/f'donor{d}_unified.json').read_text())
    assert len(x)==9 and len({(r['pair'],r['seed']) for r in x})==9
    assert all(len(r['rotations'])==10 for r in x)
    print('donor',d,'paired Auto/Oracle',f"{st.mean(r['lt_lga_auto_gt'] for r in x):.6f}",f"{st.mean(r['lt_lga_oracle'] for r in x):.6f}")

summ=json.loads((res/'table1_graphsage'/'table1_gs_summary.json').read_text())
for d in (1,2,3):
    rows=[json.loads(p.read_text()) for p in (res/'table1_graphsage').glob('*_seed*.json')]
    rows=[r for r in rows if r['donor']==f'D{d}']
    first={1:'151507->151508',2:'151669->151670',3:'151673->151674'}[d]
    baseline=[q['baseline_LT'] for r in rows if r['pair']==first for q in r['rotations']]
    harmony=[q['harmony_LT'] for r in rows for q in r['rotations']]
    assert len(baseline)==9 and len(harmony)==(27 if d==1 else 9)
    assert abs(st.mean(baseline)-summ[f'D{d}']['baseline_GS'])<1e-12
    assert abs(st.mean(harmony)-summ[f'D{d}']['harmony_GS'])<1e-12

s7=json.loads((res/'s7_union_six_completions.json').read_text())
assert s7['pair_seed_records']==6 and len(s7['records'])==360
assert len(json.loads((res/'union_spatial_prior_sensitivity.json').read_text())['results'])==14
assert json.loads((res/'union_s1a_threshold.json').read_text())['whitened_for_all_thresholds']
print('Union-kNN aggregates and record counts PASSED')
