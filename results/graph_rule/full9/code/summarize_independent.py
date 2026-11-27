#!/usr/bin/env python3
"""Audit and summarize matched independent GraphSAGE hist/union result records."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

STAGES = ('baseline', 'Auto_conditional', 'Auto_procrustes_only',
          'Auto_always_ZCA', 'Oracle_conditional')


def lt(record, stage):
    item = record['scores'][stage]
    return float(item['LT'] if stage == 'baseline' else item['metrics']['LT'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('result_dir', type=Path)
    ap.add_argument('--expected-pairs', type=int, choices=(3,9), required=True)
    a = ap.parse_args()
    root = a.result_dir
    records = {}
    for path in root.glob('pair_*_seed*_*json'):
        d = json.loads(path.read_text())
        key = (d['pair'], int(d['seed']), d['rule'])
        if key in records:
            raise ValueError(f'duplicate {key}')
        records[key] = d
    pairs = sorted({k[0] for k in records})
    seeds = (42,123,456)
    expected = {(p,s,r) for p in pairs for s in seeds for r in ('hist','union')}
    assert len(pairs) == a.expected_pairs and set(records) == expected, 'Incomplete pair/seed/rule matrix'
    csv_path = root / 'pair_lt.csv'
    if csv_path.is_file():
        rows = list(csv.DictReader(csv_path.open()))
        by_key = {(r['pair'],int(r['seed']),r['rule'],r['stage']):float(r['LT']) for r in rows}
        assert len(rows) == len(expected) * len(STAGES)
        for (p,s,r),record in records.items():
            for stage in STAGES:
                assert abs(by_key[p,s,r,stage] - lt(record,stage)) < 1e-12
    output=[]
    for stage in STAGES:
        deltas=[]
        for p in pairs:
            for s in seeds:
                h=lt(records[p,s,'hist'],stage);u=lt(records[p,s,'union'],stage)
                n_h=records[p,s,'hist']['scores'][stage]
                n_u=records[p,s,'union']['scores'][stage]
                n_h=n_h['n_evaluable'] if stage=='baseline' else n_h['metrics']['n_evaluable']
                n_u=n_u['n_evaluable'] if stage=='baseline' else n_u['metrics']['n_evaluable']
                assert n_h==n_u,(p,s,stage)
                deltas.append((p,s,h,u,u-h))
        output.append({'stage':stage,'n_pair_seed':len(deltas),'hist_mean':mean(x[2] for x in deltas),
                       'union_mean':mean(x[3] for x in deltas),'delta_mean':mean(x[4] for x in deltas),
                       'delta_min':min(x[4] for x in deltas),'delta_max':max(x[4] for x in deltas)})
    by_rule={}
    for rule in ('hist','union'):
        diffs=[lt(records[p,s,rule],'Auto_procrustes_only')-lt(records[p,s,rule],'Auto_conditional') for p in pairs for s in seeds]
        by_rule[rule]={'procrustes_minus_conditional_mean':mean(diffs),'wins':sum(x>0 for x in diffs),'n':len(diffs)}
    report={'pairs':pairs,'seeds':list(seeds),'summary':output,'whitening_contrast':by_rule,
            'completion':sorted({d.get('completion','svd_default') for d in records.values()})}
    (root/'recomputed_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    for row in output: print(row['stage'],f"delta_mean={row['delta_mean']:+.4f}",f"range=[{row['delta_min']:+.4f},{row['delta_max']:+.4f}]")
    print('Verified',len(records),'training records', 'and',len(pairs),'pairs')


if __name__=='__main__':main()
