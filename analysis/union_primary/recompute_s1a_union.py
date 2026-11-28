#!/usr/bin/env python3
"""Recompute conditional-ZCA threshold activation for the union-kNN D1 AB fit."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent/'union_primary_stage_d_out_20261128'
name='donor1_151507_to_151508_seed42.npz'
path=ROOT/'s1b_latent'/'latent'/name
manifest={p:d for d,p in (line.split('  ',1) for line in (ROOT/'SHA256SUMS.txt').read_text().splitlines())}
assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['./s1b_latent/latent/'+name]
with np.load(path,allow_pickle=True) as x: hs,ht=x['H_s'],x['H_t']
rng=np.random.RandomState(42000)
distances=[]
for i in range(10):
    q,_=np.linalg.qr(rng.randn(32,32))
    a,b=np.cov(hs@q,rowvar=False),np.cov(ht,rowvar=False)
    distances.append(float(np.linalg.norm(a-b)/max(np.linalg.norm(a),np.linalg.norm(b))))
record=next(r for r in json.loads((ROOT/'paired'/'donor1_unified.json').read_text()) if r['pair']=='151507->151508' and r['seed']==42)
out={'graph_rule':'symmetrized_union_knn','pair':record['pair'],'seed':42,'thresholds':[.01,.05,.1,.2,.5],
     'covariance_distances':distances,'n_rotations':10,
     'whitened_for_all_thresholds':all(x>.5 for x in distances),
     'baseline_unrotated_LT':record['lt_orig'],
     'post_alignment_LT_by_rotation':[r['lt_lga_oracle'] for r in record['rotations']],
     'mean_LT':record['lt_lga_oracle'],'sd_LT':record['lt_lga_oracle_std']}
assert out['whitened_for_all_thresholds']
Path(__file__).with_name('union_s1a_threshold.json').write_text(json.dumps(out,indent=2)+'\n')
print(out['mean_LT'],out['sd_LT'],min(distances),max(distances))
