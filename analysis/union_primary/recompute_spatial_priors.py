#!/usr/bin/env python3
"""Stage-D union graph: alignment-group and tissue-coverage sensitivity on saved latents."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).parent/'union_primary_stage_d_out_20261128'
LAYERS=tuple(f'Layer_{i}' for i in range(1,7))+('WM',)
CASES=(('D1','donor1','151507','151508'),('D2','donor2','151669','151670'))

def whiten(H):
    C=H-H.mean(axis=0,keepdims=True)
    u,s,_=np.linalg.svd(C.T@C/(len(H)-1),full_matrices=False)
    return C@u@np.diag(1/np.sqrt(s+1e-8))@u.T

def lt(S,T,ys,yt):
    Sn=S/(np.linalg.norm(S,axis=1,keepdims=True)+1e-12)
    Tn=T/(np.linalg.norm(T,axis=1,keepdims=True)+1e-12)
    pred=ys[np.argmax(Tn@Sn.T,axis=1)]
    common=np.intersect1d(np.unique(yt),np.unique(pred))
    mask=np.isin(yt,common)&np.isin(pred,common)
    return float(np.mean(pred[mask]==yt[mask])) if mask.any() else 0.0

def norm_depth(x):
    return (x-x.min())/(x.max()-x.min()+1e-8)

def group_depth(ds,dt,k,quantile=False,reverse=False):
    a,b=norm_depth(ds),norm_depth(dt)
    if reverse: b=1-b
    edges=np.quantile(np.r_[a,b],np.linspace(0,1,k+1))[1:-1] if quantile else np.linspace(0,1,k+1)[1:-1]
    return np.digitize(a,edges),np.digitize(b,edges)

def calc(Hs,Ht,ys,yt,gs,gt,seed):
    rng=np.random.RandomState(seed*1000)
    scores=[]
    for rotation in range(10):
        Q,_=np.linalg.qr(rng.randn(Hs.shape[1],Hs.shape[1]))
        Srot=Hs@Q
        baseline=lt(Srot,Ht,ys,yt)
        S,T=whiten(Srot),whiten(Ht)
        common=sorted(set(gs)&set(gt))
        Cs=np.array([S[gs==g].mean(axis=0) for g in common])
        Ct=np.array([T[gt==g].mean(axis=0) for g in common])
        U,_,Vt=np.linalg.svd(Cs.T@Ct)
        auto=lt(S@(U@Vt),T,ys,yt)
        scores.append({'rotation':rotation,'baseline':baseline,'auto':auto,'delta':auto-baseline,'n_target':len(yt)})
    return scores

def main():
    manifest={path:digest for digest,path in (line.split('  ',1) for line in (ROOT/'SHA256SUMS.txt').read_text().splitlines())}
    results=[]
    paired={k:json.loads((ROOT/'paired'/f'donor{i}_unified.json').read_text()) for i,k in enumerate(('D1','D2'),1)}
    for donor,prefix,sid,tid in CASES:
        name=f'{prefix}_{sid}_to_{tid}_seed42.npz'
        path=ROOT/'s1b_latent'/'latent'/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['./s1b_latent/latent/'+name]
        with np.load(path,allow_pickle=True) as f:
            Hs,Ht=f['H_s'],f['H_t']
            ys,yt=np.asarray(f['labels_s'],dtype=str),np.asarray(f['labels_t'],dtype=str)
            ds,dt=f['depth_s'],f['depth_t']
            original_gs,original_gt=f['auto_s'],f['auto_t']
        scenarios=[('equal_width_K7',original_gs,original_gt,np.ones(len(Ht),bool))]
        for k in (5,7,10):
            a,b=group_depth(ds,dt,k,quantile=True)
            scenarios.append((f'pooled_quantiles_K{k}',a,b,np.ones(len(Ht),bool)))
        a,b=group_depth(ds,dt,7,reverse=True)
        scenarios.append(('reverse_target_axis_K7',a,b,np.ones(len(Ht),bool)))
        # Bins are fitted to each complete section and then held fixed when
        # target spots are removed, isolating coverage after representation fit.
        scenarios.extend((('crop_lowest_20pct_K7',original_gs,original_gt,dt>=np.quantile(dt,.2)),
                          ('crop_highest_20pct_K7',original_gs,original_gt,dt<=np.quantile(dt,.8))))
        for name,gs,gt,mask in scenarios:
            rotations=calc(Hs,Ht[mask],ys,yt[mask],gs,gt[mask],42)
            report={'donor':donor,'pair':f'{sid}->{tid}','scenario':name,'seed':42,
                    'n_target':int(mask.sum()),'baseline':float(np.mean([r['baseline'] for r in rotations])),
                    'auto':float(np.mean([r['auto'] for r in rotations])),
                    'delta':float(np.mean([r['delta'] for r in rotations])),'rotations':rotations}
            if name=='equal_width_K7':
                archive=next(r for r in paired[donor] if r['pair']==report['pair'] and r['seed']==42)
                assert abs(report['auto']-archive['lt_lga_auto_gt'])<6e-5,(report,archive)
                assert abs(report['baseline']-archive['lt_rot'])<6e-5,(report,archive)
            results.append(report)
    output=Path(__file__).parent/'union_spatial_prior_sensitivity.json'
    output.write_text(json.dumps({'graph_rule':'symmetrized_union_knn',
              'protocol':'paired full ZCA, ten source rotations, dynamic common-class anatomical LT; tissue coverage changed after training, group bins fitted before cropping',
              'results':results},indent=2)+'\n')
    for x in results:print(x['donor'],x['scenario'],round(x['delta'],6),x['n_target'])

if __name__=='__main__': main()
