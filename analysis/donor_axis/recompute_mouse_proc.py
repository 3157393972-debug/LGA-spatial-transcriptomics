"""Re-evaluate saved union-kNN mouse embeddings with centered Procrustes."""
import json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import normalize

HERE=Path(__file__).parent
IN=HERE.parent/'stage_d_verified_20261128'/'union_primary_stage_d_out_20261128'/'mouse'
OUT=HERE/'results';OUT.mkdir(exist_ok=True)

def proc(a,b,ys,yt):
    a=a.astype(float)-a.mean(axis=0,keepdims=True)
    b=b.astype(float)-b.mean(axis=0,keepdims=True)
    common=sorted(set(ys.tolist())&set(yt.tolist()))
    cs=np.array([a[ys==x].mean(axis=0) for x in common])
    ct=np.array([b[yt==x].mean(axis=0) for x in common])
    u,_,vt=np.linalg.svd(cs.T@ct);R=u@vt
    return a@R,b,R

def score(a,b,ys,yt):
    idx=(normalize(b)@normalize(a).T).argmax(axis=1)
    correct=(ys[idx]==yt)
    common=np.intersect1d(np.unique(ys),np.unique(yt))
    mask=np.isin(yt,common)
    return {'lt_masked':float(correct[mask].mean()),
            'lt_full_target':float(correct.mean()),
            'balacc_full_target':float(np.mean([correct[yt==x].mean() for x in np.unique(yt)])),
            'n_target':len(yt),'n_masked':int(mask.sum())},idx.astype(np.int32)

rows=[]
for seed in (42,123,456):
    with np.load(IN/f'mouse_control_seed{seed}_spot_evidence.npz',allow_pickle=True) as z:
        hs,ht=z['H_s'],z['H_t']
        ys,yt=z['source_surrogate_labels'],z['target_surrogate_labels']
    base,base_idx=score(hs,ht,ys,yt)
    a,b,R=proc(hs,ht,ys,yt);unrot,unrot_idx=score(a,b,ys,yt)
    rng=np.random.RandomState(seed*1000)
    per=[];transforms={'R_unrot':R,'nn_unrot':unrot_idx,'nn_orig':base_idx}
    for ri in range(10):
        q,_=np.linalg.qr(rng.randn(hs.shape[1],hs.shape[1]))
        hsr=hs@q
        rotated,idx0=score(hsr,ht,ys,yt)
        a,b,R=proc(hsr,ht,ys,yt);aligned,idx1=score(a,b,ys,yt)
        transforms[f'Q_{ri}']=q;transforms[f'R_{ri}']=R
        transforms[f'nn_rot_{ri}']=idx0;transforms[f'nn_proc_{ri}']=idx1
        per.append({'rot_idx':ri,'rotated':rotated,'proc':aligned})
    np.savez_compressed(OUT/f'mouse_proc_seed{seed}_fitted.npz',**transforms)
    rows.append({'seed':seed,'baseline':base,'proc_unrot':unrot,'rotations':per})
result={'protocol':'mouse_frozen_union_knn_centered_proc_only',
        'n_seeds':3,'n_rotations_per_seed':10,'records':rows}
(OUT/'mouse_proc_only_from_frozen.json').write_text(json.dumps(result,indent=2)+'\n')
for field,which in [('orig','baseline'),('proc','proc_unrot')]:
    print(field,{k:np.mean([r[which][k] for r in rows]) for k in ('lt_masked','lt_full_target','balacc_full_target')})
for which in ('rotated','proc'):
    print(which,{k:np.mean([np.mean([p[which][k] for p in r['rotations']]) for r in rows]) for k in ('lt_masked','lt_full_target','balacc_full_target')})
