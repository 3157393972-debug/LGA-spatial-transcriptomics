"""Matched donor-first alignment evaluation from the frozen union-kNN embeddings.

One fresh SVD evaluation process computes every method from the same saved H,
Q, labels and fixed target mask. It saves fitted rotations and predictions so
reported scores can be recovered without relying on a new SVD completion.
"""
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial import ConvexHull
import sklearn
from sklearn.preprocessing import normalize

HERE=Path(__file__).parent
ROOT=HERE.parent/'dualarm_union_fixed_20261130'/'full'
OUT=HERE/'results'
OUT.mkdir(parents=True,exist_ok=True)
records=json.loads((ROOT/'records.json').read_text())['records']
assert len(records)==27
LAYER_ORDER=[f'L{i}' for i in range(1,7)]+['WM']
LAYER_MAP={f'Layer_{i}':f'L{i}' for i in range(1,7)}
LAYER_MAP['WM']='WM'

def clean(labels):
    return np.asarray([LAYER_MAP.get(str(x),str(x)) for x in labels])

def axis_from(coords):
    hull=ConvexHull(coords)
    center=coords.mean(axis=0)
    vertices=coords[hull.vertices]
    axis=vertices[np.argmax(np.linalg.norm(vertices-center,axis=1))]-center
    axis=axis/(np.linalg.norm(axis)+1e-8)
    return axis,float(-center@axis)

def groups(coords,axis,intercept):
    d=coords@axis+intercept
    d=(d-d.min())/(d.max()-d.min()+1e-8)
    b=np.digitize(d,np.linspace(0,1,8)[1:-1])
    return np.asarray([f'Layer_{i+1}' if i<6 else 'WM' for i in b])

def process(h, whiten):
    c=h.astype(float)-h.mean(axis=0,keepdims=True)
    if not whiten:return c
    cov=c.T@c/(h.shape[0]-1)
    u,s,_=np.linalg.svd(cov,full_matrices=False)
    return c@u@np.diag(1/np.sqrt(s+1e-8))@u.T

def align(hs,ht,gs,gt,whiten):
    a,b=process(hs,whiten),process(ht,whiten)
    ls,lt=clean(gs),clean(gt)
    common=[label for label in LAYER_ORDER if label in set(ls)&set(lt)]
    cs=np.asarray([a[ls==x].mean(axis=0) for x in common])
    ct=np.asarray([b[lt==x].mean(axis=0) for x in common])
    u,_,vt=np.linalg.svd(cs.T@ct)
    R=u@vt
    return a@R,b,R

def score(hs,ht,ys,yt,mask):
    source=normalize(hs,norm='l2',axis=1)
    target=normalize(ht,norm='l2',axis=1)
    idx=(target@source.T).argmax(axis=1)
    assert len(mask)==len(yt) and mask.any()
    lt=float(np.mean(yt[mask]==ys[idx[mask]]))
    common=[x for x in LAYER_ORDER if x in set(ys)&set(yt)]
    m=[]
    for x in common:
        a=source[ys==x].mean(axis=0);b=target[yt==x].mean(axis=0)
        m.append(float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-8)))
    return lt,float(np.mean(m)),idx.astype(np.int32)

axes={}
for donor,sid in [('donor1','151507'),('donor2','151669'),('donor3','151673')]:
    rec=next(r for r in records if r['donor']==donor and r['pair'].startswith(sid+'->') and r['seed']==42)
    with np.load(ROOT/'latent'/rec['latent_npz'],allow_pickle=True) as z:
        first=z['coords_s']
    axes[donor]=axis_from(first)

outputs=[]
for i,rec in enumerate(records,1):
    path=ROOT/'latent'/rec['latent_npz']
    with np.load(path,allow_pickle=True) as z:
        hs,ht=z['H_s'],z['H_t']
        ys,yt=clean(z['labels_s']),clean(z['labels_t'])
        qs=z['rot_mats'];mask=z['mask_t']
        axis,intercept=axes[rec['donor']]
        gs,gt=groups(z['coords_s'],axis,intercept),groups(z['coords_t'],axis,intercept)
        assert np.array_equal(mask,np.asarray(rec['eval_population']['mask_t'],bool))
        assert int(mask.sum())==rec['eval_population']['n_common_target']
        lt_orig,mdiag_orig,_=score(hs,ht,ys,yt,mask)
        assert abs(lt_orig-rec['lt_orig'])<6e-7
        out={'donor':rec['donor'],'pair':rec['pair'],'seed':rec['seed'],
             'lt_orig':lt_orig,'mdiag_orig':mdiag_orig,'probe_orig':rec['probe_orig'],
             'n_target':len(mask),'n_scored':int(mask.sum()),
             'axis':axis.tolist(),'intercept':intercept,
             'source_npz_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
             'rotations':[]}
        detail={'Q':qs,'mask_t':mask}
        for ri,q in enumerate(qs):
            assert np.max(np.abs(q.T@q-np.eye(q.shape[0])))<1e-9
            rot=hs@q
            base,base_m,base_idx=score(rot,ht,ys,yt,mask)
            assert abs(base-rec['rotations'][ri]['lt_baseline'])<6e-7
            row={'rot_idx':ri,'lt_baseline':base,'mdiag_baseline':base_m}
            detail[f'baseline_nn_{ri}']=base_idx
            only_s,only_t=process(rot,True),process(ht,True)
            zo,_,zo_idx=score(only_s,only_t,ys,yt,mask)
            row['lt_zca_only']=zo;detail[f'zca_only_nn_{ri}']=zo_idx
            for method,whiten,g1,g2 in [('proc_oracle',False,ys,yt),
                                         ('proc_auto',False,gs,gt),
                                         ('zca_oracle',True,ys,yt),
                                         ('zca_auto',True,gs,gt)]:
                a,b,R=align(rot,ht,g1,g2,whiten)
                lt,md,idx=score(a,b,ys,yt,mask)
                row[f'lt_{method}']=lt;row[f'mdiag_{method}']=md
                detail[f'R_{method}_{ri}']=R
                detail[f'nn_{method}_{ri}']=idx
            out['rotations'].append(row)
        for field in out['rotations'][0]:
            if field!='rot_idx':
                values=np.asarray([r[field] for r in out['rotations']])
                out[field+'_mean']=float(values.mean())
                out[field+'_sd_rot']=float(values.std(ddof=0))
        np.savez_compressed(OUT/f"{path.stem}_fitted_and_predictions.npz",**detail)
        out['fitted_archive']=f"{path.stem}_fitted_and_predictions.npz"
        outputs.append(out)
    if i%3==0:print('Completed',i,'/27',flush=True)

report={'protocol':'symmetrized_union_knn_fixed_target_donor_first_axis',
        'source_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_run_sha256':json.loads((ROOT/'records.json').read_text())['meta']['source_sha256'],
        'versions':{'python':platform.python_version(),'numpy':np.__version__,
                    'scipy':scipy.__version__,'sklearn':sklearn.__version__},
        'n_records':len(outputs),'n_rotations':sum(len(x['rotations']) for x in outputs),
        'records':outputs}
(OUT/'donor_axis_matched_all_arms.json').write_text(json.dumps(report,indent=2)+'\n')
print('Saved matched donor-axis results',flush=True)
