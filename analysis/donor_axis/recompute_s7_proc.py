"""Procrustes completion sensitivity on frozen union-kNN paired embeddings."""
import json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import normalize
here=Path(__file__).parent
root=here.parent/'dualarm_union_fixed_20261130/full'
canonical=json.loads((here/'results/donor_axis_matched_all_arms.json').read_text())['records']
source={(r['pair'],r['seed']):r for r in json.loads((root/'records.json').read_text())['records']}
selected=('151507->151508','151669->151670')

def completion(cs,ct,seed,ri):
    u,s,vt=np.linalg.svd(cs.T@ct,full_matrices=True)
    rank=int(np.sum(s>1e-6*s[0])) if s[0]>0 else 0
    u0,v0t=u[:,rank:],vt[rank:,:]
    base=u[:,:rank]@vt[:rank,:]
    a,_,bt=np.linalg.svd(v0t@u0,full_matrices=False)
    variants={'numerical_SVD':u@vt,'minimum_change':base+u0@(bt.T@a.T)@v0t}
    for ni in range(4):
        rng=np.random.default_rng(seed*100000+ri*10+ni)
        q,_=np.linalg.qr(rng.normal(size=(len(u0.T),len(u0.T))))
        variants[f'null_rotation_{ni+1}']=base+u0@q@v0t
    obj=np.linalg.norm(cs@variants['numerical_SVD']-ct,'fro')
    for v in variants.values():
        assert np.linalg.norm(v.T@v-np.eye(len(v)),'fro')<1e-9
        assert abs(np.linalg.norm(cs@v-ct,'fro')-obj)<1e-8
    return rank,variants

rows=[]
for r in canonical:
    if r['pair'] not in selected:continue
    old=source[(r['pair'],r['seed'])]
    with np.load(root/'latent'/old['latent_npz'],allow_pickle=True) as z:
        hs,ht=z['H_s'],z['H_t'];ys,yt=z['labels_s'],z['labels_t'];mask=z['mask_t']
        axis=np.array(r['axis']);intercept=r['intercept']
        def groups(c):
            d=c@axis+intercept;d=(d-d.min())/(d.max()-d.min()+1e-8)
            return np.digitize(d,np.linspace(0,1,8)[1:-1])
        gs,gt=groups(z['coords_s']),groups(z['coords_t'])
        present=sorted(set(gs)&set(gt))
        target=ht.astype(float)-ht.mean(axis=0,keepdims=True)
        ct=np.array([target[gt==g].mean(axis=0) for g in present]);tn=normalize(target)
        for ri,q in enumerate(z['rot_mats']):
            src=hs@q;src=src.astype(float)-src.mean(axis=0,keepdims=True)
            cs=np.array([src[gs==g].mean(axis=0) for g in present])
            rank, variants=completion(cs,ct,r['seed'],ri)
            for name,rot in variants.items():
                nn=(tn@normalize(src@rot).T).argmax(axis=1)
                value=float(np.mean(ys[nn[mask]]==yt[mask]))
                if name=='numerical_SVD':assert abs(value-r['rotations'][ri]['lt_proc_auto'])<1e-12
                rows.append({'pair':r['pair'],'seed':r['seed'],'rotation':ri,'rank':rank,'completion':name,'LT':value})
summary=[]
for pair in selected:
    zz=[x for x in rows if x['pair']==pair];means={name:float(np.mean([x['LT'] for x in zz if x['completion']==name])) for name in ('numerical_SVD','minimum_change','null_rotation_1','null_rotation_2','null_rotation_3','null_rotation_4')}
    summary.append({'pair':pair,'rank':sorted(set(x['rank'] for x in zz)),'means':means,'range':[min(means.values()),max(means.values())]})
out={'protocol':'frozen union-kNN centered Procrustes; donor-first axis; fixed common-class target','records':rows,'summary':summary}
(here/'results/s7_proc_completion.json').write_text(json.dumps(out,indent=2)+'\n')
print(summary)
