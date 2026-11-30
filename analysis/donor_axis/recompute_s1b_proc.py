"""Donor 1 K sensitivity on frozen union-kNN embeddings, centered Procrustes."""
import json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import normalize

here=Path(__file__).parent
source=here.parent/'dualarm_union_fixed_20261130/full'
main=json.loads((here/'results/donor_axis_matched_all_arms.json').read_text())
records=[r for r in main['records'] if r['donor']=='donor1']
original={(r['pair'],r['seed']):r for r in json.loads((source/'records.json').read_text())['records']}
axis=np.array(records[0]['axis']);intercept=records[0]['intercept']
K=(3,5,7,10,15)

def bin_labels(coords,k):
    depth=coords@axis+intercept
    depth=(depth-depth.min())/(depth.max()-depth.min()+1e-8)
    return np.digitize(depth,np.linspace(0,1,k+1)[1:-1])

rows=[]
for r in records:
    with np.load(source/'latent'/original[(r['pair'],r['seed'])]['latent_npz'],allow_pickle=True) as z:
        hs,ht=z['H_s'],z['H_t'];qs=z['rot_mats'];mask=z['mask_t'];ys=z['labels_s'];yt=z['labels_t']
        groups={k:(bin_labels(z['coords_s'],k),bin_labels(z['coords_t'],k)) for k in K}
        target=ht.astype(float)-ht.mean(axis=0,keepdims=True)
        tn=normalize(target)
        record={'pair':r['pair'],'seed':r['seed'],'lt_by_K':{}}
        for k in K:
            gs,gt=groups[k];present=sorted(set(gs)&set(gt)); scores=[]
            ct=np.array([target[gt==g].mean(axis=0) for g in present])
            for q in qs:
                src=hs@q;src=src.astype(float)-src.mean(axis=0,keepdims=True)
                cs=np.array([src[gs==g].mean(axis=0) for g in present])
                u,_,vt=np.linalg.svd(cs.T@ct)
                idx=(tn@normalize(src@(u@vt)).T).argmax(axis=1)
                scores.append(float(np.mean(ys[idx[mask]]==yt[mask])))
            record['lt_by_K'][str(k)]=scores
        record['delta_vs_7']={str(k):float(np.mean(record['lt_by_K'][str(k)])-np.mean(record['lt_by_K']['7'])) for k in K}
        rows.append(record)
        print(r['pair'],r['seed'],flush=True)
summary=[{'K':k,'mean_LT':float(np.mean([np.mean(r['lt_by_K'][str(k)]) for r in rows])),
          'mean_delta_vs_7':float(np.mean([r['delta_vs_7'][str(k)] for r in rows])),
          'sd_delta_vs_7':float(np.std([r['delta_vs_7'][str(k)] for r in rows],ddof=1))} for k in K]
out={'protocol':'frozen union-kNN; centered Procrustes; donor-first axis; fixed common-class target',
     'n_pair_seed':len(rows),'rotations_per_record':10,'records':rows,'summary':summary}
(here/'results/s1b_proc_only.json').write_text(json.dumps(out,indent=2)+'\n')
print(summary)
