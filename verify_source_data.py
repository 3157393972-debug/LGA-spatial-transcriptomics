#!/usr/bin/env python3
"""Recompute published summaries from the supplied numerical records, not from model training."""
from pathlib import Path
import hashlib, json, subprocess, sys
import pandas as pd
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
D=ROOT/'source_data'
def read(f):return pd.read_csv(D/f)
def eq(a,b,tol=1e-8):
    assert np.allclose(a,b,rtol=0,atol=tol,equal_nan=False),(a,b)
def ci(x):
    x=np.asarray(x,dtype=float);m=x.mean();h=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return [m,m-h,m+h]
report={}
x=read('Three_group_source_data.csv'); assert len(x)==567 and not x.duplicated(['group','donor','pair','seed','arm']).any()
s=read('Table_S7_all_21_arms_summary.csv')
for r in s.itertuples(index=False):
    a=x[(x.group==r.group)&(x.arm==r.arm)][r.metric]; assert len(a)==27;eq([a.mean(),a.std(ddof=1)],[r.mean,r.sample_sd])
c=read('Table_S7_donor_contrasts.csv')
for r in c.itertuples(index=False):
    a,b=r.contrast.split('_minus_');z=x[x.group==r.group].pivot(index=['donor','pair','seed'],columns='arm',values=r.metric);d=(z[a]-z[b]).groupby(level='donor').mean();eq(d,[r.D1,r.D2,r.D3]);eq(ci(d),[r.mean,r.low,r.high])
report['construction_records']=len(x)
# Table S3A: matched group-count differences and population SD across pair-seed means.
kdata=read('primary/s1b_k_long.csv');kd2=read('primary/d2_k_long.csv')
keys=['donor','pair_seed_key','rotation_id','K']
assert len(kdata)==1350 and len(kd2)==450 and not kdata.duplicated(keys).any()
assert kdata[kdata.donor=='D2'].reset_index(drop=True).equals(kd2.reset_index(drop=True))
kw=kdata.pivot(index=['donor','pair_seed_key','rotation_id'],columns='K',values='LT')
assert list(kw.columns)==[3,5,7,10,15] and len(kw)==270 and not kw.isna().any().any()
assert set(kw.groupby(level=[0,1]).size())=={10}
km=kw.sub(kw[7],axis=0).groupby(level=[0,1]).mean()
assert list(km.groupby(level=0).size())==[9,9,9]
kmean=km.groupby(level=0).mean();ksd=km.groupby(level=0).std(ddof=0)
eq(kmean.T.round(4),[[-.1417,-.0087,-.0343],[-.0068,-.0007,.0018],[0,0,0],[.0051,.0005,.0030],[.0070,.0052,.0210]],tol=1e-10)
eq(ksd.T.round(4),[[.1502,.0164,.0278],[.0257,.0111,.0149],[0,0,0],[.0085,.0128,.0180],[.0103,.0185,.0204]],tol=1e-10)
eq(kmean.mean().round(4),[-.0616,-.0019,0,.0029,.0111],tol=1e-10)
eq(kw.groupby(level=0).mean().loc['D2',[5,7]].round(4),[.6633,.6640],tol=1e-10)
report['table_S3A']={'rotation_records':len(kdata),'donor_means':kmean.to_dict(),'donor_population_sd':ksd.to_dict(),'overall_mean':kmean.mean().to_dict()}
# Spatial axis/orientation/cropping (Table S3B)
ax=read('S3_axis_binning_rotation_level.csv');ori=read('S3_orientation_rotation_level.csv');cr=read('Table_S5C_source_data.csv'); assert (len(ax),len(ori),len(cr))==(1080,540,810)
rows=[]
for a,b in [('donor_first','equal_width'),('donor_first','pooled_quantile'),('section_pca','equal_width'),('section_pca','pooled_quantile')]: rows.append(ax[(ax.axis_method==a)&(ax.binning==b)].groupby('donor').LT.mean())
for a in ['pooled_quantile_K7_full','reverse_target_depth_K7']:rows.append(ori[ori.scenario==a].groupby('donor').LT.mean())
for a in ['full_tissue','crop_lowest20','crop_highest20']:rows.append(cr[cr.scenario==a].groupby('donor').LT_after.mean())
expected=read('Table_S3_exact_summary.csv');eq([list(r)+[r.mean()] for r in rows],expected[['D1','D2','D3','mean_LT']]);
for r in read('Table_S5C_overall.csv').itertuples(index=False):
    d=cr[cr.scenario==r.scenario].groupby('donor').delta_LT.mean();eq(ci(d),[r.delta_LT,r.ci95_low,r.ci95_high])
report['spatial_sensitivity_records']=len(ax)+len(ori)+len(cr)
# Completion
au=read('Table_S4A_Auto_source_data.csv');assert len(au)==1620 and not au.duplicated(['donor','pair_id','seed','rotation_id','completion']).any();assert (au.centroid_rank==6).all()
for r in read('Table_S4A_Auto_donor_summary.csv').itertuples(index=False,name=None):
    d=au[au.completion==r[0]].groupby('donor').LT.mean();eq(list(d)+[d.mean()],r[1:])
wide=au.pivot(index=['donor','pair_id','seed','rotation_id'],columns='completion',values='LT')
for r in read('Table_S4A_Auto_corrected_donor_contrasts.csv').itertuples(index=False):
    d=(wide[r.completion]-wide.numerical_svd).groupby(level='donor').mean();eq(ci(d),[r.mean_delta_LT,r.ci95_low,r.ci95_high])
oracle=read('primary/s6_completion_long.csv'); assert len(oracle)==3240
report['completion_records']=len(au)+len(oracle)
# Independent pair summaries
ind=read('Independent_default_pair_results.csv');assert len(ind)==18 and not ind.duplicated(['donor','pair_id','representation']).any();eq(ind.groupby('representation').LT_N.mean(),[.610453757395918,.5638396730254]);assert (ind.LT_N>ind.LT_B).all()
# Mask sensitivity
mask=read('Mask_sensitivity_full_source.csv');assert len(mask)==2727 and int(mask.LT_identical.sum())==2726
report['mask_records']=len(mask)
# Primary baseline and default alignment anchors, compare to six-completion default
p=read('primary/primary_v2_rotation_level.csv');r=p[(p.rotation_id>0)&(p.mask_rule=='frozen_common_class')];a=r[(r.arm=='P4')&(r.group=='auto')];assert len(a)==270
eq(a.LT.mean(),.535401680499842); b=r[(r.arm=='baseline')&(r.group=='none')];eq(b.LT.mean(),.2093871582)
q=a.merge(au[au.completion=='numerical_svd'],on=['donor','pair_id','seed','rotation_id'],suffixes=('_main','_completion'),validate='one_to_one');assert len(q)==270;eq(q.LT_main,q.LT_completion)
report['primary_records']=len(p)
# Recompute LT and BA from sufficient confusion counts, retaining actual archived evaluation keys.
for sub,stem in [('graphsage','spatial_prior'),('pca','pca_spatial')]:
    c=read(f'spatial_baselines/{sub}/confusion_counts.csv');m=read(f'spatial_baselines/{sub}/{stem}_level_metrics.csv')
    k=['table','group_id','donor','pair_id','seed','method']+(['rotation_id'] if 'rotation_id' in c else [])
    if 'rotation_id' in c:c.rotation_id=c.rotation_id.astype(str);m.rotation_id=m.rotation_id.astype(str)
    c['correct_count']=c['count']*(c.true_label==c.pred_label)
    overall=c.groupby(k,dropna=False)[['count','correct_count']].sum();overall['LT']=overall.correct_count/overall['count']
    classes=c.groupby(k+['true_label'],dropna=False)[['count','correct_count']].sum();classes['recall']=classes.correct_count/classes['count'];overall['BA']=classes.groupby(level=list(range(len(k)))).recall.mean()
    v=overall.reset_index().merge(m,on=k,validate='one_to_one',suffixes=('_recalc','_record'));assert len(v)==len(overall);eq(v.LT_recalc,v.LT_record);eq(v.BA_recalc,v.BA_record);eq(v['count'],v.n_evaluable)
    report[sub+'_spot_predictions']=int(c['count'].sum());report[sub+'_verified_groups']=len(v)
    # Mean donor-level paired differences and intervals, with technical repeats within donor.
    d=read(f'spatial_baselines/{sub}/{stem}_paired_deltas.csv');report[sub+'_paired_records']=len(d)
    for (table,method),z in d.groupby(['table','method']):
        for met in ['LT','BA']:
            vals=z.groupby('donor')['d'+met].mean();report[f'{table}/{method}/{met}']=ci(vals)
g34 = subprocess.run([sys.executable, str(ROOT/'scripts/verify_uncentered_g3_g4.py'), str(ROOT)], check=True, capture_output=True, text=True)
report['table1_factorial'] = json.loads(g34.stdout)
print(json.dumps(report,indent=2));print('PASS: archived numerical records, factorial Table 1 and confusion-count checks.')
