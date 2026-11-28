#!/usr/bin/env python3
"""Regenerate graph-dependent panels from verified union-kNN Stage-D records."""
import json,statistics as st
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

HERE=Path(__file__).resolve().parents[2]
FIG=HERE/'figures_generated'/'union_primary'
RAW=HERE/'results'/'union_primary'
AUD=json.loads((RAW/'union_revision_numeric_audit.json').read_text())
PAIRED={d:json.loads((RAW/'paired'/f'donor{i}_unified.json').read_text()) for i,d in enumerate(('D1','D2','D3'),1)}
COLOR={'D1':'#2878B5','D2':'#EE8730','D3':'#24834D'}
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,
 'axes.spines.right':False,'savefig.bbox':'tight','axes.labelsize':10,'legend.fontsize':8})

def save(fig,folder,name):
    if folder in {'fig2','fig3','fig4'} and name[-1] in 'abcd':
        fig.text(.01,.99,f'({name[-1].upper()})',ha='left',va='top',
                 fontsize=10,fontweight='bold')
    out=FIG/folder/f'{name}.eps'
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,format='eps',bbox_inches='tight')
    plt.close(fig)
    pdf=out.with_name(name+'-eps-converted-to.pdf')
    if pdf.exists():pdf.unlink()

def pair_means():
    rows=[]
    for d,rr in PAIRED.items():
        for index,p in enumerate(sorted(set(r['pair'] for r in rr)),1):
            rs=[r for r in rr if r['pair']==p]
            x={'donor':d,'index':index,'pair':p}
            for k in ('lt_orig','lt_rot','lt_zca_only','lt_lga_oracle','lt_lga_auto_gt',
                      'mdiag_lga_oracle','mdiag_lga_auto','mdiag_rot'):
                x[k]=st.mean(r[k] for r in rs)
                x[k+'_sd']=st.pstdev(r[k] for r in rs)
            x['f_zca']=(x['lt_zca_only']-x['lt_rot'])/(x['lt_lga_oracle']-x['lt_rot'])
            rows.append(x)
    return rows
PM=pair_means()

def donor_plot(keys, labels, output, ylabel,ylim=None):
    fig,ax=plt.subplots(figsize=(5.2,3.25))
    for d in ('D1','D2','D3'):
        v=AUD['paired'][d]
        xx=np.arange(len(keys))
        ax.errorbar(xx,[v[k]['mean'] for k in keys],yerr=[v[k]['sd9'] for k in keys],
              marker='o',linewidth=2,capsize=3,color=COLOR[d],label=d.replace('D','Donor '))
    ax.set_xticks(range(len(keys)),labels); ax.set_ylabel(ylabel)
    if ylim:ax.set_ylim(*ylim)
    ax.legend(frameon=False,loc='best');fig.tight_layout();save(fig,*output)

# Fig. 2A: retain the submitted violin-plus-points design.
fig,ax=plt.subplots(figsize=(5,3.25))
for di,d in enumerate(('D1','D2','D3')):
    for xi,k in enumerate(('probe_orig','probe_rot')):
        vals=np.array([r[k] for r in PAIRED[d]])
        xpos=xi+(di-1)*.18
        violin=ax.violinplot([vals],positions=[xpos],widths=.16,showextrema=False)
        for body in violin['bodies']:
            base=np.array(to_rgb(COLOR[d]));body.set_facecolor(tuple(.22*base+.78))
            body.set_edgecolor('none')
        ax.scatter(np.full(9,xpos)+np.linspace(-.025,.025,9),vals,alpha=.55,s=15,color=COLOR[d])
        ax.errorbar(xpos,vals.mean(),yerr=vals.std(),marker='o',color=COLOR[d],capsize=2)
for d in ('D1','D2','D3'):ax.scatter([],[],color=COLOR[d],s=14,label=d)
ax.set_xticks([0,1],['Original','Rotated']);ax.set_ylabel('Probe accuracy');ax.set_ylim(.60,.85)
ax.legend(frameon=False,fontsize=7,loc='upper right')
fig.tight_layout();save(fig,'fig2','fig2_a')
donor_plot(('lt_orig','lt_rot'),('Original','Rotated'),('fig2','fig2_b'),'Label-transfer accuracy (LT)',(0,.78))

# Fig. 2C: retain the submitted donor-wise connected original/rotated layout.
fig,ax=plt.subplots(figsize=(5,3.25))
for di,d in enumerate(('D1','D2','D3')):
    v=AUD['paired'][d]; y=2-di
    lo=v['mdiag_rot']['mean'];hi=v['mdiag_orig']['mean']
    ax.plot([lo,hi],[y-.15,y+.15],color=COLOR[d],alpha=.7)
    ax.scatter(lo,y-.15,s=36,color=COLOR[d],zorder=4)
    ax.scatter(hi,y+.15,s=36,facecolor='white',edgecolor=COLOR[d],zorder=4)
    ax.text(lo,y-.32,f'{lo:.3f}',fontsize=7,color=COLOR[d],ha='center')
    ax.text(hi,y+.25,f'{hi:.3f}',fontsize=7,color=COLOR[d],ha='center')
ax.axvline(0,color='0.7',ls='--');ax.set_yticks([2,1,0],['D1','D2','D3']);ax.set_xlabel('Layer centroid similarity ($M_{diag}$)')
ax.text(.17,2.55,'Low correspondence',fontsize=7,color=COLOR['D1'],ha='center')
ax.text(.60,2.55,'High correspondence',fontsize=7,color=COLOR['D2'],ha='center')
ax.set_ylim(-.65,2.7)
fig.tight_layout();save(fig,'fig2','fig2_c')

fig,ax=plt.subplots(figsize=(5,3.25))
for j,p in enumerate(PM):
    y=8-j; c=COLOR[p['donor']]
    ax.plot([p['lt_rot'],p['lt_orig']],[y,y],color=c,alpha=.75)
    ax.scatter(p['lt_rot'],y,color=c,s=25);ax.scatter(p['lt_orig'],y,facecolor='white',edgecolor=c,s=28)
ax.scatter([],[],color='0.4',s=25,label='Rotated')
ax.scatter([],[],facecolor='white',edgecolor='0.4',s=28,label='Original')
ax.legend(frameon=False,fontsize=7,loc='upper right')
ax.set_yticks([7,4,1],['D1','D2','D3']);ax.set_xlabel('Label-transfer accuracy (LT)');ax.set_xlim(0,.8)
fig.tight_layout();save(fig,'fig2','fig2_d')

donor_plot(('lt_orig','lt_rot','lt_lga_auto_gt','lt_lga_oracle'),('Original','Rotated','LGA-Auto','LGA-Oracle'),('fig3','fig3_a'),'Label-transfer accuracy (LT)',(0,.82))
fig,ax=plt.subplots(figsize=(5,3.2));x=np.arange(3)
vals=[100*AUD['paired'][d]['recovery_auto'] for d in ('D1','D2','D3')]
ax.bar(x,vals,color=[COLOR[d] for d in ('D1','D2','D3')],width=.6,edgecolor='black',linewidth=.45,
       hatch=['////','////','////'])
for i,v in enumerate(vals):ax.text(i,v+1,f'{v:.1f}%',ha='center')
ax.set_xticks(x,['Donor 1','Donor 2','Donor 3']);ax.set_ylim(0,100);ax.set_ylabel('LGA-Auto recovery (%)')
fig.tight_layout();save(fig,'fig3','fig3_b')
fig,ax=plt.subplots(figsize=(5,3.25))
keys=['mdiag_rot','mdiag_lga_auto','mdiag_lga_oracle']
for di,d in enumerate(('D1','D2','D3')):
    for xi,k in enumerate(keys):
        vals=[r[k] for r in PAIRED[d]]
        ax.scatter(np.full(9,xi)+np.linspace(-.08,.08,9)+(di-1)*.13,vals,s=13,color=COLOR[d],alpha=.75)
        ax.plot([xi-.12,xi+.12],[st.mean(vals)]*2,color=COLOR[d],lw=2)
ax.axhline(0,color='0.7',ls='--');ax.set_xticks(range(3),['Rotated','LGA-Auto','LGA-Oracle'])
ax.set_ylabel('Centroid similarity ($M_{diag}$)')
for d in ('D1','D2','D3'):ax.scatter([],[],color=COLOR[d],s=14,label=d)
ax.legend(frameon=False,fontsize=7,loc='upper left');fig.tight_layout();save(fig,'fig3','fig3_c')

fig,ax=plt.subplots(figsize=(5,3.25))
for p in PM:
    ax.plot(range(3),[p[k] for k in ('lt_rot','lt_zca_only','lt_lga_oracle')],
      marker='o',ms=4,alpha=.55,color=COLOR[p['donor']])
ax.set_xticks(range(3),['Perturbed','+ ZCA','+ Procrustes']);ax.set_ylabel('Label-transfer accuracy (LT)')
for d in ('D1','D2','D3'):ax.plot([],[],color=COLOR[d],label=d)
ax.legend(frameon=False,fontsize=7,loc='upper left')
fig.tight_layout();save(fig,'fig4','fig4_a')
fig,ax=plt.subplots(figsize=(5,3.25))
for i,d in enumerate(('D1','D2','D3')):
    vals=[100*p['f_zca'] for p in PM if p['donor']==d]
    ax.scatter(np.full(3,i)-.12,100-np.array(vals),color=COLOR[d],alpha=.7,s=24,marker='s')
    ax.scatter(np.full(3,i)+.12,vals,color=COLOR[d],alpha=.7,s=24,marker='o')
    f=AUD['paired'][d]['fraction_zca']
    ax.scatter(i-.12,100*(1-f),color=COLOR[d],edgecolor='black',s=85,marker='s',zorder=5)
    ax.scatter(i+.12,100*f,color=COLOR[d],edgecolor='black',s=85,marker='o',zorder=5)
ax.axhline(0,color='0.6',lw=.8);ax.set_xticks(range(3),['Donor 1','Donor 2','Donor 3'])
ax.set_ylabel('Share of Oracle recovery (%)');ax.set_ylim(-25,125)
ax.scatter([],[],marker='s',color='.5',label='Procrustes');ax.scatter([],[],marker='o',color='.5',label='ZCA')
ax.legend(frameon=False,loc='lower center',ncol=2,fontsize=7)
fig.tight_layout();save(fig,'fig4','fig4_b')
fig,ax=plt.subplots(figsize=(5,3.25))
for j,p in enumerate(PM):
    ax.errorbar(j,p['mdiag_lga_oracle'],yerr=p['mdiag_lga_oracle_sd'],fmt='o',capsize=3,color=COLOR[p['donor']])
ax.set_xticks(range(9),[f"{p['donor']}-{p['index']}" for p in PM],rotation=35)
ax.set_ylabel('Anatomical centroid similarity ($M_{diag}$)');ax.set_ylim(.85,1.01)
for d in ('D1','D2','D3'):ax.scatter([],[],color=COLOR[d],s=14,label=d)
ax.legend(frameon=False,fontsize=7,loc='lower right')
fig.tight_layout();save(fig,'fig4','fig4_c')
fig,ax=plt.subplots(figsize=(5,3.25))
for j,p in enumerate(PM):
    val=100*p['f_zca']; ax.bar(j,val,color=COLOR[p['donor']],edgecolor='black',linewidth=.5)
    ax.text(j,val+(1.3 if val>=0 else -2.5),f'{val:.1f}',ha='center',va='bottom' if val>=0 else 'top',fontsize=7)
ax.axhline(0,color='black',lw=.8);ax.set_xticks(range(9),[f"{p['donor']}-{p['index']}" for p in PM],rotation=35)
ax.set_ylabel('ZCA share of Oracle recovery (%)')
for d in ('D1','D2','D3'):ax.bar([],[],color=COLOR[d],label=d)
ax.legend(frameon=False,fontsize=7,loc='upper left')
fig.tight_layout();save(fig,'fig4','fig4_d')

encoder=json.loads((RAW/'diagnostics'/'encoder_sharing.json').read_text())['results']
group=defaultdict(list)
for r in encoder:group[(r['donor'],r['pair'])].append(r)
fig,ax=plt.subplots(figsize=(5.4,3.8))
for j,(key,records) in enumerate(sorted(group.items())):
    vals=[st.mean(r[k]['CD'] for r in records) for k in ('shared','independent')]
    ax.plot(vals,[j,j],color='.5');ax.scatter(vals[0],j,s=25,color='gray',zorder=3)
    ax.scatter(vals[1],j,s=25,color='#2878B5',zorder=3)
ax.set_yticks(range(len(group)),[f"{k[0].replace('Donor','D')} {k[1]}" for k in sorted(group)]);ax.invert_yaxis()
ax.set_xlabel('Covariance Frobenius distance (a.u.)');fig.tight_layout();save(fig,'fig5','fig5_b')

old=json.loads((HERE/'results'/'figure6'/'cross_method_lga_results.json').read_text())
vae=json.loads((HERE/'results'/'figure6'/'vae_lga_results.json').read_text())
gcn=json.loads((RAW/'figure6'/'cross_method_gcn_results.json').read_text())
methods=[('PCA',[v for v in old.values() if v['method']=='PCA']),
         ('Random Projection',[v for v in old.values() if v['method'].lower().startswith('random')]),
         ('GCN-AE',list(gcn.values())),('VAE',list(vae.values()))]
assert all(len(v)==3 for _,v in methods),[(k,len(v)) for k,v in methods]
fig,ax=plt.subplots(figsize=(5.25,3.4));x=np.arange(4);w=.34
for j,(name,rs) in enumerate(methods):
    for index,k in enumerate(('lt_post_rotation','lt_lga_auto')):
        vals=[r[k] for r in rs]
        ax.bar(j+(index-.5)*w,st.mean(vals),width=w,yerr=st.stdev(vals),capsize=3,
            color=['#2878B5','#EE8730'][index],edgecolor='black',linewidth=.4,label=['Before LGA-Auto','After LGA-Auto'][index] if j==0 else None)
ax.set_xticks(x,[n.replace(' ','\n') for n,_ in methods]);ax.set_ylabel('Label-transfer accuracy (LT)')
ax.legend(frameon=False);fig.tight_layout();save(fig,'fig6','fig6')

s1a=json.loads((RAW/'union_s1a_threshold.json').read_text())
fig,ax=plt.subplots(figsize=(5.3,3.25));xx=s1a['thresholds'];yy=[s1a['mean_LT']]*len(xx)
ax.errorbar(xx,yy,yerr=[s1a['sd_LT']]*len(xx),fmt='o-',color=COLOR['D1'],capsize=3,label='LGA-Oracle LT')
ax.axhline(s1a['baseline_unrotated_LT'],ls='--',color='gray',label='Baseline LT')
ax2=ax.twinx();ax2.plot(xx,[100]*len(xx),'s:',color=COLOR['D2'],label='ZCA activation')
ax.set_xlabel('Conditional ZCA threshold $\\tau$');ax.set_ylabel('Label-transfer accuracy (LT)')
ax2.set_ylabel('ZCA activation rate (%)');ax2.set_ylim(0,115);ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2)
fig.tight_layout();save(fig,'supp','fig_s1_a')

s1b=json.loads((RAW/'s1b_group_count_relative.json').read_text())
fig,ax=plt.subplots(figsize=(5.3,3.25));kvals=[3,5,7,10,15]
for j,p in enumerate(sorted(set(r['pair'] for r in s1b['records']))):
    means=[st.mean(r['delta_LT_vs_K7'] for r in s1b['records'] if r['pair']==p and r['K']==k) for k in kvals]
    ax.plot(kvals,means,'o-',color=list(COLOR.values())[j],label=p)
means=[next(r['mean_delta_LT_vs_K7'] for r in s1b['summary'] if r['K']==k) for k in kvals]
sds=[next(r['sd_delta_LT_vs_K7'] for r in s1b['summary'] if r['K']==k) for k in kvals]
ax.errorbar(kvals,means,yerr=sds,fmt='o-',color='#222222',capsize=2,label='Overall mean')
ax.axhline(0,color='0.6',ls='--');ax.set_xticks(kvals);ax.set_xlabel('Number of spatial groups ($K$)')
ax.set_ylabel('$LT(K)-LT(7)$');ax.legend(frameon=False,fontsize=6)
fig.tight_layout();save(fig,'supp','fig_s1_b')

print('Regenerated 15 graph-dependent EPS panels')
