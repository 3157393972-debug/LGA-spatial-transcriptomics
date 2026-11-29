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
COLOR={'D1':'#1f77b4','D2':'#c44e52','D3':'#2c8c55'}
ORANGE='#ff7f0e'
MARKER={'D1':'o','D2':'s','D3':'^'}
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,
 'axes.spines.right':False,'axes.linewidth':.8,'xtick.major.width':.8,
 'ytick.major.width':.8,'savefig.bbox':'tight','axes.labelsize':9,'legend.fontsize':7,
 'lines.linewidth':1.0,'lines.markersize':4,'hatch.color':'#909090','hatch.linewidth':.25})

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
    fig,ax=plt.subplots(figsize=(5.2,3.35))
    for d in ('D1','D2','D3'):
        v=AUD['paired'][d]
        xx=np.arange(len(keys))
        ax.errorbar(xx,[v[k]['mean'] for k in keys],yerr=[v[k]['sd9'] for k in keys],
              marker='o',markerfacecolor='white' if output[1]=='fig2_b' else COLOR[d],
              linewidth=1,capsize=2,color=COLOR[d],label=d.replace('D','Donor '))
    ax.set_xticks(range(len(keys)),labels); ax.set_ylabel(ylabel)
    if ylim:ax.set_ylim(*ylim)
    ax.legend(frameon=False,loc='upper right');fig.tight_layout();save(fig,*output)

# Fig. 2A: retain the submitted violin-plus-points design.
fig,ax=plt.subplots(figsize=(5,4.1))
for di,d in enumerate(('D1','D2','D3')):
    for xi,k in enumerate(('probe_orig','probe_rot')):
        vals=np.array([r[k] for r in PAIRED[d]])
        xpos=xi+(di-1)*.19
        violin=ax.violinplot([vals],positions=[xpos],widths=.18,showextrema=False)
        for body in violin['bodies']:
            base=np.array(to_rgb([COLOR['D1'],ORANGE,COLOR['D3']][di]));body.set_facecolor(tuple(.27*base+.73))
            body.set_edgecolor('none')
        c=[COLOR['D1'],ORANGE,COLOR['D3']][di]
        ax.scatter(np.full(len(vals),xpos)+np.linspace(-.027,.027,len(vals)),vals,alpha=.52,s=8,color=c)
        ax.errorbar(xpos,vals.mean(),yerr=vals.std(),marker='o',ms=3,color=c,elinewidth=.9,capsize=2)
for di,d in enumerate(('D1','D2','D3')):ax.scatter([],[],color=[COLOR['D1'],ORANGE,COLOR['D3']][di],s=11,label=d)
ax.set_xticks([0,1],['Original','Rotated']);ax.set_ylabel('Probe accuracy');ax.set_ylim(.58,.86)
ax.legend(frameon=False,fontsize=7,loc='upper right')
fig.tight_layout();save(fig,'fig2','fig2_a')
fig,ax=plt.subplots(figsize=(5,4.1))
for d in ('D1','D2','D3'):
    v=AUD['paired'][d]
    y=[v[k]['mean'] for k in ('lt_orig','lt_rot')]
    err=[v[k]['sd9'] for k in ('lt_orig','lt_rot')]
    c=ORANGE if d=='D2' else COLOR[d]
    ax.errorbar([0,1],y,yerr=err,fmt='o-',markerfacecolor='white',color=c,
                capsize=3,elinewidth=.9,lw=.9,ms=4,label=d)
    ax.text(1.04,y[-1],d,fontsize=7,color=c,va='center')
ax.set_xticks([0,1],['Original','Rotated']);ax.set_ylabel('Label-transfer accuracy (LT)')
ax.set_ylim(0,.75);ax.set_xlim(-.25,1.35);ax.legend(frameon=False,loc='upper right')
fig.tight_layout();save(fig,'fig2','fig2_b')

# Fig. 2C: retain the submitted donor-wise connected original/rotated layout.
fig,ax=plt.subplots(figsize=(5,4.1))
for di,d in enumerate(('D1','D2','D3')):
    v=AUD['paired'][d]; y=2-di; c=ORANGE if d=='D2' else COLOR[d]
    lo=v['mdiag_rot']['mean'];hi=v['mdiag_orig']['mean']
    ax.plot([-.20,hi],[y+.13,y+.13],color=c,lw=.85)
    ax.plot([lo,0],[y-.13,y-.13],color=c,lw=.85)
    ax.scatter(lo,y-.13,s=17,color=c,zorder=4)
    ax.scatter(hi,y+.13,s=20,facecolor='white',edgecolor=c,linewidth=.85,zorder=4)
    ax.plot([-.43,-.43],[y-.22,y+.22],color=c,lw=.85)
    ax.plot([-.43,-.42],[y-.22,y-.22],color=c,lw=.85)
    ax.plot([-.43,-.42],[y+.22,y+.22],color=c,lw=.85)
    ax.text(-.50,y,d,color=c,ha='center',va='center',fontweight='bold',fontsize=8)
    ax.text(-.40,y+.13,'Original',fontsize=6,va='center',ha='left')
    ax.text(-.40,y-.13,'Rotated',fontsize=6,va='center',ha='left')
    ax.text(lo-.02,y-.28,f'{lo:.3f}',fontsize=6,color=c,ha='center')
    ax.text(hi,y-.02,f'{hi:.3f}',fontsize=6,color=c,ha='center')
ax.axvline(0,color='0.35',ls=':',lw=.85);ax.set_yticks([]);ax.set_xlabel('Layer centroid similarity (Mdiag)')
ax.annotate('Low correspondence',xy=(-.43,2.48),xytext=(-.19,2.48),
            arrowprops={'arrowstyle':'-|>','lw':.7,'color':'#233c8b'},
            color='#233c8b',fontsize=6,ha='center',va='bottom')
ax.annotate('High correspondence',xy=(.64,2.48),xytext=(.38,2.48),
            arrowprops={'arrowstyle':'-|>','lw':.7,'color':'firebrick'},
            color='firebrick',fontsize=6,ha='center',va='bottom')
ax.set_xlim(-.54,1);ax.set_ylim(-.45,2.65)
ax.spines['left'].set_visible(False);ax.tick_params(axis='y',left=False)
fig.subplots_adjust(left=.12,right=.95,bottom=.20,top=.90);save(fig,'fig2','fig2_c')

fig,ax=plt.subplots(figsize=(5,4.1))
for j,p in enumerate(PM):
    y=8-j; c=ORANGE if p['donor']=='D2' else COLOR[p['donor']]
    ax.plot([p['lt_rot'],p['lt_orig']],[y,y],color=c,alpha=.7,lw=.8)
    ax.scatter(p['lt_rot'],y,color=c,s=13);ax.scatter(p['lt_orig'],y,facecolor='white',edgecolor=c,s=13,linewidth=.8)
for y in [5.5,2.5]:ax.axhline(y,color='0.89',lw=.6)
ax.scatter([],[],facecolor='white',edgecolor='0.3',s=14,label='Original')
ax.scatter([],[],color='0.3',s=14,label='Rotated')
ax.legend(frameon=False,fontsize=7,loc='upper right')
ax.set_yticks([]);ax.set_xlabel('Label-transfer accuracy (LT)');ax.set_xlim(0,.78)
ax.spines['left'].set_visible(False);ax.tick_params(axis='y',left=False)
for y,d in [(7,'D1'),(4,'D2'),(1,'D3')]:
    ax.text(-.07,y,d,transform=ax.get_yaxis_transform(),va='center',ha='left',
            fontsize=8,fontweight='bold')
fig.subplots_adjust(left=.13,right=.94,bottom=.20,top=.90);save(fig,'fig2','fig2_d')

donor_plot(('lt_orig','lt_rot','lt_lga_auto_gt','lt_lga_oracle'),('Original','Rotated','LGA-Auto','LGA-Oracle'),('fig3','fig3_a'),'Label-transfer accuracy (LT)',(0,.82))
fig,ax=plt.subplots(figsize=(5,3.8));x=np.arange(3)
vals=[100*AUD['paired'][d]['recovery_auto'] for d in ('D1','D2','D3')]
ax.bar(x,vals,color=[COLOR['D1'],ORANGE,COLOR['D3']],width=.58,edgecolor='black',linewidth=.6,
       hatch=['/','/','/'])
for i,v in enumerate(vals):ax.text(i,v+1,f'{v:.1f}%',ha='center')
ax.set_xticks(x,['Donor 1','Donor 2','Donor 3']);ax.set_ylim(0,100);ax.set_ylabel('LGA-Auto recovery (%)')
ax.spines['top'].set_visible(True);ax.spines['right'].set_visible(True)
fig.tight_layout();save(fig,'fig3','fig3_b')
fig,ax=plt.subplots(figsize=(5,3.25))
keys=['mdiag_rot','mdiag_lga_auto','mdiag_lga_oracle']
for di,d in enumerate(('D1','D2','D3')):
    for xi,k in enumerate(keys):
        vals=[r[k] for r in PAIRED[d]]
        ax.scatter(np.full(len(vals),xi)+np.linspace(-.08,.08,len(vals))+(di-1)*.11,vals,
                   s=12,marker=MARKER[d],color=COLOR[d],alpha=.75)
        ax.plot([xi-.12,xi+.12],[st.mean(vals)]*2,color=COLOR[d],lw=1.4)
ax.axhline(0,color='0.7',ls='--');ax.set_xticks(range(3),['Rotated','LGA-Auto','LGA-Oracle'])
ax.set_ylabel('Centroid similarity ($M_{diag}$)');ax.set_ylim(-.2,1.05)
for d in ('D1','D2','D3'):ax.scatter([],[],color=COLOR[d],marker=MARKER[d],s=14,label=d.replace('D','Donor '))
ax.legend(frameon=False,fontsize=7,loc='upper left');fig.tight_layout();save(fig,'fig3','fig3_c')

fig,ax=plt.subplots(figsize=(5,3.65))
for p in PM:
    yy=[p[k] for k in ('lt_rot','lt_zca_only','lt_lga_oracle')]
    soft=tuple(.32*np.array(to_rgb(COLOR[p['donor']]))+.68)
    ax.plot(range(3),yy,color=soft,lw=.8)
    ax.scatter(range(3),yy,marker=MARKER[p['donor']],s=17,color=COLOR[p['donor']],zorder=3)
ax.set_xticks(range(3),['Orthogonally\nperturbed','+ ZCA','+ Procrustes\n(LGA-Oracle)']);ax.set_ylabel('Label-transfer accuracy (LT)')
ax.set_ylim(0,.7);ax.grid(axis='y',color='0.88',lw=.6)
for d in ('D1','D2','D3'):ax.scatter([],[],color=COLOR[d],marker=MARKER[d],s=16,label=d.replace('D','Donor '))
ax.legend(frameon=False,fontsize=7,loc='upper left')
fig.tight_layout();save(fig,'fig4','fig4_a')
fig,ax=plt.subplots(figsize=(5,3.65))
for i,d in enumerate(('D1','D2','D3')):
    vals=[100*p['f_zca'] for p in PM if p['donor']==d]
    ax.scatter(np.full(len(vals),i)-.12,100-np.array(vals),color=COLOR['D1'],alpha=.55,s=20,marker='s')
    ax.scatter(np.full(len(vals),i)+.12,vals,color=ORANGE,alpha=.55,s=20,marker='o')
    f=AUD['paired'][d]['fraction_zca']
    ax.scatter(i-.12,100*(1-f),color=COLOR['D1'],edgecolor='black',s=75,marker='s',zorder=5)
    ax.scatter(i+.12,100*f,color=ORANGE,edgecolor='black',s=75,marker='o',zorder=5)
    ax.text(i-.12,100*(1-f)+5,f'{100*(1-f):.1f}%',ha='center',fontsize=7,color=COLOR['D1'],fontweight='bold')
    ax.text(i+.12,100*f+5,f'{100*f:.1f}%',ha='center',fontsize=7,color=ORANGE,fontweight='bold')
ax.axhline(100,color='0.7',lw=.8,ls='--');ax.set_xticks(range(3),['Donor 1','Donor 2','Donor 3'])
ax.set_ylabel('Contribution to LGA-Oracle LT recovery (%)');ax.set_ylim(-25,130)
ax.grid(axis='y',color='0.9',lw=.5)
ax.scatter([],[],marker='s',color=COLOR['D1'],label='Procrustes');ax.scatter([],[],marker='o',color=ORANGE,label='ZCA')
ax.legend(frameon=False,loc='upper left',ncol=1,fontsize=7)
fig.tight_layout();save(fig,'fig4','fig4_b')
fig,ax=plt.subplots(figsize=(5.5,3.65))
for j,p in enumerate(PM):
    d=p['donor'];ax.errorbar(j,p['mdiag_lga_oracle'],yerr=p['mdiag_lga_oracle_sd'],fmt=MARKER[d],
                 ms=4,capsize=2,elinewidth=.9,color=COLOR[d])
ax.set_xticks(range(9),[f"{p['donor']}-{p['index']}" for p in PM])
for j in (2.5,5.5):ax.axvline(j,color='0.8',ls=':',lw=.8)
ax.set_xlabel('Section pair',fontweight='bold');ax.set_ylabel('Anatomical layer centroid similarity ($M_{diag}$)',fontweight='bold')
ax.set_ylim(.85,1.005);ax.set_yticks([.85,.90,.95,1.00])
ax.spines['left'].set_linewidth(1.15);ax.spines['bottom'].set_linewidth(1.15)
ax.grid(axis='y',color='0.88',lw=.6)
for d in ('D1','D2','D3'):ax.scatter([],[],color=COLOR[d],marker=MARKER[d],s=14,label=d.replace('D','Donor '))
ax.legend(frameon=False,fontsize=8,loc='lower right')
fig.tight_layout();save(fig,'fig4','fig4_c')
fig,ax=plt.subplots(figsize=(5.5,3.65))
for j,p in enumerate(PM):
    val=100*p['f_zca']; ax.bar(j,val,color=COLOR[p['donor']],edgecolor='black',linewidth=.6,width=.62,zorder=3)
    ax.text(j,val+(1.3 if val>=0 else -2.5),f'{val:.1f}',ha='center',va='bottom' if val>=0 else 'top',fontsize=8,fontweight='bold')
for j in (2.5,5.5):ax.axvline(j,color='0.8',ls=':',lw=.8)
ax.axhline(0,color='0.4',lw=.8);ax.set_xticks(range(9),[f"{p['donor']}-{p['index']}" for p in PM])
ax.set_xlabel('Section pair',fontweight='bold');ax.set_ylabel('ZCA contribution to\nLGA-Oracle LT recovery (%)',fontweight='bold')
ax.set_ylim(-30,35);ax.set_yticks([-30,-20,-10,0,10,20,30]);ax.spines['left'].set_linewidth(1.15)
ax.spines['bottom'].set_linewidth(1.15)
ax.set_axisbelow(True);ax.grid(axis='y',color='0.9',lw=.5,zorder=0)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=COLOR[d],edgecolor='black',label=d.replace('D','Donor '))
                   for d in ('D1','D2','D3')],frameon=False,fontsize=8,loc='lower right')
fig.tight_layout();save(fig,'fig4','fig4_d')

encoder=json.loads((RAW/'diagnostics'/'encoder_sharing.json').read_text())['results']
group=defaultdict(list)
for r in encoder:group[(r['donor'],r['pair'])].append(r)
fig,ax=plt.subplots(figsize=(5.4,3.65))
for j,(key,records) in enumerate(sorted(group.items())):
    vals=[st.mean(r[k]['CD'] for r in records) for k in ('shared','independent')]
    ax.plot(vals,[j,j],color='#9aa9bb',lw=.9)
    ax.scatter(vals[0],j,s=16,color='#6c757d',zorder=3)
    ax.scatter(vals[1],j,s=16,color='#4c78a8',zorder=3)
labels=[]
for key in sorted(group):
    d=key[0].replace('Donor','D')
    ids=sorted({part for group_key in group if group_key[0]==key[0]
                for part in group_key[1].split('-')})
    labels.append(d+' '+''.join('ABCDEFGHIJKLMNOPQRSTUVWXYZ'[ids.index(part)]
                                 for part in key[1].split('-')))
ax.set_yticks(range(len(group)),labels);ax.invert_yaxis()
ax.scatter([],[],s=16,color='#6c757d',label='Shared encoder')
ax.scatter([],[],s=16,color='#4c78a8',label='Separate encoders')
ax.legend(frameon=False,loc='upper right')
ax.set_xlabel('Covariance Frobenius distance (a.u.)');fig.tight_layout();save(fig,'fig5','fig5_b')

old=json.loads((HERE/'results'/'figure6'/'cross_method_lga_results.json').read_text())
vae=json.loads((HERE/'results'/'figure6'/'vae_lga_results.json').read_text())
gcn=json.loads((RAW/'figure6'/'cross_method_gcn_results.json').read_text())
methods=[('PCA',[v for v in old.values() if v['method']=='PCA']),
         ('Random Projection',[v for v in old.values() if v['method'].lower().startswith('random')]),
         ('GCN-AE',list(gcn.values())),('VAE',list(vae.values()))]
assert all(len(v)==3 for _,v in methods),[(k,len(v)) for k,v in methods]
fig,ax=plt.subplots(figsize=(5.25,3.6));x=np.arange(4);w=.34
for j,(name,rs) in enumerate(methods):
    for index,k in enumerate(('lt_post_rotation','lt_lga_auto')):
        vals=[r[k] for r in rs]
        ax.bar(j+(index-.5)*w,st.mean(vals),width=w,yerr=st.stdev(vals),capsize=3,
            color=[COLOR['D1'],ORANGE][index],edgecolor='black',linewidth=.5,label=['Before LGA-Auto','After LGA-Auto'][index] if j==0 else None)
ax.set_xticks(x,[n for n,_ in methods]);ax.set_ylabel('Label-transfer accuracy (LT)')
ax.set_ylim(0,.6);ax.grid(axis='y',color='0.9',lw=.55);ax.set_axisbelow(True)
ax.legend(frameon=False);fig.tight_layout();save(fig,'fig6','fig6')

s1a=json.loads((RAW/'union_s1a_threshold.json').read_text())
fig,ax=plt.subplots(figsize=(5.3,3.8));xx=s1a['thresholds'];yy=[s1a['mean_LT']]*len(xx)
ax.errorbar(xx,yy,yerr=[s1a['sd_LT']]*len(xx),fmt='o-',color=COLOR['D1'],capsize=3,
            lw=1,ms=4,alpha=.85,label='LGA-Oracle LT')
ax.fill_between(xx,np.array(yy)-s1a['sd_LT'],np.array(yy)+s1a['sd_LT'],
                color=tuple(.15*np.array(to_rgb(COLOR['D1']))+.85))
ax.axhline(s1a['baseline_unrotated_LT'],ls='--',color='gray',lw=.9,label='Baseline LT')
ax2=ax.twinx();ax2.plot(xx,[100]*len(xx),'s:',color=COLOR['D2'],lw=1,ms=4,label='ZCA activation rate')
ax.set_xlabel('Conditional ZCA threshold $\\tau$');ax.set_ylabel('Label-transfer accuracy (LT)')
ax.set_ylim(.44,.52);ax.set_xticks(xx)
ax2.set_ylabel('ZCA activation rate (%)');ax2.set_ylim(0,115)
handles,labels=ax.get_legend_handles_labels()
more,more_labels=ax2.get_legend_handles_labels()
ax.legend(handles+more,labels+more_labels,frameon=False,loc='lower center',
          bbox_to_anchor=(.5,-.30),ncol=3,fontsize=7)
fig.tight_layout();save(fig,'supp','fig_s1_a')

s1b=json.loads((RAW/'s1b_group_count_relative.json').read_text())
fig,ax=plt.subplots(figsize=(5.3,2.8));kvals=[3,5,7,10,15]
for j,p in enumerate(sorted(set(r['pair'] for r in s1b['records']))):
    records=[[r['delta_LT_vs_K7'] for r in s1b['records'] if r['pair']==p and r['K']==k] for k in kvals]
    means=[st.mean(v) for v in records]
    errs=[st.pstdev(v) for v in records]
    ax.errorbar(kvals,means,yerr=errs,fmt=['o-','s-','^-'][j],lw=1,ms=3,capsize=2,
                color=[COLOR['D1'],COLOR['D2'],COLOR['D3']][j],label=p.replace('→','–'))
means=[next(r['mean_delta_LT_vs_K7'] for r in s1b['summary'] if r['K']==k) for k in kvals]
sds=[next(r['sd_delta_LT_vs_K7'] for r in s1b['summary'] if r['K']==k) for k in kvals]
ax.errorbar(kvals,means,yerr=sds,fmt='o-',color='#222222',lw=1,ms=3,capsize=2,label='Overall mean (n=9)')
ax.axhline(0,color='0.6',ls='--');ax.set_xticks(kvals);ax.set_xlabel('Number of spatial groups ($K$)')
ax.set_ylabel('$LT(K)-LT(7)$');ax.legend(frameon=False,fontsize=6,loc='lower right')
fig.tight_layout();save(fig,'supp','fig_s1_b')

print('Regenerated 15 graph-dependent EPS panels')
