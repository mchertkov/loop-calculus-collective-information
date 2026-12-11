"""Regenerate the new vector figures from archived exploratory records.
The two PNG figures from the supplied six-page draft are retained unchanged.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'; OUT=ROOT/'figures'
plt.rcParams.update({'font.family':'serif','font.size':10,'axes.labelsize':10,'axes.titlesize':11,'legend.fontsize':8.4,'xtick.labelsize':9,'ytick.labelsize':9,'pdf.fonttype':42,'savefig.dpi':250,'axes.spines.top':False,'axes.spines.right':False})
colors=['#2a6496','#d17b29','#168678','#665486']
read=lambda f:json.loads((DATA/f).read_text())
bulk=read('bulk_results.json')['rows']; ext=read('extended.json')['extended']; dual=read('dual_results.json')['rows']
fig,axs=plt.subplots(1,2,figsize=(7.05,3.05),sharex=True,layout='constrained')
for ax,kind,beta,labels,limits in [(axs[0],'square',4,['square_all','square_checker'],(.25,.355)),(axs[1],'tri',3,['tri_all','tri_up'],(.22,.415))]:
    ref=next(r['entropy'] for r in bulk if r['kind']==labels[0] and r['beta']==beta and r['method']=='exact')
    gbp=next(r['entropy'] for r in bulk if r['kind']==labels[0] and r['beta']==beta and r['method']=='gbp')
    for idx,lab in enumerate(labels):
        rows=[r for r in bulk if r['kind']==lab and r['beta']==beta and r['method']=='rect']+[r for r in ext if r['kind']==lab and r['beta']==beta]
        rows.sort(key=lambda r:r['k']);
        ax.plot([r['k'] for r in rows],[r['entropy'] for r in rows],'-o',ms=3.2,lw=1.3,color=colors[idx],label='All faces' if idx==0 else 'One color / orientation')
    rows=[r for r in dual if r['kind']==kind and r['beta']==beta];rows.sort(key=lambda r:r['k'])
    ax.plot([r['k'] for r in rows],[r['entropy'] for r in rows],'-s',ms=3.1,lw=1.35,color=colors[2],label='Parity BP + CCE')
    ax.axhline(ref,color='black',lw=1.1,label='Bulk reference');ax.axhline(gbp,color='#737373',lw=1.05,ls='--',label='Spin GBP (symmetric)')
    # Published tensor-index R2, not an equivalent order or algorithm.
    ax.axhline(.280 if kind=='square' else .321,color='#777',lw=.9,ls=':',label='Published tensor R2')
    ax.set_title('(a) Villain, $\\beta=4$' if kind=='square' else '(b) Triangular AF, $\\beta=3$')
    ax.set_xlabel('Rectangle cutoff $k$');ax.set_xlim(.8,12.4);ax.set_xticks([1,2,4,6,8,10,12]);ax.grid(axis='y',alpha=.17)
    # For Villain BP at k=1, show the near-zero result with annotation instead of clipping unannounced.
    if kind=='square':
        ax.set_ylim(0,.36)
        ax.annotate('all-face BP\n0.0030',xy=(1,.003018),xytext=(2.1,.067),fontsize=8,arrowprops={'arrowstyle':'-','lw':.65,'color':'#666'})
    else: ax.set_ylim(*limits)
axs[0].set_ylabel('Entropy per spin');axs[1].legend(loc='lower right',frameon=False,fontsize=7.5)
fig.savefig(OUT/'two_layer_entropy.pdf');plt.close(fig)

fin=read('finite_results.json')['rows'];chk=read('checker_results.json')['rows']
fig,axs=plt.subplots(1,2,figsize=(7.05,2.9),layout='constrained')
betas=[.45,1.,2.]
for ax,metric,ttl in zip(axs,['m_mae','q_mae'],['(a) Magnetization','(b) Bond moments']):
    for idx,(rows,m,k,label) in enumerate([(fin,'GBP',None,'Three-layer spin GBP'),(fin,'BP+CCE',3,'All-plaquette BP+CCE'),(chk,None,6,'Checkerboard BP+CCE')]):
        vals=[];lo=[];hi=[]
        for b in betas:
            sel=[r[metric] for r in rows if r['beta']==b and (m is None or r['method']==m) and (k is None or r.get('k')==k)]
            vals.append(np.median(sel));lo.append(min(sel));hi.append(max(sel))
        vals=np.array(vals);ax.errorbar(betas,vals,yerr=[vals-np.array(lo),np.array(hi)-vals],color=colors[idx],marker=['o','s','^'][idx],lw=1.3,ms=4,capsize=2,label=label)
    ax.set_yscale('log');ax.set_xlabel('Interaction scale $\\beta$');ax.set_title(ttl);ax.set_xticks(betas);ax.grid(axis='y',which='major',alpha=.2)
axs[0].set_ylabel('Mean absolute error');axs[0].legend(loc='upper left',frameon=False,fontsize=7.4)
fig.savefig(OUT/'two_layer_field_errors.pdf');plt.close(fig)

# Representation schematic: separate geometric support from factor graph incidence.
fig,axs=plt.subplots(1,3,figsize=(7.05,2.65),layout='constrained')
for ax in axs:
    ax.set_xlim(-.45,3.45);ax.set_ylim(-.6,3.5);ax.set_aspect('equal');ax.axis('off')
for j,ax in enumerate(axs[:2]):
    for x in range(3):
        for y in range(3):
            active=(j==0 or (x+y)%2==0)
            ax.add_patch(Rectangle((x,y),1,1,facecolor='#dceeea' if active else '#fff',edgecolor='#8e9ba0',lw=.7))
            if active:
                ax.add_patch(Rectangle((x+.35,y+.35),.3,.3,facecolor='#168678',edgecolor='none'))
                for i in [0,1]:
                    for k in [0,1]:ax.plot([x+.5,x+i],[y+.5,y+k],color='#168678',lw=.75,alpha=.6,zorder=1)
    for x in range(4):
        for y in range(4):ax.add_patch(Circle((x,y),.085,facecolor='#263744',edgecolor='white',lw=.45,zorder=4))
    ax.text(1.5,-.36,('(a) All plaquettes\nshared bonds split' if j==0 else '(b) Checkerboard\nunique bond ownership'),ha='center',va='center',fontsize=9)
ax=axs[2]
for x in range(3):
    for y in range(3):
        ax.add_patch(Rectangle((x+.36,y+.36),.28,.28,facecolor='#168678',edgecolor='none'))
        if x<2:
            ax.plot([x+.64,x+1.36],[y+.5,y+.5],color='#60727c',lw=1.1);ax.add_patch(Circle((x+1,y+.5),.095,facecolor='#d17b29',edgecolor='white',lw=.45,zorder=3))
        if y<2:
            ax.plot([x+.5,x+.5],[y+.64,y+1.36],color='#60727c',lw=1.1);ax.add_patch(Circle((x+.5,y+1),.095,facecolor='#d17b29',edgecolor='white',lw=.45,zorder=3))
ax.text(1.5,-.36,'(c) Dual parity graph\nedge satisfaction variables',ha='center',va='center',fontsize=9)
fig.savefig(OUT/'plaquette_representations.pdf');plt.close(fig)

# Physically marked regions: intentionally illustrative, not the experimental coefficient pattern.
fig,ax=plt.subplots(figsize=(7.05,2.9),layout='constrained');ax.axis('off');ax.set_aspect('equal');ax.set_xlim(-.75,9.85);ax.set_ylim(-1.25,3.9)
for b,off in [('A',0),('B',5.2)]:
    ax.add_patch(Rectangle((off-.33,-.33),3.66,3.66,facecolor='#f2f5f5',edgecolor='#617880',lw=1.2,zorder=0))
    for i in range(4):
        for j in range(4):
            if i<3:ax.plot([off+i,off+i+1],[j,j],color='#99a5ab',lw=.85)
            if j<3:ax.plot([off+i,off+i],[j,j+1],color='#99a5ab',lw=.85)
            ax.add_patch(Circle((off+i,j),.075,facecolor='#263744',edgecolor='none',zorder=3))
    for i,j in [(1,0),(1,3),(0,2),(3,2)]:ax.add_patch(Circle((off+i,j),.14,facecolor='#168678',edgecolor='white',lw=.7,zorder=4))
    ax.text(off+1.5,3.55,'Region $'+b+'$',ha='center',fontsize=10)
ax.plot([3,5.2],[2,2],color='#168678',lw=2.2);ax.text(4.1,2.22,'active port link',ha='center',fontsize=8.7,color='#126e64')
ax.plot([3,5.2],[1,1],color='#b66a24',lw=1.7,ls='--');ax.scatter([3,5.2],[1,1],facecolors='white',edgecolors='#b66a24',s=38,zorder=5);ax.text(4.1,.73,'zero-strength source',ha='center',fontsize=8.6,color='#995820')
ax.text(1.5,-.62,r'$T_A(p_A),\quad \mu_i(p_A)$',ha='center',fontsize=10)
ax.text(6.7,-.62,r'$T_B(p_B),\quad \mu_j(p_B)$',ha='center',fontsize=10)
ax.text(4.1,-1.06,r'$q_{ij}=\sum_{p_A,p_B}P_{AB}(p_A,p_B)\,\mu_i(p_A)\mu_j(p_B)$',ha='center',fontsize=11)
fig.savefig(OUT/'marked_regional_scheme.pdf');plt.close(fig)
