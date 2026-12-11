"""Vector schematics and replot of archived ACADI results; no new simulations.
Data transcribed at the precision of the consolidation tables and the accepted reports.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle, FancyArrowPatch
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
DATA=ROOT/'data'; d=json.loads((DATA/'collective_figures.json').read_text())
plt.rcParams.update({'font.family':'serif','font.size':10,'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':8.5,'xtick.labelsize':9,'ytick.labelsize':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight','savefig.pad_inches':.05})
blue='#326a9d'; teal='#168678'; amber='#bc722f'; violet='#77629a'; gray='#566b77'; ink='#263744'; pale='#eaf1f3'
def save(fig,n): fig.savefig(OUT/(n+'.pdf')); plt.close(fig)
def diagram(w,h,xlim,ylim):
    fig,ax=plt.subplots(figsize=(w,h)); ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis('off'); return fig,ax
def box(ax,x,y,w,h,txt,fc=pale,ec=gray,fs=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.04,rounding_size=.09',facecolor=fc,edgecolor=ec,lw=1)); ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,color=ink)
def arrow(ax,x1,y1,x2,y2): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=10,color=gray,lw=.9))
# Shared overview source keeps the box-fit checks active on every replot.
from make_paper_schematics import main as make_paper_schematics
make_paper_schematics()
# Physical separator
fig,ax=diagram(7.0,2.6,(-.35,11.4),(-.65,4.0))
for x0,lab,col in [(0,'$L$',blue),(6.7,'$R$',teal)]:
    ax.add_patch(Rectangle((x0-.15,-.13),4.5,3.35,facecolor=col,alpha=.07,edgecolor=col,lw=1.2))
    for x in range(5):
        for y in range(4):
            xx=x0+x; yy=y
            if x<4: ax.plot([xx,xx+1],[yy,yy],color='#a6b1b6',lw=.8,zorder=1)
            if y<3: ax.plot([xx,xx],[yy,yy+1],color='#a6b1b6',lw=.8,zorder=1)
            cut=(x==4 if x0==0 else x==0)
            ax.add_patch(Circle((xx,yy),.095 if not cut else .14,facecolor=col if cut else ink,edgecolor='white',lw=.5,zorder=3))
    ax.text(x0+2,3.55,'Region '+lab,ha='center',fontsize=11)
for y in range(4):ax.plot([4.15,6.55],[y,y],color=amber,lw=1.5)
ax.text(5.35,3.55,'$W(a,b)$',ha='center',color=amber)
ax.text(2,-.42,'Interior $\\to$ $U(a)$',ha='center');ax.text(8.7,-.42,'Interior $\\to$ $V(b)$',ha='center')
ax.text(4.0,3.3,'$A$',color=blue,ha='center');ax.text(6.7,3.3,'$B$',color=teal,ha='center')
save(fig,'physical_boundary')
# Variable window illustration
fig,ax=diagram(7.05,2.4,(0,12.2),(-.1,4.2))
for row,(lab,ks,col) in enumerate([('$A$', [1,2,2,3,5,3,2,4,3],blue),('$B$', [1,2,2,4,4,3,3,2,4],teal),('$X$', [1,2,3,3,4,2,4,3,5],amber)]):
    y=3.3-row*1.25; ax.text(.25,y,lab,fontsize=13,ha='center',va='center')
    for i,k in enumerate(ks):
        x=1.1+i*1.16
        ax.add_patch(Circle((x,y),.13,fc=col,ec='white',lw=.7,zorder=3))
        if i<len(ks)-1:ax.plot([x+.13,x+1.03],[y,y],color=gray,lw=.7)
        ax.text(x,y-.36,str(k),ha='center',va='center',color=col,fontsize=9)
    i=[4,5,7][row]; k=ks[i]; x=1.1+i*1.16; j=i-k+1
    ax.add_patch(FancyBboxPatch((1.1+j*1.16-.25,y-.22),k*1.16-.66,.44,boxstyle='round,pad=.035',fc=col,alpha=.1,ec=col,lw=1.1,zorder=2))
ax.text(11.65,3.3,'$k_i^A$',ha='center',color=blue);ax.text(11.65,2.05,'$k_i^B$',ha='center',color=teal);ax.text(11.65,.8,'$k_i^X$',ha='center',color=amber)
ax.text(6.1,3.92,'Local histories chosen separately; exterior from the full represented train',ha='center',fontsize=10)
save(fig,'adaptive_windows_scheme')
# Villain-only figure; base data retained from previous draft
bulk=json.loads((DATA/'bulk_results.json').read_text())['rows'];ext=json.loads((DATA/'extended.json').read_text())['extended'];dual=json.loads((DATA/'dual_results.json').read_text())['rows']
fig,ax=plt.subplots(figsize=(6.6,3.2),layout='constrained')
for lab,name,c,m in [('square_all','All plaquettes',blue,'o'),('square_checker','Checkerboard',amber,'s')]:
    rows=sorted([r for r in bulk if r['kind']==lab and r['beta']==4 and r['method']=='rect']+[r for r in ext if r['kind']==lab and r['beta']==4],key=lambda r:r['k'])
    ax.plot([r['k'] for r in rows],[r['entropy'] for r in rows],'-'+m,color=c,ms=4,label=name)
rows=sorted([r for r in dual if r['kind']=='square' and r['beta']==4],key=lambda r:r['k']);ax.plot([r['k'] for r in rows],[r['entropy'] for r in rows],'-^',color=teal,ms=4,label='Dual parity BP + CCE')
ax.axhline(.29156962,c='k',lw=1.15,label='Exact bulk');ax.axhline(.26263064,c=gray,ls='--',lw=1,label='Symmetric spin GBP');ax.axhline(.280,c=gray,ls=':',lw=1,label='Published tensor R2')
ax.set(xlabel='Factor-coordinate rectangle side $k$',ylabel='Entropy per spin (nat)',xlim=(.7,12.4),ylim=(0,.37));ax.set_xticks([1,2,4,6,8,10,12]);ax.grid(alpha=.16);ax.legend(loc='lower right',ncol=2,frameon=False)
save(fig,'villain_reference')
# CDL proxy plot (zero shown at a marked display floor)
fig,axs=plt.subplots(1,2,figsize=(7.0,3),layout='constrained',sharey=True)
D=d['cdl']['D'];floor=1e-5
for idx,ax in enumerate(axs):
    costs=D**4*np.arange(1,7)**2; err=np.array(d['cdl']['mps_errors'][idx]); ax.loglog(costs,np.maximum(err,floor),'-o',color=blue,ms=4,label='Boundary MPS');ax.scatter([D**3],[d['cdl']['one_face'][idx]],marker='s',s=35,c=amber,label='One face, unit weight');ax.scatter([D**4],[floor],marker='D',s=35,c=teal,label='Both faces, exact');ax.annotate('exact',xy=(D**4,floor),xytext=(D**3*1.4,floor*3),fontsize=8,color=teal);ax.annotate('rank 6',xy=(costs[-1],floor),xytext=(costs[-1]/3,floor*3.2),fontsize=8,color=blue)
    ax.set(xlabel='Leading work proxy',title=f'({chr(97+idx)}) $\\alpha={d["cdl"]["alpha"][idx]}$',ylim=(floor*.5,2));ax.grid(alpha=.17,which='both')
axs[0].set_ylabel('Normalized Frobenius error');axs[0].set_yticks([1e-5,1e-4,1e-3,1e-2,1e-1,1]);axs[0].set_yticklabels(['0 (exact)','$10^{-4}$','$10^{-3}$','$10^{-2}$','$10^{-1}$','1']);axs[1].legend(frameon=False,loc='upper right',fontsize=7.6)
save(fig,'cdl_frontier')
# Island schematic, 3 by 3 tiles; horizontal cut alignment
fig,axs=plt.subplots(1,2,figsize=(7.05,3.0),layout='constrained')
for idx,ax in enumerate(axs):
    ax.set_aspect('equal');ax.axis('off'); sizes=[4,4,4] if idx==0 else [3,5,4]; xs=np.r_[0,np.cumsum(np.array(sizes)+.7)]; ys=xs.copy()
    for i,si in enumerate(sizes):
      for j,sj in enumerate(sizes):
        x=xs[j];y=ys[i]
        ax.add_patch(Rectangle((x-.25,y-.25),sj-.5,si-.5,facecolor=pale,edgecolor=gray,lw=.75))
        for a in range(sj):
          for b in range(si):
            if a<sj-1:ax.plot([x+a,x+a+1],[y+b,y+b],c='#99a7ad' if b%2==0 else '#b98b65',lw=.6)
            if b<si-1:ax.plot([x+a,x+a],[y+b,y+b+1],c='#99a7ad',lw=.6)
            ax.add_patch(Circle((x+a,y+b),.08,fc=ink,ec='none'))
        if j<2:ax.plot([x+sj-1,xs[j+1]],[y+si//2]*2,c=teal,lw=1.7)
        if i<2:ax.plot([x+sj//2]*2,[y+si-1,ys[i+1]],c=teal,lw=1.7)
    ax.axvline(xs[1]-.8,ls='--',c=amber,lw=1.2);ax.set_xlim(-.5,xs[-1]-.1);ax.set_ylim(-.5,ys[-1]-.1);ax.set_title(('(a) Regular tiles' if idx==0 else '(b) Irregular tiles'))
save(fig,'island_geometry')
# redundancy bars & waterfall
fig,axs=plt.subplots(1,2,figsize=(7.05,3.1),layout='constrained')
a=axs[0]; b=axs[1]; xx=np.arange(2)
a.bar(xx-.18,[d['redundancy'][k]['physical'] for k in ['regular','irregular']],width=.36,color=teal,label='Physical MI');a.bar(xx+.18,[d['redundancy'][k]['pair_sum'] for k in ['regular','irregular']],width=.36,color=gray,label='Exact pair sum');a.set_xticks(xx,['Regular','Irregular']);a.set_ylabel('MI (nat)');a.set_title('(a) Same number of bridges');a.legend(frameon=False,loc='upper right',fontsize=8);a.grid(axis='y',alpha=.15)
r=d['redundancy']['irregular']; vals=[r['pair_sum'],r['TC'][2],-r['TC'][0],-r['TC'][1]]; y=0
for i,v in enumerate(vals):
    b.bar(i,abs(v),bottom=min(y,y+v),width=.6,color=gray if i==0 else blue if v>0 else amber);y+=v
    if i<3:b.plot([i+.3,i+.7],[y,y],ls=':',c=gray,lw=.8)
    b.text(i,max(y,y-v)+.18,f'{v:+.3f}' if i else f'{v:.3f}',ha='center',fontsize=8)
b.bar(4,r['physical'],width=.6,color=teal);b.text(4,r['physical']+.18,f'{r["physical"]:.3f}',ha='center',fontsize=8);b.set_xticks(range(5),['Pair\nsum','$+\\mathcal{T}(X)$','$-\\mathcal{T}(A)$','$-\\mathcal{T}(B)$','Exact']);b.set_title('(b) Irregular: entropy accounting');b.set_ylim(0,10.4);b.set_ylabel('MI (nat)');b.grid(axis='y',alpha=.15)
save(fig,'collective_redundancy')
# Entropy convergence
fig,axs=plt.subplots(1,2,figsize=(7.05,3.0),layout='constrained')
e=d['entropy'];k=e['orders'];ax=axs[0]
ax.semilogy(k,e['regular_error'],'-o',color=teal,ms=4,label='Regular');ax.semilogy(k,e['irregular_error'],'-s',color=amber,ms=4,label='Irregular');ax.axhline(1e-3,c=gray,ls='--',lw=.9,label='Target');ax.set(xlabel='Window length $k$',ylabel='Absolute MI error (nat)',title='(a) Signed MI combination');ax.legend(frameon=False);ax.set_xticks(k);ax.grid(alpha=.15,which='both')
ax=axs[1]
for val,col,m,n in zip(e['irregular_excess'],[blue,teal,amber],['o','s','^'],['$A$','$B$','$X$']):ax.semilogy(k,val,'-'+m,c=col,ms=4,label=n)
ax.set(xlabel='Window length $k$',ylabel='$H_k(Y)-H(Y)$ (nat)',title='(b) Irregular entropy tails');ax.set_xticks(k);ax.legend(frameon=False);ax.grid(alpha=.15,which='both');save(fig,'entropy_convergence')
# Adaptive comparisons: CPU bars panels I and II + RSS/error bubble
fig,axs=plt.subplots(1,2,figsize=(7.05,3.5),layout='constrained');p=d['policy']; names=p['names']; y=np.arange(len(names)); a,b=axs
for i,c in enumerate(p['panel1']['cpu']):
    if c is not None:a.barh(i-.18,c,height=.33,color=blue,alpha=.76,label='Panel I' if i==0 else None);a.text(c+.05,i-.18,f'{p["panel1"]["pass"][i]}/4',va='center',fontsize=7.5)
for i,c in enumerate(p['panel2']['cpu']):a.barh(i+.18,c,height=.33,color=teal,alpha=.86,label='Panel II' if i==0 else None);a.text(c+.05,i+.18,f'{p["panel2"]["pass"][i]}/4',va='center',fontsize=7.5)
a.set(yticks=y,yticklabels=names,xlim=(0,5.2),xlabel='Aggregate strong-cut CPU (s)',title='(a) Accuracy passes on two panels');a.invert_yaxis();a.legend(frameon=False,loc='lower right',fontsize=8);a.grid(axis='x',alpha=.17)
markers=['v','s','^','o','P','X','D'];cols=[gray,gray,blue,blue,teal,amber,teal]
for i,(c,err,mem) in enumerate(zip(p['panel2']['cpu'],p['panel2']['error'],p['panel2']['rss'])):
    b.scatter(c,err,s=24+mem*.21,marker=markers[i],c=cols[i],alpha=.73,edgecolors=ink,lw=.5,zorder=3)
    off=[(4,4),(4,4),(3,6),(4,2),(5,14),(-56,5),(-65,-13)][i]; b.annotate(f'{names[i]}\n{mem:.0f} MiB',(c,err),xytext=off,textcoords='offset points',fontsize=7.1,ha='left')
b.set_yscale('log');b.axhline(.001,c=gray,ls='--',lw=.9);b.set(xlim=(.5,5.0),ylim=(7e-6,.11),xlabel='Aggregate strong-cut CPU (s)',ylabel='Worst MI error (nat)',title='(b) Panel II tradeoff');b.grid(alpha=.15,which='both');save(fig,'adaptive_frontier')
# Intervals
fig,axs=plt.subplots(1,2,figsize=(7.05,3.1),layout='constrained',sharey=True)
for ax,name,title in zip(axs,['dimer','markov'],['(a) Dimer-capped strip','(b) MPS8, positive memory 3']):
    r=d['intervals'][name];k=np.array(r['k']);lo=np.array(r['lo']);hi=np.array(r['hi']);mid=(lo+hi)/2;ax.errorbar(k,mid,yerr=[mid-lo,hi-mid],fmt='o',capsize=4,c=teal,label='Represented interval');ax.axhline(r['represented'],c=blue,ls=':',lw=1.2,label='Represented MI');ax.axhline(d['intervals']['physical'],c=amber,ls='--',lw=1.2,label='Physical MI');ax.set_xticks(k);ax.set(xlabel='Window length $k$',title=title,ylim=(-.1,11));ax.grid(axis='y',alpha=.16)
axs[0].set_ylabel('MI (nat)');axs[1].legend(frameon=False,fontsize=8,loc='upper right');save(fig,'positive_intervals')
# Information response
fig,ax=plt.subplots(figsize=(6.3,3.0),layout='constrained');r=d['response'];
for k,col,n in [('16_irregular_1to2',blue,'16 bridges: finite change −0.00953'),('20_irregular_1to2',amber,'20 bridges: finite change +0.09416')]:ax.plot(r['t'],r[k],'-o',color=col,ms=5,label=n)
ax.axhline(0,c=gray,lw=.8);ax.set(xlabel='Tilt parameter $t$',ylabel='$\\mathrm{d}I/\\mathrm{d}t$ (nat)',xlim=(-.04,1.04),title='Memory-one to memory-two correction');ax.grid(alpha=.15);ax.legend(frameon=False,loc='upper left');save(fig,'information_response')
