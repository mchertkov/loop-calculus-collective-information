"""Vector pedagogical schematics, independent of numerical result data."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
OUT=Path(__file__).parent/'figures'
plt.rcParams.update({'font.family':'serif','font.size':10.5,'pdf.fonttype':42,'mathtext.fontset':'stix'})
ink='#263744'; teal='#168678'; blue='#2a6496'; ochre='#bf712c'; gray='#7e8b90'; pale='#dceeea'
def setup(w,h,xlim,ylim):
    f,a=plt.subplots(figsize=(w,h));a.set(xlim=xlim,ylim=ylim,aspect='equal');a.axis('off');f.subplots_adjust(left=.015,right=.985,top=.97,bottom=.03);return f,a
def node(a,x,y,label=None,r=.18,fill='white',edge=ink):
    a.add_patch(Circle((x,y),r,fc=fill,ec=edge,lw=1.25,zorder=3))
    if label:a.text(x,y,label,ha='center',va='center',zorder=4,fontsize=10.5)
def box(a,x,y,label=None,w=.35,h=.35,fill=pale,edge=teal):
    a.add_patch(Rectangle((x-w/2,y-h/2),w,h,fc=fill,ec=edge,lw=1.3,zorder=3))
    if label:a.text(x,y,label,ha='center',va='center',zorder=4,fontsize=10.5)
def line(a,x,y,c=gray,lw=1.4,ls='-'):
    a.plot([x[0],y[0]],[x[1],y[1]],color=c,lw=lw,ls=ls,zorder=1,solid_capstyle='round')
def arrow(a,x,y,c=ink,scale=12):
    a.add_patch(FancyArrowPatch(x,y,arrowstyle='-|>',mutation_scale=scale,lw=1.3,color=c,zorder=2))
def save(f,name):
    f.savefig(OUT/name,bbox_inches='tight',pad_inches=.07);plt.close(f)

# Triangle: each physical bond becomes a separate degree-two factor.
f,a=setup(7.0,2.65,(-.6,8.2),(-.72,2.8))
P=np.array([[0.,0.],[2.,0.],[1.,1.8]])
for i,j in [(0,1),(0,2),(1,2)]:line(a,P[i],P[j],blue,1.8)
for i,(x,y) in enumerate(P):node(a,x,y,rf'$s_{i+1}$',r=.22,fill='white')
a.text(1,-.45,'(a) Physical Ising graph',ha='center',weight='bold',fontsize=10)
a.text(1,2.35,r'Energy $E(\mathbf{s})$',ha='center',fontsize=11)
a.text(1,-.04,r'$J_{12}$',ha='center',va='top',color=blue,fontsize=10)
arrow(a,(2.65,.92),(3.65,.92),gray,13)
a.text(3.15,1.22,'copy indices',ha='center',fontsize=9)
Q=P+np.array([4.35,0])
for i,j in [(0,1),(0,2),(1,2)]:
    mid=(Q[i]+Q[j])/2;line(a,Q[i],mid,ink,1.4);line(a,mid,Q[j],ink,1.4)
    box(a,*mid,rf'$f_{{{i+1}{j+1}}}$',w=.43,h=.43,fill='#e0eaf4',edge=blue)
for i,(x,y) in enumerate(Q):box(a,x,y,rf'$f_{i+1}$',w=.46,h=.46)
a.text(5.35,2.35,'Equality + field at each site',ha='center',fontsize=10.3)
a.text(5.35,-.45,'(b) Normal factor graph',ha='center',weight='bold',fontsize=10)
a.text(7.0,.92,r'$\sigma_{2,e}$',ha='left',color=ink,fontsize=10)
a.plot([6.82,6.2],[.85,.40],lw=.7,color=gray)
# Legend
box(a,7.28,2.15,w=.22,h=.22);a.text(7.48,2.15,'site',ha='left',va='center',fontsize=8.6)
box(a,7.28,1.78,w=.22,h=.22,fill='#e0eaf4',edge=blue);a.text(7.48,1.78,'bond',ha='left',va='center',fontsize=8.6)
save(f,'nfg_ising.pdf')

# The analytic path-source example.
f,a=setup(5.7,1.85,(-.65,5.65),(-.75,1.65))
for i,x in enumerate([0,2.5,5]):node(a,x,0,rf'$s_{i+1}$',r=.28)
line(a,(0,0),(2.5,0),teal,2.2);line(a,(2.5,0),(5,0),teal,2.2)
a.text(1.25,-.28,r'$J_{12}$',ha='center',color=teal);a.text(3.75,-.28,r'$J_{23}$',ha='center',color=teal)
a.add_patch(FancyArrowPatch((.20,.22),(4.80,.22),connectionstyle='arc3,rad=-.45',arrowstyle='-',linestyle='--',lw=1.8,color=ochre,zorder=1))
a.text(2.5,1.28,r'$J_{13}=0$ (physical source)',ha='center',color=ochre,fontsize=10.5)
a.text(2.5,-.64,r'$\langle s_1s_3\rangle=\tanh(\beta J_{12})\tanh(\beta J_{23})$',ha='center',fontsize=11)
save(f,'zero_bond_chain.pdf')

# Imaginary-time lattice (spatial chain for pedagogical clarity).
f,a=setup(6.8,3.35,(-1.8,7.1),(-.9,3.95))
for n in range(4):
    for j in range(5):
        if j<4:line(a,(j,n),(j+1,n),blue,1.55)
        if n<3:line(a,(j,n),(j,n+1),teal,1.6)
        node(a,j,n,r=.11,fill='white')
a.text(2,3.55,r'one spatial configuration $\mathbf{s}_n$',ha='center',fontsize=11)
arrow(a,(-.67,0),(-.67,3),teal)
a.text(-1.02,1.5,'imaginary time',ha='center',rotation=90,color=teal,va='center')
arrow(a,(0,-.38),(4,-.38),blue)
a.text(2,-.67,'space',ha='center',color=blue)
# Show closure with a schematic exterior dashed connector (one representative column).
a.add_patch(FancyArrowPatch((4.12,3.03),(4.12,-.03),connectionstyle='arc3,rad=-.4',arrowstyle='-',linestyle='--',lw=1.25,color=ochre))
a.text(5.0,3.05,'periodic trace',ha='left',color=ochre,fontsize=9.8)
a.text(5.0,2.06,r'$\delta J_{ij}$',ha='left',color=blue,fontsize=12)
a.text(5.0,1.75,'spatial coupling',ha='left',color=blue,fontsize=9.7)
a.text(5.0,1.08,r'$g_i$',ha='left',color=teal,fontsize=12)
a.text(5.0,.77,'time coupling',ha='left',color=teal,fontsize=9.7)
save(f,'quantum_mapping.pdf')

# Local PEPS double layer, marked contraction.
f,a=setup(6.8,2.95,(-1.4,8.8),(-1.1,2.6))
for base,marked in [(0,False),(5.2,True)]:
    for y,col,lab in [(1.6,blue,r'$A$'),(0,teal,r'$\overline{A}$')]:
        for dx,dy in [(-.95,0),(.95,0),(-.60,-.5),(.60,.5)]:line(a,(base,y),(base+dx,y+dy),col,1.3)
        box(a,base,y,lab,w=.68,h=.52,fill='white',edge=col)
    line(a,(base,0),(base,1.6),ink,1.3)
    if marked:box(a,base,.8,r'$\hat O$',w=.63,h=.4,fill='#f6e9dc',edge=ochre)
    a.text(base,-.77,'(b) Marked physical leg' if marked else '(a) Norm contraction',ha='center',weight='bold',fontsize=10)
    a.text(base+1.12,1.22,r'virtual $\alpha$',ha='left',va='center',color=blue,fontsize=10)
    a.text(base+1.12,.04,r'virtual $\alpha\prime$',ha='left',va='center',color=teal,fontsize=10)
arrow(a,(1.8,.8),(3.55,.8),gray)
a.text(2.68,1.13,'insert operator',ha='center',fontsize=9.5)
save(f,'peps_mapping.pdf')

# Frontier contraction: MPO gate layer, compression, MPS state.
f,a=setup(7.05,3.0,(-1.65,8.0),(-.78,3.45))
xs=np.arange(6)*1.05
for j,x in enumerate(xs):
    for y,col in [(2.8,blue),(1.55,gray),(.25,teal)]:
        box(a,x,y,w=.36,h=.36,fill='white' if y==1.55 else ('#e0eaf4' if y==2.8 else pale),edge=col)
        if j<5:line(a,(x,y),(xs[j+1],y),col,1.6)
    arrow(a,(x,2.58),(x,1.78),blue,9)
    arrow(a,(x,1.30),(x,.49),teal,9)
a.text(6.0,2.8,r'boundary $\widehat a_{r-1}$',ha='left',va='center',color=blue,fontsize=11)
a.text(6.0,1.55,r'row MPO $T_r$',ha='left',va='center',color=ink,fontsize=11)
a.text(6.0,.25,r'boundary $\widehat a_r$',ha='left',va='center',color=teal,fontsize=11)
a.text(-.85,2.16,'apply',ha='center',va='center',fontsize=9.8)
a.text(-.85,.92,'compress',ha='center',va='center',fontsize=9.8)
a.text(2.625,-.42,r'retain bond dimension $\chi$ along the cut',ha='center',fontsize=10.7)
save(f,'boundary_mps_scheme.pdf')
