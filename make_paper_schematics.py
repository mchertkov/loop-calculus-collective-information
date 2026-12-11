"""Vector diagrams for the manuscript. These are explanatory drawings."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures'
INK, GRAY, TEAL, BLUE = '#263744', '#566b77', '#168678', '#326a9d'
plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'pdf.fonttype': 42})

def canvas(width, height, xmax, ymax):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([.02, .02, .96, .96])
    ax.set(xlim=(0, xmax), ylim=(0, ymax))
    ax.axis('off')
    return fig, ax

def box(ax, x, y, w, h, text, color='#edf2f3', fs=10):
    patch = FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.03,rounding_size=.07',
                          facecolor=color,edgecolor=GRAY,lw=.9)
    ax.add_patch(patch)
    label = ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,color=INK,
                    linespacing=1.4)
    return patch, label

def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=10,
                                color=GRAY,lw=.9))

def finish(fig, name, boxes=()):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for patch, label in boxes:
        bounds = patch.get_window_extent(renderer)
        text = label.get_window_extent(renderer)
        assert bounds.contains(text.x0,text.y0) and bounds.contains(text.x1,text.y1), name
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.03)
    plt.close(fig)

def overview():
    fig,ax = canvas(7.1,4.0,10,6)
    boxes = [box(ax,2.5,5.05,5,.70,r'Physical model  $p(s)\propto e^{-\beta E(s)}$')]
    boxes.append(box(ax,.6,3.75,8.8,.85,'Exact reorganization\nPaired gauges · refactorization · regional elimination',color='#f7f7f4'))
    arrow(ax,(5,5.02),(5,4.64))
    boxes.append(box(ax,.15,1.95,4.6,1.15,'Local resolution and residuals\nBP / GBP and exact tiles\nLoop and cluster-cumulant corrections',color='#e3f1ec',fs=9))
    boxes.append(box(ax,5.25,1.95,4.6,1.15,'Collective propagation\nCorrelated separator environments\nBoundary MPS',color='#e8eff8',fs=9.5))
    for x in (2.45,7.55): arrow(ax,(5,3.72),(x,3.14))
    ax.plot([1.65,8.35],[1.5,1.5],color=GRAY,lw=.9)
    for x in (2.45,7.55):
        ax.plot([x,x],[1.92,1.5],color=GRAY,lw=.9)
    for x,label in [(0.1,'Local\n$p_i$'),(3.45,'Correlated\n$p_{ij},\\; Cv$'),(6.8,'Collective\n$I(L:R)$')]:
        boxes.append(box(ax,x,.15,3.1,.95,label,color='white'))
        arrow(ax,(x+1.55,1.5),(x+1.55,1.14))
    finish(fig,'inference_framework',boxes)

def roadmap():
    fig,ax = canvas(7.1,5.7,10,9)
    boxes=[]
    boxes.append(box(ax,2.45,8.1,5.1,.7,'§2  Physical law, sources and outputs',fs=10))
    boxes.append(box(ax,.1,6.5,4.6,1.0,'§3  Gauge loop calculus\nFinite and connected corrections',color='#e3f1ec',fs=9.5))
    boxes.append(box(ax,5.3,6.5,4.6,1.0,'§5  Regional elimination\nPhysical marks and susceptibility',color='#e8eff8',fs=9.5))
    for x in (2.4,7.6): arrow(ax,(5,8.06),(x,7.54))
    boxes.append(box(ax,.1,4.9,4.6,1.0,'§4  Interacting references\nGBP, two-layer and dual forms',color='#e3f1ec',fs=9.5))
    boxes.append(box(ax,5.3,4.9,4.6,1.0,'§7  Collective boundary law\nExact MI and shared marginals',color='#e8eff8',fs=9.5))
    for x in (2.4,7.6): arrow(ax,(x,6.46),(x,5.94))
    boxes.append(box(ax,.1,3.3,4.6,1.0,'§6  Marked rectangular CCE\nFree and dressed boundaries',color='#e3f1ec',fs=9.5))
    boxes.append(box(ax,5.3,3.3,4.6,1.0,'§8  Compressed information\nMPS and connected entropy',color='#e8eff8',fs=9.5))
    for x in (2.4,7.6): arrow(ax,(x,4.86),(x,4.34))
    # Marks enter the regional corrections through a separate central lane.
    ax.plot([5.27,5,5,4.9],[6.8,6.8,3.8,3.8],color=GRAY,lw=.9)
    arrow(ax,(4.9,3.8),(4.74,3.8))
    boxes.append(box(ax,1.4,1.75,7.2,.9,'§9  Physical examples and numerical comparisons\n§10  Lessons, open questions and research directions',color='#f7f7f4',fs=9.5))
    for x in (2.4,7.6): arrow(ax,(x,3.26),(x,2.69))
    ax.text(5,.92,'Appendices A–C     Vocabulary · quantum mappings · MPS',ha='center',fontsize=9,color=INK)
    ax.text(5,.53,'Appendices D–G    Derivatives · stationarity · dense seams · bounds',ha='center',fontsize=9,color=INK)
    ax.text(5,.14,'Appendices H–K    Additional evidence · published controls · reproduction',ha='center',fontsize=9,color=INK)
    finish(fig,'paper_roadmap',boxes)

def generalized_loops():
    fig,axs=plt.subplots(1,3,figsize=(7.1,2.1))
    def draw(ax, points, edges, dashed=()):
        for i,j in dashed:
            ax.plot(*zip(points[i],points[j]),color=GRAY,lw=1,ls='--',zorder=1)
        for i,j in edges:
            ax.plot(*zip(points[i],points[j]),color=TEAL,lw=2.2,zorder=2)
        for x,y in points:
            ax.add_patch(Circle((x,y),.06,fc=INK,ec='white',lw=.4,zorder=3))
        ax.set(xlim=(-.2,3.2),ylim=(-.35,2.3),aspect='equal')
        ax.axis('off')
    draw(axs[0],[(.5,.2),(2.5,.2),(1.5,1.9)],[(0,1),(1,2),(2,0)])
    draw(axs[1],[(.1,.3),(.1,1.7),(1.5,1),(2.9,.3),(2.9,1.7)],[(0,1),(1,2),(2,0),(2,3),(3,4),(4,2)])
    draw(axs[2],[(0,.3),(0,1.7),(1.1,1),(1.9,1),(3,.3),(3,1.7)],[(0,1),(1,2),(2,0),(3,4),(4,5),(5,3)],[(2,3)])
    for ax,title,sub in zip(axs,['Simple cycle','Connected generalized loop','Disconnected generalized loop'],['One polymer','One polymer · shared vertex','Two compatible polymers']):
        ax.set_title(title,fontsize=9.1,pad=5)
        ax.text(1.5,-.22,sub,ha='center',fontsize=8.4,color=INK)
    fig.subplots_adjust(left=.02,right=.98,bottom=.08,top=.86,wspace=.09)
    finish(fig,'generalized_loops')

def main():
    overview()
    roadmap()
    generalized_loops()

if __name__=='__main__':
    main()
