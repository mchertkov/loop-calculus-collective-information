"""Scientific figure from the frozen prediction join and public intervention records."""
from common_refine import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def run():
    cases=json.loads((DIR/'scores.json').read_text())['cases']
    cases=[c for c in cases if c['key'][-1]>1]
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.4),layout='constrained')
    x=np.arange(len(cases))
    for m,style,col in [('variable8','o-','#08766b'),('MPS8-6','^-','#bb582e'),('MPS8-full','s--','#355c86')]:
        for ax,field in zip(axes,['error','cpu']):
            ax.plot(x,[abs(c['methods'][m][field]) for c in cases],style,color=col,label={'variable8':'Variable windows','MPS8-6':'Six-bridge windows','MPS8-full':'Full rank-eight entropy'}[m],lw=1.6)
    for a in axes:
        a.set_xticks(x,['16 regular','16 irregular','20 regular','20 irregular'])
        a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.2)
        a.set_xlabel('Fresh parent by bridge count and geometry')
    axes[0].set(yscale='log',ylabel='Absolute physical MI error (nats)',title='Accuracy on four strong seams')
    axes[0].axhline(.001,ls=':',color='black',label='0.001-nat target')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=4, frameon=False, fontsize=9)
    axes[1].set(ylabel='Single-core CPU seconds',title='Complete inference cost')
    fig.savefig(DIR/'fresh-strong-cuts.png',dpi=170)
    plt.close(fig)
if __name__=='__main__':run()
