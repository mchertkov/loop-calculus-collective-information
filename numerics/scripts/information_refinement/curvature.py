"""A midpoint/endpoint refinement of the tilt response on pre-existing public candidates."""
from panel import PUBLIC
from response import *
def run(key):
    grid=Grid(*fixture(*key)[:4]);mps=grid.mps(8)
    def p(m):return [expand(project(c,m)) for c in mps]
    fitted=[p(m) for m in (1,2,3)]
    rows=[]
    for name,base,new in [('1to2',fitted[0],fitted[1]),('2to3',fitted[1],fitted[2])]:
        R=[np.log(b/a) for a,b in zip(base,new)]
        vals=[];costs=[];I=[]
        for t in [0,.5,1]:
            def deriv():
                v=[normalized(a*np.exp(t*r)) for a,r in zip(base,R)]
                value,k=kernel(v,grid.J)
                return value,sum(np.dot(s,r) for s,r in zip(k,R))
            (val,d),c=timed(deriv);I.append(val);vals.append(d);costs.append(c)
        rows.append(dict(update=name,tangent=vals,cpu=costs,finite=I[-1]-I[0],trapezoid=(vals[0]+vals[2])/2,simpson=(vals[0]+4*vals[1]+vals[2])/6))
    return dict(key=key,rows=rows)
if __name__=='__main__':
    idx=int(sys.argv[1]);v,c=timed(run,PUBLIC[idx]);dump(f'curvature-{idx}',dict(**v,total_cpu=c))
