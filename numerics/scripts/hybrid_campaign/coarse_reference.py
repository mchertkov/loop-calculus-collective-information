"""Independent positive transfer reference for rectangular sparse-port islands.

Sum over physical regional port assignments. A forward/backward sweep gives all
neighboring two-region port laws along one traversal. Rotate to get the others.
The implementation uses dense local column transfer, not the discovery solver.
"""
from cases import np

BITS=(1-2*((np.arange(16)[:,None]>>np.arange(4))&1)).astype(float)

def region(H,V,h,flipped=False):
    rows,cols=h.shape
    s=(1-2*((np.arange(1<<rows)[:,None]>>np.arange(rows))&1)).astype(float)
    u=s[:,:-1]*s[:,1:]
    onsite=s@h+u@V
    weight=np.exp(onsite-onsite.max(0))
    masks=np.ones((16,len(s),cols))
    cy=cols-1-cols//2 if flipped else cols//2
    cx=rows-1-rows//2 if flipped else rows//2
    ports=[(0,cy),(rows-1,cy),(cx,0),(cx,cols-1)]
    for axis,(i,j) in enumerate(ports):
        masks[:,:,j]*=s[:,i]==BITS[:,axis,None]
    masks*=weight[None]
    transitions=[np.exp((s*H[:,j])@s.T) for j in range(cols-1)]
    f=[masks[:,:,0]]; b=[None]*cols;b[-1]=np.ones_like(f[0])
    for j,t in enumerate(transitions): f.append((f[-1]@t)*masks[:,:,j+1])
    for j in range(cols-2,-1,-1): b[j]=(b[j+1]*masks[:,:,j+1])@transitions[j].T
    z=f[-1].sum(1)
    p=np.stack([x*y/z[:,None] for x,y in zip(f,b)],axis=1)
    mean=(p@s).transpose(0,2,1); vert=(p@u).transpose(0,2,1)
    horiz=np.empty((16,rows,cols-1))
    for j,t in enumerate(transitions):
        joint=f[j][:,:,None]*t[None,:,:]*(b[j+1]*masks[:,:,j+1])[:,None,:]/z[:,None,None]
        horiz[:,:,j]=np.einsum('kxy,xi,yi->ki',joint,s,s,optimize=True)
    logz=np.log(z)+onsite.max(0).sum()
    return np.exp(logz-logz.max()),float(logz.max()),mean,horiz,vert

def contract(x,lx,y,ly):
    shared=[k for k in lx if k in ly]
    result=np.tensordot(x,y,axes=([lx.index(k) for k in shared],[ly.index(k) for k in shared]))
    return result,[k for k in lx if k not in shared]+[k for k in ly if k not in shared]

def extended(z,edges):
    # Incoming legs use physical upper/left port labels. The adjoining lower/right
    # kernels are owned exactly once by this node.
    out=z.copy();labels=[]
    for axis,name,coupling in edges:
        spin=np.array([1.,-1.])
        gate=BITS[:,axis,None]==spin if coupling is None else np.exp(coupling*BITS[:,axis,None]*spin)
        out=out[...,None]*gate.reshape((16,)+(1,)*(out.ndim-1)+(2,))
        labels.append(name)
    return out,labels

def law(environment, nodes):
    x,lx=environment; arrays=[x,lx]
    for i,(a,la) in enumerate(nodes):
        arrays.extend([a,[-i-1,*la]])
    want=[-i-1 for i in range(len(nodes))]
    ids={v:i for i,v in enumerate(dict.fromkeys(k for j in range(1,len(arrays),2) for k in arrays[j]))}
    for j in range(1,len(arrays),2): arrays[j]=[ids[k] for k in arrays[j]]
    out=np.einsum(*arrays,[ids[k] for k in want],optimize=True)
    return out/out.sum()

def oriented(H,V,h,row_cuts,col_cuts,flipped=False):
    if max(len(row_cuts)-1,len(col_cuts)-1)>16: raise ValueError("exact coarse reference width limit")
    R=len(row_cuts)-1; C=len(col_cuts)-1
    regions=[];nodes=[]; factors=[];offset=0.
    prefix=[(np.array(1.),[])]; scales=[]
    for i,(r,s) in enumerate(zip(row_cuts,row_cuts[1:])):
        for j,(c,d) in enumerate(zip(col_cuts,col_cuts[1:])):
            loc=region(H[r:s,c:d-1],V[r:s-1,c:d],h[r:s,c:d],flipped);z,off,*_=loc;offset+=off
            regions.append(loc)
            edge=[]
            if i: edge.append((0,("v",i-1,j),None))
            if i+1<R: edge.append((1,("v",i,j),V[s-1,(c+d-int(flipped))//2]))
            if j: edge.append((2,("h",i,j-1),None))
            if j+1<C: edge.append((3,("h",i,j),H[(r+s-int(flipped))//2,d-1]))
            node,labels=extended(z,edge); nodes.append((node,labels))
            factor=node.sum(0);factors.append((factor,labels))
            x,lx=contract(*prefix[-1],factor,labels)
            scale=x.max();prefix.append((x/scale,lx));scales.append(np.log(scale))
    F=float(offset+sum(scales)+np.log(prefix[-1][0]))
    mean=np.empty_like(h); horizontal=np.empty_like(H); vertical=np.empty_like(V)
    b=(np.array(1.),[]); later=None
    for pos in reversed(range(len(regions))):
        i,j=divmod(pos,C);r,s=row_cuts[i:i+2];c,d=col_cuts[j:j+2]
        outside=contract(*prefix[pos],*b); prob=law(outside,[nodes[pos]])
        _,_,m,u,v=regions[pos]
        mean[r:s,c:d]=np.einsum('k,kij->ij',prob,m)
        horizontal[r:s,c:d-1]=np.einsum('k,kij->ij',prob,u)
        vertical[r:s-1,c:d]=np.einsum('k,kij->ij',prob,v)
        if j+1<C:
            joint=law(contract(*prefix[pos],*later),nodes[pos:pos+2])
            horizontal[r:s,d-1]=np.einsum('ab,ai,bi->i',joint,m[:,:,-1],regions[pos+1][2][:,:,0],optimize=True)
        later=b
        x,lx=contract(*b,*factors[pos]); b=(x/x.max(),lx)
        prefix.pop()
    return F,mean,horizontal

def solve_sparse(arrays,row_cuts,col_cuts):
    H,V,h,_=arrays
    for r in row_cuts[1:-1]:
        crossing=V[r-1].copy()
        for c,d in zip(col_cuts,col_cuts[1:]): crossing[(c+d)//2]=0
        if np.any(crossing): raise ValueError("extra vertical seam")
    for c in col_cuts[1:-1]:
        crossing=H[:,c-1].copy()
        for r,s in zip(row_cuts,row_cuts[1:]): crossing[(r+s)//2]=0
        if np.any(crossing): raise ValueError("extra horizontal seam")
    F,m,qH=oriented(H,V,h,row_cuts,col_cuts)
    Ft,mt,v=oriented(V.T,H.T,h.T,col_cuts,row_cuts)
    gaps=dict(F=abs(F-Ft),m=float(np.max(np.abs(m-mt.T))))
    if gaps["F"]>1e-8 or gaps["m"]>1e-9: raise ValueError(f"orientation mismatch {gaps}")
    return dict(F=F,m=m,qH=qH,qV=v.T),gaps
