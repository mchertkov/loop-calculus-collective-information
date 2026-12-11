import numpy as np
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
"""Conventional forward/backward MPS on the same exact regional weights.

The caller supplies region() from the registered exact local column elimination.
Forward/backward boundaries are independently compressed, with all vertical seams
read from ordinary two-row contractions. No differentiation through SVD.
"""
import numpy as np

SPINS=np.array([1.,-1.])
PORTS=(1-2*((np.arange(16)[:,None]>>np.arange(4))&1)).astype(float)

def regional_mass(H,V,h):
    """Forward-only physical column elimination for a four-port scalar tensor."""
    rows,cols=h.shape
    s=(1-2*((np.arange(1<<rows)[:,None]>>np.arange(rows))&1)).astype(float)
    onsite=s@h+(s[:,:-1]*s[:,1:])@V
    shifts=onsite.max(0);weights=np.exp(onsite-shifts)
    ports=[(0,cols//2),(rows-1,cols//2),(rows//2,0),(rows//2,cols-1)]
    f=np.ones((16,len(s)))
    for j in range(cols):
        if j:f=f@np.exp((s*H[:,j-1])@s.T)
        f*=weights[:,j]
        for index,(i,col) in enumerate(ports):
            if j==col:f*=PORTS[:,index,None]==s[:,i]
    z=f.sum(1);scale=z.max()
    return z/scale,float(shifts.sum()+np.log(scale))

def exact_coarse_mass(H,V,h,rows,cols):
    if max(len(rows)-1,len(cols)-1)>16:raise ValueError("exact coarse width limit")
    x,lx=np.array(1.),[]
    F=0.
    for i,(a,b) in enumerate(zip(rows,rows[1:])):
        for j,(c,d) in enumerate(zip(cols,cols[1:])):
            z,shift=regional_mass(H[a:b,c:d-1],V[a:b-1,c:d],h[a:b,c:d])
            edges=[]
            if i:edges.append((0,("v",i-1,j),None))
            if b<h.shape[0]:edges.append((1,("v",i,j),V[b-1,(c+d)//2]))
            if j:edges.append((2,("h",i,j-1),None))
            if d<h.shape[1]:edges.append((3,("h",i,j),H[(a+b)//2,d-1]))
            raw,labels=extended(z,edges)
            x,lx=contract(x,lx,raw.sum(0),labels)
            scale=x.max();x/=scale;F+=shift+np.log(scale)
    return float(F+np.log(x))

def sides(H,V,h,rows,cols,rnk,task):
    from coarse_mps import advance, einsum
    R,C=len(rows)-1,len(cols)-1
    raw=[]; F=0.; local=[]
    for i,(a,b) in enumerate(zip(rows,rows[1:])):
        row=[]; spots=[]
        for j,(c,d) in enumerate(zip(cols,cols[1:])):
            grid=H[a:b,c:d-1],V[a:b-1,c:d],h[a:b,c:d]
            if task=="F":z,offset=regional_mass(*grid)
            else:
                z,offset,means,horizontal,vertical=region(*grid)
                spots.append((means,horizontal,vertical))
            F+=offset
            ext=z
            for axis,active,coupling in [(0,i>0,None),(1,i<R-1,V[b-1,(c+d)//2] if i<R-1 else None),
                                       (2,j>0,None),(3,j<C-1,H[(a+b)//2,d-1] if j<C-1 else None)]:
                gate=(PORTS[:,axis,None]==SPINS) if coupling is None else np.exp(coupling*PORTS[:,axis,None]*SPINS)
                if not active: gate=np.ones((16,1))
                ext=ext[...,None]*gate.reshape((16,)+(1,)*axis+(-1,))
            row.append(ext)
        raw.append(row);local.append(spots)
    table=[[x.sum(0) for x in line] for line in raw]
    forward=[[np.ones((1,1,1)) for _ in range(C)]]
    for line in table:
        nxt,shift=advance(forward[-1],line,rnk);forward.append(nxt);F+=shift
    end=np.ones(1)
    for x in forward[-1]: end=end@x.sum(1)
    if end[0]<=0: raise ArithmeticError("nonpositive coarse mass")
    out={"F":float(F+np.log(end[0]))}
    if task=="F": return out
    back=[None]*(R+1);back[R]=[np.ones((1,1,1)) for _ in range(C)]
    for i in range(R-1,-1,-1):
        back[i]=advance(back[i+1],[x.transpose(1,0,2,3) for x in table[i]],rnk)[0]
    m=np.empty_like(h);qH=np.empty_like(H);qV=np.empty_like(V)
    def row_environments(A,B,line):
        l=[np.ones((1,1,1))];r=[None]*(C+1);r[-1]=np.ones((1,1,1))
        for j in range(C): l.append(einsum('abl,aui,bdj,udlr->ijr',l[-1],A[j],B[j],line[j]))
        for j in range(C-1,-1,-1): r[j]=einsum('ijr,aui,bdj,udlr->abl',r[j+1],A[j],B[j],line[j])
        den=float(l[-1].item())
        if den<=0: raise ArithmeticError("nonpositive regional environment")
        return l,r,den
    for i,(a,b) in enumerate(zip(rows,rows[1:])):
        A,B=forward[i],back[i+1];l,r,den=row_environments(A,B,table[i])
        right_states=None
        for j in range(C-1,-1,-1):
            c,d=cols[j:j+2];means,hori,vert=local[i][j]
            ext=raw[i][j]
            y=einsum('ijr,aui,bdj,kudlr->kabl',r[j+1],A[j],B[j],ext)
            p=y.reshape(16,-1)@l[j].ravel()/den
            m[a:b,c:d]=np.einsum('k,kij->ij',p,means)
            if task=="full":
                qH[a:b,c:d-1]=np.einsum('k,kij->ij',p,hori)
                qV[a:b-1,c:d]=np.einsum('k,kij->ij',p,vert)
                if right_states is not None:
                    left=einsum('abl,aui,bdj,kudlr->kijr',l[j],A[j],B[j],ext)
                    p2=left.reshape(16,-1)@right_states.reshape(16,-1).T/den
                    qH[a:b,d-1]=np.einsum('op,oi,pi->i',p2,means[:,:,-1],local[i][j+1][0][:,:,0])
            right_states=y
    out['m']=m
    if task!="full": return out
    for i in range(R-1):
        A,B=forward[i],back[i+2]
        fused=[]
        for t,s in zip(table[i],table[i+1]):
            x=einsum('umlr,mdpq->udlprq',t,s)
            fused.append(x.reshape(t.shape[0],s.shape[1],t.shape[2]*s.shape[2],t.shape[3]*s.shape[3]))
        l,r,den=row_environments(A,B,fused)
        for j,(c,d) in enumerate(zip(cols,cols[1:])):
            first,second=raw[i][j],raw[i+1][j]
            a,b=first.shape,second.shape
            outside=einsum('abl,aui,bdj,ijr->udlr',l[j],A[j],B[j],r[j+1]).reshape(a[1],b[2],a[3],b[3],a[4],b[4])
            p2=einsum('udlprq,kumlr,tmdpq->kt',outside,first,second)/den
            qV[rows[i+1]-1,c:d]=np.einsum('op,oj,pj->j',p2,local[i][j][0][:,-1,:],local[i+1][j][0][:,0,:])
    return dict(**out,qH=qH,qV=qV)

"""Vectorized regular-grid specialization of ACADI's positive single-loop GBP group updates."""
import numpy as np

def plaquette(H,V,h,sweeps=48):
    from scipy.special import logsumexp
    rows,cols=h.shape
    sites=np.arange(h.size).reshape(h.shape)
    parents=np.stack([sites[:-1,:-1],sites[:-1,1:],sites[1:,:-1],sites[1:,1:]],axis=-1).reshape(-1,4)
    spin=2*((np.arange(16)[:,None]>>np.arange(4))&1)-1
    edge0=np.concatenate([sites[:,:-1].ravel(),sites[:-1].ravel()])
    edge1=np.concatenate([sites[:,1:].ravel(),sites[1:].ravel()])
    index_h=np.arange(H.size).reshape(H.shape);index_v=H.size+np.arange(V.size).reshape(V.shape)
    sides=np.stack([index_h[:-1],index_h[1:],index_v[:,:-1],index_v[:,1:]],axis=-1).reshape(-1,4)
    ij=[(0,1),(2,3),(0,2),(1,3)]
    ebit=np.stack([((spin[:,i]+1)//2)*2+(spin[:,j]+1)//2 for i,j in ij])
    sbit=((spin+1)//2).T; pair=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    strength=np.r_[H.ravel(),V.ravel()]; fields=h.ravel()
    pair_energy=fields[edge0,None]*pair[:,0]+fields[edge1,None]*pair[:,1]+strength[:,None]*pair.prod(1)
    site_energy=fields[:,None]*np.array([-1,1])
    parent_energy=fields[parents]@spin.T + strength[sides]@np.stack([spin[:,i]*spin[:,j] for i,j in ij])
    edegree=np.bincount(sides.ravel(),minlength=len(strength));node_degree=np.bincount(parents.ravel(),minlength=h.size)
    ec=1-edegree;sc=1-node_degree
    np.add.at(sc,edge0,-ec);np.add.at(sc,edge1,-ec)
    groups=[(sides,ebit,ec,edegree,pair_energy),(parents,sbit,sc,node_degree,site_energy)]
    messages=[np.zeros((*idx.shape,pot.shape[1])) for idx,_,_,_,pot in groups]
    normalize=lambda a:a-logsumexp(a,axis=-1,keepdims=True)
    for it in range(sweeps+1):
        bp=parent_energy.copy()
        for msg,(_,bits,_,_,_) in zip(messages,groups):
            for d in range(4): bp+=msg[:,d][:,bits[d]]
        bp=normalize(bp); children=[]; delta=0.;new=[]
        for msg,(idx,bits,counts,degree,pot) in zip(messages,groups):
            logm=np.stack([np.stack([logsumexp(bp[:,bits[d]==k],axis=1) for k in range(pot.shape[1])],axis=-1) for d in range(4)],axis=1)
            cavity=logm-msg
            belief=counts[:,None]*pot
            np.add.at(belief,idx.ravel(),cavity.reshape(-1,pot.shape[1]))
            belief=normalize(belief/(counts+degree)[:,None]);children.append(belief)
            nxt=normalize(belief[idx]-cavity);old=normalize(msg)
            delta=max(delta,float(np.abs(np.exp(logm)-np.exp(belief[idx])).max()),float(np.abs(nxt-old).max()))
            new.append(.5*(old+nxt))
        if delta<1e-9 or it==sweeps: break
        messages=new
    F=float(np.sum(np.exp(bp)*(parent_energy-bp)))
    for b,(_,_,c,_,pot) in zip(children,groups):
        F+=float(np.sum(c[:,None]*np.exp(b)*(pot-b)))
    q=np.exp(children[0])@pair.prod(1); m=(np.exp(children[1])@np.array([-1,1])).reshape(h.shape)
    return F,m,q[:H.size].reshape(H.shape),q[H.size:].reshape(V.shape),dict(residual=delta,sweeps=it)

"""Frozen comparison adapter. Calls use identical original-grid outputs."""
import numpy as np

def bp_grid(H,V,h,maxiter=240):
    # Cavity contributions in U,D,L,R order to the receiving node.
    msg=np.zeros((4,*h.shape)); kh=np.tanh(H); kv=np.tanh(V)
    for i in range(maxiter):
        eff=h+msg.sum(0); new=np.zeros_like(msg)
        for a,b,j,k in [(0,1,kv,0),(2,3,kh,1)]:
            slices=([slice(None),slice(None)],[slice(None),slice(None)])
            slices[0][k]=slice(None,-1);slices[1][k]=slice(1,None)
            lo,hi=map(tuple,slices)
            new[a][hi]=np.arctanh(np.clip(j*np.tanh(eff[lo]-msg[b][lo]),-1+1e-14,1-1e-14))
            new[b][lo]=np.arctanh(np.clip(j*np.tanh(eff[hi]-msg[a][hi]),-1+1e-14,1-1e-14))
        gap=np.max(np.abs(new-msg));msg=.5*(msg+new)
        if gap<1e-10: break
    eff=h+msg.sum(0);m=np.tanh(eff)
    qs=[]
    for cv,ch,k in [(eff[:,:-1]-msg[3,:,:-1],eff[:,1:]-msg[2,:,1:],H),
                    (eff[:-1]-msg[1,:-1],eff[1:]-msg[0,1:],V)]:
        prod=np.tanh(cv)*np.tanh(ch)
        qs.append((np.tanh(k)+prod)/(1+np.tanh(k)*prod))
    # Local Z_i includes a factor cosh(J)*(1+tanhJ*...), in normalized-message
    # convention. Subtract edge overlap correction at the BP fixed point.
    F=float(np.sum(np.logaddexp(eff,-eff)-np.log(np.cosh(msg)).sum(0)))
    for cv,ch,k in [(eff[:,:-1]-msg[3,:,:-1],eff[:,1:]-msg[2,:,1:],H),
                    (eff[:-1]-msg[1,:-1],eff[1:]-msg[0,1:],V)]:
        F+=float(np.sum(np.log(np.cosh(k))-np.log1p(np.tanh(k)*np.tanh(cv)*np.tanh(ch))))
    return F,m,*qs

def solve(H,V,h,task,policy):
    method=policy["method"];rank=policy.get("rank",8);axis=policy.get("axis",0)
    if task=="Cv":
        v=np.asarray(policy["v"]); step=1e-5
        hi=solve(H,V,h+step*v,"Fm",policy)["m"];lo=solve(H,V,h-step*v,"Fm",policy)["m"]
        return dict(Cv=(hi-lo)/(2*step))
    if method in ("mps","sequential"):
        if task=="F":
            from mps_stress import mps
            if axis: H,V,h=V.T,H.T,h.T
            return dict(F=mps(H,V,h,rank,method=="mps"))
        if task=="Fm" and method=="mps":
            from port_screen import mps_mag
            z,m=mps_mag(H,V,h,rank,axis);return dict(F=z,m=m)
        from screen import mps_obs
        z,m,u,v=mps_obs(H,V,h,rank,axis,whole=method=="mps")
    elif method=="gbp":
        z,m,u,v,diag=plaquette(H,V,h,policy.get("sweeps",48))
        result=dict(F=z,gbp_residual=diag["residual"],gbp_sweeps=diag["sweeps"])
        if task!="F":result["m"]=m
        if task=="full":result.update(qH=u,qV=v)
        return result
    elif method=="bp": z,m,u,v=bp_grid(H,V,h)
    elif method=="rect":
        from tiles import rectangle
        z,m,u,v=rectangle(H,V,h,policy.get("block",2),policy.get("k",2))
    elif method=="transfer":
        if min(h.shape)>18: raise ValueError("physical width exceeds reference cap")
        if task=="F":
            from strip_window_control import logz
            return dict(F=logz(H,V,h))
        from functional import transfer
        z,m,u,v=transfer(H,V,h)
    elif method in ("coarse_mps","coarse_rect","two_level","exact_coarse"):
        rows=policy.get("row_cuts");cols=policy.get("col_cuts")
        if rows is None:
            rows=[0]+[i+1 for i in range(h.shape[0]-1) if np.max(np.abs(V[i]))<1.3]+[h.shape[0]]
            cols=[0]+[j+1 for j in range(h.shape[1]-1) if np.max(np.abs(H[:,j]))<1.3]+[h.shape[1]]
        if any(s<3 or s>5 for s in np.r_[np.diff(rows),np.diff(cols)]): raise ValueError("no eligible islands")
        regular=all(d==4 for d in np.r_[np.diff(rows),np.diff(cols)])
        H0,V0=H.copy(),V.copy()
        for i in rows[1:-1]:
            for c,d in zip(cols,cols[1:]):
                V0[i-1,c:d]=0;V0[i-1,(c+d)//2]=V[i-1,(c+d)//2]
        for j in cols[1:-1]:
            for a,b in zip(rows,rows[1:]):
                H0[a:b,j-1]=0;H0[(a+b)//2,j-1]=H[(a+b)//2,j-1]
        if method!="two_level" and (np.any(H0!=H) or np.any(V0!=V)): raise ValueError("multiple seam interactions")
        if method=="exact_coarse":
            if max(len(rows)-1,len(cols)-1)>16:raise ValueError("exact coarse width limit")
            if task=="F":return dict(F=exact_coarse_mass(H,V,h,rows,cols))
            if regular and task=="Fm":
                from ports import coarse
                z,m=coarse(H,V,h,4,len(rows)-1)
                return dict(F=z,m=m)
            z,m,qH=oriented(H,V,h,rows,cols)
            if task=="Fm":return dict(F=z,m=m)
            qV=oriented(V.T,H.T,h.T,cols,rows)[2].T
            return dict(F=z,m=m,qH=qH,qV=qV)
        if method=="coarse_mps":
            if regular and task=="Fm":
                from coarse_mps import coarse_mps
                z,m=coarse_mps(H,V,h,4,rank);return dict(F=z,m=m)
            return sides(H,V,h,rows,cols,rank,task)
        if not regular: raise ValueError("regular 4x4 ports required")
        from ports import coarse
        if task=="full": raise ValueError("inherited functional supplies only F and physical site means")
        k=min(len(rows)-1,policy.get("k",7))
        z,m=coarse(H0,V0,h,4,k)
        if method=="two_level":
            from tiles import rectangle
            za,ma,*_=rectangle(H,V,h,4,2);zb,mb=coarse(H0,V0,h,4,min(2,len(rows)-1))
            z+=za-zb;m+=ma-mb
    else: raise ValueError("unknown baseline")
    if task=="F":return dict(F=z)
    if task=="Fm":return dict(F=z,m=m)
    return dict(F=z,m=m,qH=u,qV=v)
