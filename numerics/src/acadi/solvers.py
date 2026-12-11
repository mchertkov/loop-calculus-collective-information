"""Exact conditional cutset inference, structural bounds, BP, and small-system oracle."""
from dataclasses import dataclass
import itertools, hashlib, json, time
import numpy as np
from scipy.special import logsumexp,expit
from .rowtransfer import GridTransfer
from .factors import Factor,log_partition,marginal,sample as sample_factors

@dataclass
class InferenceResult:
    method: str
    logz: float
    means: np.ndarray | None
    elapsed: float
    status: str
    details: dict

class ModularExact:
    """Caching exact conditional per-block transfer results across interface changes."""
    def __init__(self):
        self.cache={};self.block_evaluations=0;self.cache_hits=0
    def _key(self,side,b,edges,fields,ports):
        return hashlib.sha256(json.dumps({'side':side,'b':b,'edges':edges,'fields':fields.tolist(),'ports':ports},sort_keys=True).encode()).hexdigest()
    def cache_coverage(self,model):
        """Fraction of block tables reusable for THIS model; never reuse by graph shape alone."""
        if model.block_id is None or model.side is None or model.interface is None:
            return 0,0
        L=model.side;P=[set() for _ in range(4)]
        for i,j,_ in model.interface:
            P[int(model.block_id[i])].add(i);P[int(model.block_id[j])].add(j)
        found=0
        for b in range(4):
            a=b*L*L;end=a+L*L
            ports=tuple(sorted(P[b]))
            edges=sorted((int(i),int(j),float(v)) for i,j,v in model.edges if a<=i<end and a<=j<end)
            key=self._key(L,b,edges,model.fields[a:end],ports)
            found+=int(key in self.cache)
        return found,4

    def compile(self,model):
        if model.block_id is None or model.side is None or model.interface is None:
            raise ValueError('Requires 2x2 modular model')
        L=model.side;P=[set() for _ in range(4)]
        for i,j,_ in model.interface:
            P[int(model.block_id[i])].add(i);P[int(model.block_id[j])].add(j)
        factors=[];blocks=[]
        for b in range(4):
            a=b*L*L; ends=a+L*L
            ports=tuple(sorted(P[b]))
            edges=sorted((int(i),int(j),float(v)) for i,j,v in model.edges if a<=i<ends and a<=j<ends)
            key=self._key(L,b,edges,model.fields[a:ends],ports)
            if key in self.cache:
                self.cache_hits+=1
                row,records,vals= self.cache[key]
            else:
                row=GridTransfer(L,edges,model.fields[a:ends],a)
                vals=np.zeros((2,)*len(ports));records={}
                for binary in itertools.product((-1,1),repeat=len(ports)):
                    fixed=dict(zip(ports,binary))
                    result=row.compute(fixed)
                    vals[tuple((s+1)//2 for s in binary)]=result.logz
                    records[binary]=result
                    self.block_evaluations+=1
                self.cache[key]=(row,records,vals)
            factors.append(Factor(ports,vals))
            blocks.append((ports,row,records))
        for i,j,v in model.interface:
            st=np.array([-1,1]);factors.append(Factor((i,j),v*st[:,None]*st[None,:]))
        return factors,blocks
    def solve(self,model,compute_means=True,nsamples=0,seed=37):
        t=time.perf_counter();before=self.block_evaluations; hits=self.cache_hits
        factors,blocks=self.compile(model)
        logz=log_partition(factors)
        means=None
        if compute_means:
            means=np.zeros(model.n)
            L=model.side
            for b,(ports,row,records) in enumerate(blocks):
                probs=marginal(factors,ports).reshape(-1)
                for prob,binary in zip(probs,itertools.product((-1,1),repeat=len(ports))):
                    means[b*L*L:(b+1)*L*L]+=prob*records[binary].means
        examples=[]
        if nsamples:
            rng=np.random.default_rng(seed)
            portsamples=sample_factors(factors,rng,nsamples)
            for assignment in portsamples:
                s=np.empty(model.n,int)
                for b,(ports,row,records) in enumerate(blocks):
                    st=tuple(assignment[v] for v in ports)
                    s[b*model.side**2:(b+1)*model.side**2]=row.sample(records[st],rng)
                examples.append(s.tolist())
        return InferenceResult('cutset-transfer-exact',logz,means,time.perf_counter()-t,
             'algorithmically_exact_float64',{'cached_blocks':self.cache_hits-hits,
             'new_conditional_tables':self.block_evaluations-before,'boundary_variables':len(set(v for f in factors for v in f.vars)),
             'samples':examples})
    def structural_logz_bound(self,model):
        """Rigorous real-arithmetic bound from |sum_interface J_ij s_i s_j| <= sum |J_ij|."""
        L=model.side
        base=0.
        for b in range(4):
            a=b*L*L;end=a+L*L
            edges=[(i,j,v) for i,j,v in model.edges if a<=i<end and a<=j<end]
            row=GridTransfer(L,edges,model.fields[a:end],a)
            base+=row.compute().logz
        delta=sum(abs(v) for _,_,v in model.interface)
        return base-delta,base+delta

def enumerate_exact(model,max_n=20):
    if model.n>max_n:raise ValueError('oracle limit')
    st=time.perf_counter();n=model.n;ids=np.arange(2**n,dtype=np.int64)
    states=(2*((ids[:,None]>>np.arange(n))&1)-1).astype(float)
    logw=model.energy_logweight(states)
    z=float(logsumexp(logw))
    means=np.exp(logw-z) @ states
    return InferenceResult('exact-enumeration',z,means,time.perf_counter()-st,'algorithmically_exact_float64',{'states':2**n})

def bp(model,maxiter=500,tol=1e-9,damping=.5):
    st=time.perf_counter();nb=model.neighbors();ed=model.edges;n=model.n
    directed={(i,j):0. for i,j,_ in ed}
    directed.update({(j,i):0. for i,j,_ in ed})
    couplings={(i,j):v for i,j,v in ed}
    couplings.update({(j,i):v for i,j,v in ed})
    last=np.inf
    for iteration in range(maxiter):
        new={};err=0.
        for (i,j),u in directed.items():
            H=model.fields[i]+sum(directed[(k,i)] for k,_ in nb[i] if k!=j)
            val=float(np.arctanh(np.clip(np.tanh(couplings[(i,j)])*np.tanh(H),-.999999999999,.999999999999)))
            val=(1-damping)*u+damping*val
            new[(i,j)]=val;err=max(err,abs(val-u))
        directed=new;last=err
        if err<tol:break
    means=np.array([np.tanh(model.fields[i]+sum(directed[(k,i)] for k,_ in nb[i])) for i in range(n)])
    # Bethe logZ from energy + Bethe entropy; correct on trees.
    eps=1e-300
    phi=np.zeros(n);H1=np.zeros(n)
    for i in range(n):
        p=np.array([(1-means[i])/2,(1+means[i])/2]);H1[i]=-np.sum(p*np.log(np.maximum(p,eps)))
    edge_entropy=0.;edge_energy=0.
    for i,j,v in ed:
        hi=model.fields[i]+sum(directed[(k,i)] for k,_ in nb[i] if k!=j)
        hj=model.fields[j]+sum(directed[(k,j)] for k,_ in nb[j] if k!=i)
        ss=np.array([-1,1])
        logp=v*ss[:,None]*ss[None,:]+hi*ss[:,None]+hj*ss[None,:]
        logp-=logsumexp(logp)
        p=np.exp(logp)
        edge_entropy-=np.sum(p*np.log(np.maximum(p,eps)))
        edge_energy+=v*np.sum(p*ss[:,None]*ss[None,:])
    logz=float(edge_energy+model.fields@means+edge_entropy+sum((1-len(nb[i]))*H1[i] for i in range(n)))
    return InferenceResult('loopy-BP',logz,means,time.perf_counter()-st,
         'empirical_uncertified',{'converged':last<tol,'iterations':iteration+1,'max_message_change':last})

def special_case_checks(model):
    """Proven structural identities; no claim of general planar Pfaffian implementation."""
    from scipy.sparse.csgraph import connected_components
    import networkx as nx
    G=nx.Graph();G.add_nodes_from(range(model.n));G.add_weighted_edges_from(model.edges)
    tree=nx.is_forest(G)
    planar=nx.check_planarity(G)[0]
    zerofield=bool(np.allclose(model.fields,0,atol=0))
    ferro=bool(all(v>=0 for _,_,v in model.edges))
    info={'tree':tree,'planar':planar,'zero_field':zerofield,'ferromagnet':ferro,
          'zero_field_spin_flip_implies_zero_singleton_means':zerofield,
          'ferro_zero_field_ground_state_certifiable':ferro and zerofield,
          'planar_zero_field_exact_pfaffian_adapter':'not_implemented'}
    if ferro and zerofield:
        energy=sum(v for _,_,v in model.edges)
        info['ground_state_logweight']=float(energy)
        info['ground_state_representatives']=['all_plus','all_minus']
    return info

def generic_variable_elimination(model):
    """Independent factor-graph logZ calculation, no modular/block assumption.
    Min-fill ordering, potentially exponential memory on difficult graphs.
    """
    st=time.perf_counter()
    spin=np.array([-1.,1.]);factors=[]
    for i,h in enumerate(model.fields):factors.append(Factor((i,),h*spin))
    for i,j,v in model.edges:factors.append(Factor((i,j),v*spin[:,None]*spin[None,:]))
    z=log_partition(factors)
    return InferenceResult('generic-factor-VE',z,None,time.perf_counter()-st,'algorithmically_exact_float64',{'variables':model.n})
