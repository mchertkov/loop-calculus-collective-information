"""Data-only v4 programs on restartable states. Untrusted programs supply operations, never callables."""
from time import perf_counter
import math
import numpy as np
from .trajectory_state import State
from .workflow import Budget, digest
from .workflow_factors import Meter

# A proposal may carry a normalized reference across subsequent exact eliminations.
PARAMS={"ve":{"order","count"},"slice":{"order","count"},"gauge":set(),
        "reference":{"family","sweeps"},"finish":set(),"correct":set(),"is":{"draws","seed"},
        "gibbs":{"sweeps","seed"},"simplify":{"range"},"loop":{"cuts"},"rank":{"splits"},
        "saw":{"depth"},"ais":{"draws","levels","seed"},"kernel":{"family","sweeps","seed"},"screen":{"radius","iterations"}, "split":{"range","arity"}, "shear":{"choice"}, "residual":set(), "bp_point":{"sweeps"}, "split_rank":{"splits","full"}, "plan":set(),"guard_rank":{"ratio"}, "light_plan":set(),"size_finish":{"remaining_above"},"ve_until":{"entries"}, "route_rank":{"remaining_above","ratio","force"}, "feature_rank":{"feature","cut","le","splits"}}
PARAMS.update(
    query_switch={"feature","cut","below","above","epsilon"},
    grid_joint=set(),
    compact_query={"method","axis","mode","epsilon","splits"},
    cutset_query={"geometry"},
    factor_envelope={"method","axis"},
    bucket_envelope={"method","variable","rows"},
    query_certificate=set(),
    ve_site={"site"},
    observable={"scope","fit","method","iterations"},
    observable_chain={"scopes","fit","method","iterations"},
)
TERMINAL=set(PARAMS)-{"ve","slice","gauge","reference","split","residual","split_rank","plan","light_plan","guard_rank","ve_until","feature_rank","factor_envelope","bucket_envelope","ve_site"}
ORDERS={"fill","forward","backward","strip","column","degree"}


def integer(v,lo,hi):
    return type(v) is int and lo<=v<=hi


def validate(doc):
    if (type(doc) is not dict or set(doc)!={"version","query","steps"} or type(doc["version"]) is not int
            or doc["version"]!=4):
        raise ValueError("expected v4 trajectory")
    q,steps=doc["query"],doc["steps"]
    if (type(q) is not list or len(q)>2 or any(not integer(i,0,8191) for i in q) or len(set(q))!=len(q)
            or type(steps) is not list or not 1<=len(steps)<=24):
        raise ValueError("invalid protected query or trajectory length")
    reference=False
    for i,s in enumerate(steps):
        if type(s) is not dict or type(s.get("op")) is not str or s["op"] not in PARAMS:
            raise ValueError("unknown transition")
        op=s["op"]
        if set(s)!={"op"}|PARAMS[op] or ((i==len(steps)-1)!=(op in TERMINAL)):
            raise ValueError("transition signature or terminal placement")
        if op=="ve_site" and (not integer(s["site"],0,8191) or s["site"] in q):
            raise ValueError("invalid selected elimination site")
        if op in ("observable","observable_chain"):
            chain=op=="observable_chain"
            scopes=s["scopes"] if chain else [s["scope"]]
            methods=("uniform","coupling","joint","conditional")
            if not chain:methods+=("sector","complete","joint_fused","conditional_fused")
            if (not q or type(scopes) is not list or not 1<=len(scopes)<=24
                    or any(type(scope) is not list or any(not integer(v,0,8191) for v in scope)
                           or (scope or chain) and (len(scope)<3 or scope!=sorted(set(scope))) for scope in scopes)
                    or s["fit"] not in ("flat","row","mean","lp","svd","bp","fractional")
                    or s["method"] not in methods or not integer(s["iterations"],0,128)):
                raise ValueError("invalid observable residual instruction")
        if op=="query_switch":
            from .query_switch import ACTIONS,FEATURES
            if (not q or type(s["feature"]) is not str or s["feature"] not in FEATURES or
                    any(type(s[k]) is not str or s[k] not in ACTIONS for k in ("below","above")) or
                    type(s["cut"]) not in (int,float) or not math.isfinite(s["cut"]) or
                    type(s["epsilon"]) not in (int,float) or not 0<s["epsilon"]<.5):
                raise ValueError("invalid learned query switch")
        if op in ("compact_query","factor_envelope"):
            from .query_partitions import METHODS
            if (type(s["method"]) is not str or s["method"] not in ("svd","lp","mean","row","bp","fractional","rank2")
                    or type(s["axis"]) is not str or s["axis"] not in METHODS):
                raise ValueError("invalid factor envelope or axis selector")
        if op=="compact_query" and (not q or type(s["mode"]) is not str
                or s["mode"] not in ("fixed","derived","provisional","rollback","event")
                or not integer(s["splits"],1,3) or type(s["epsilon"]) not in (float,int) or not 0<s["epsilon"]<.5):
            raise ValueError("invalid compact query criterion or budget")
        if op=="bucket_envelope":
            rows=s["rows"]
            if (s["method"] not in ("row","mean","rank2") or not integer(s["variable"],0,8191)
                    or s["variable"] in q or type(rows) is not list or not rows
                    or any(not integer(v,0,8191) for v in rows) or len(set(rows))!=len(rows)):
                raise ValueError("invalid prospective bucket or row axes")
        if op=="query_certificate" and not q:
            raise ValueError("cell certification requires a protected observable")
        if op=="grid_joint" and (i or not q):
            raise ValueError("grid transfer requires an original marginal request")
        if op=="cutset_query" and (not q or type(s["geometry"]) is not bool):
            raise ValueError("cutset query needs a protected observable")
        if op in ("ve","slice") and not (type(s["order"]) is str and s["order"] in ORDERS and
                (integer(s["count"],0,8192) or type(s["count"]) is str and s["count"] in ("all","quarter","half"))):
            raise ValueError("invalid partial order")
        if op=="reference":
            if (reference or type(s["family"]) is not str or s["family"] not in ("bp","gbp","fractional","uniform")
                    or not integer(s["sweeps"],1,10)):
                raise ValueError("invalid proposal source")
            reference=True
        if op=="saw" and (i or not q or not integer(s["depth"],0,12)):
            raise ValueError("SAW requires the original pairwise model and a marginal")
        if op=="ais" and (q or not integer(s["draws"],2,8192) or not integer(s["levels"],2,64) or not integer(s["seed"],0,2**32-1)):
            raise ValueError("AIS requires a logZ request and valid bridge settings")
        if op=="kernel" and (not q or type(s["family"]) is not str or s["family"] not in ("cluster","independence_mh","block_gibbs")
                or (reference!=(s["family"]!="cluster")) or not integer(s["sweeps"],2,1024) or not integer(s["seed"],0,2**32-1)):
            raise ValueError("invalid target or proposal for transition")
        if op=="screen" and (not q or not integer(s["radius"],0,32) or not integer(s["iterations"],1,256)):
            raise ValueError("invalid local comparison")
        if op=="size_finish" and not integer(s["remaining_above"],0,8192):
            raise ValueError("invalid size switch")
        if op=="ve_until" and not integer(s["entries"],2,65536):
            raise ValueError("invalid prospective bucket ceiling")
        if op=="route_rank" and (not integer(s["remaining_above"],0,8192) or type(s["force"]) is not bool or type(s["ratio"]) not in (float,int) or not 1<=s["ratio"]<=2):
            raise ValueError("invalid routed residual criterion")
        if op=="feature_rank" and (type(s["feature"]) is not str or s["feature"] not in ("entries","log_range","higher","sv_ratio")
                or type(s["cut"]) not in (float,int) or not math.isfinite(s["cut"]) or type(s["le"]) is not bool
                or not integer(s["splits"],1,8)):
            raise ValueError("invalid profile criterion")
        if op=="guard_rank" and (type(s["ratio"]) not in (float,int) or not 1<=s["ratio"]<=2):
            raise ValueError("invalid outward acceptance threshold")
        if op=="split_rank" and (not integer(s["splits"],1,8) or type(s["full"]) is not bool):
            raise ValueError("invalid rank transform")
        if op=="shear" and (type(s["choice"]) is not str or s["choice"] not in ("identity","fixed","optimized")):
            raise ValueError("invalid signed shear")
        if op=="bp_point" and not integer(s["sweeps"],1,50):
            raise ValueError("invalid BP iteration count")
        if op=="split" and not integer(s["arity"],2,12):
            raise ValueError("invalid minimum factor arity")
        if (op in ("correct","is","residual","ais")) and not reference:
            raise ValueError("missing normalized reference")
        if op=="residual":
            reference=False
        if i==len(steps)-1 and reference and op not in ("correct","is","kernel","ais"):
            raise ValueError("unused normalized reference")
        if op in ("is","gibbs") and (not integer(s["seed"],0,2**32-1)
                or (op=="gibbs" and (not q or not integer(s["sweeps"],2,1024)))
                or (op=="is" and not integer(s["draws"],2,8192))):
            raise ValueError("invalid stochastic settings")
        if op in ("split","simplify") and (type(s["range"]) not in (float,int) or not 0<=s["range"]<=1):
            raise ValueError("invalid residual range")
        if op=="rank" and not integer(s["splits"],1,8) or op=="loop" and not integer(s["cuts"],1,4):
            raise ValueError("invalid residual budget")
    return doc


def order(state,method,positions=None):
    free=set(state.remaining)-set(state.query)
    if method=="fill":
        return list(state.minfill())
    if method=="degree":
        # Recompute on the current factors; this specific prefix uses static degrees.
        return sorted(free,key=lambda v:(len({k for f in state.factors if v in f.scope for k in f.scope}),v))
    if method in ("forward","backward"):
        return sorted(free,reverse=(method=="backward"))
    if positions is None or np.shape(positions)[1:]!=(2,):
        raise ValueError("spatial order requires two-dimensional positions")
    if max(state.remaining,default=-1)>=len(positions):
        from .query_routing import _positions
        positions=_positions(state,positions)
    positions=np.asarray(positions)
    axis=0 if method=="strip" else 1
    center=(np.mean(positions[list(state.query),axis]) if state.query
            else np.median(positions[:,axis]))
    return sorted(free,key=lambda v:(-abs(positions[v,axis]-center),positions[v,axis],positions[v,1-axis],v))


def prefix(state,step,positions):
    ids=order(state,step["order"],positions)
    n=step["count"]
    if isinstance(n,str):
        n={"all":len(ids),"quarter":len(ids)//4,"half":len(ids)//2}[n]
    return (state.eliminate if step["op"]=="ve" else state.eliminate_sliced)(ids[:n])


def saw_result(model,query,depth,budget):
    from .saw import marginal
    from fractions import Fraction
    from .saw_counting import _float_interval
    meter=Meter(budget); calls=[]
    def one(site,pins):
        r=marginal(model,site,meter,depth=depth,max_nodes=min(2500,budget.max_entries),
                   max_path_cells=budget.max_entries,pins=pins,tolerance=.003)
        calls.append({k:r[k] for k in ("nodes","width","stopped","path_cells")})
        l,h=map(Fraction,r["interval"])
        return [(1-h,1-l),(l,h)]
    rows=one(query[0],{})
    if len(query)==2:
        rows=[(l*cl,h*ch) for j,(l,h) in enumerate(rows)
              for cl,ch in one(query[1],{query[0]:2*j-1})]
    lo,hi=map(list,zip(*[_float_interval(l,h) for l,h in rows]))
    return dict(kind="marginal",lower=lo,upper=hi,work=meter.work,peak_entries=max(
        [meter.peak_entries]+[c["path_cells"] for c in calls]),basis="directed_conditional_saw",calls=calls)





def features(profile):
    sv=profile["singular_values"]
    return dict(entries=profile["largest_entries"],log_range=profile["log_range"],
                higher=profile["higher_order_l1"],sv_ratio=(sv[1]/sv[0] if len(sv)>1 else 0.))


def gate(s,ratio,force=False):
    from .trajectory_tensor import rank_split
    if not any(len(f.scope)>=3 for f in s.factors):
        return s._advance(s.factors,"rank_gate",dict(accepted=False,reason="no higher-order table"),len(s.factors),0)
    tested=rank_split(s,1)
    info=tested.events[-1]["detail"]
    value=info["worst_row_ratio"]
    accept=force or value<=ratio
    return s._advance(tested.factors if accept else s.factors,"rank_gate",
                      dict(accepted=accept,observed=value,ratio=ratio,forced=force,scope=info["scope"]),
                      tested.work-s.work+1,tested.peak_entries)


def until_bucket(s,threshold):
    """Greedy min-fill, using the same fill/degree/label tie break as order_minfill."""
    from itertools import combinations
    adj={v:set() for v in s.remaining}
    for f in s.factors:
        for v in f.scope:
            adj[v].update(set(f.scope)-{v})
    free=set(adj)-set(s.query)
    while free:
        charges=len(free)+sum(len(adj[v])*(len(adj[v])-1)//2 for v in free)
        s.check(charges)
        def key(v):
            return (sum(b not in adj[a] for a,b in combinations(adj[v],2)),len(adj[v]),v)
        v=min(free,key=key)
        cells=1<<(1+len(adj[v]))
        s=s._advance(s.factors,"bucket_decision",dict(variable=v,entries=cells,proceed=cells<=threshold),charges,0)
        if cells>threshold:break
        s=s.eliminate([v]); free.remove(v)
        neighbors=adj.pop(v)
        for a in neighbors:
            adj[a].discard(v);adj[a].update(neighbors-{a})
    return s

def plan_state(state,positions,*,try_fill_first=False):
    """Compare exact symbolic orders and apply sliced buckets only when dense allocation fails."""
    candidates=[]
    for name in (("fill","forward","backward","strip","column") if positions is not None else ("fill","forward","backward")):
        ids=order(state,name,positions)
        scopes=[set(f.scope) for f in state.factors]
        steps=[]; work=0; peak=state.peak_entries; scans=0
        for v in ids:
            scans+=len(scopes)
            bucket=[a for a in scopes if v in a]
            scope=set.union(*bucket)
            cells=1<<len(scope)
            sliced=cells>state.max_entries
            peak=max(peak,cells//2 if sliced else cells)
            work+=cells*(1+2*(len(bucket)-1))
            steps.append((v,sliced))
            scopes=[a for a in scopes if v not in a]+[scope-{v}]
        candidates.append((peak>state.max_entries,work,peak,name,steps,scans))
        if try_fill_first and name=="fill" and peak<=state.max_entries and work+state.work+scans<=state.max_work:
            break
    chosen=min(candidates)
    detail={"chosen":chosen[3],"plans":[dict(order=k,work=w,peak=p,scope_visits=n) for _,w,p,k,_,n in candidates]}
    s=state._advance(state.factors,"structural_planning",detail,sum(x[5] for x in candidates),0)
    return s,chosen[4]


def execute_plan(s,steps):
    for v,sliced in steps:
        s=(s.eliminate_sliced if sliced else s.eliminate)([v])
    return s

def planned(state,positions,*,try_fill_first=False):
    issued,steps=plan_state(state,positions,try_fill_first=try_fill_first)
    return execute_plan(issued,steps)


def bp_point(state,sweeps):
    """Float64 factor-graph Bethe beliefs; pairs require an actual covering factor."""
    from .factors import Factor
    from .hybrid.factors import Graph
    from .hybrid.inference import messages
    from scipy.special import softmax
    graph=Graph([Factor(f.scope,(np.log(f.lo)+np.log(f.hi))/2) for f in state.factors])
    meter=Meter(Budget(max_entries=state.max_entries,max_work=state.max_work-state.work))
    m=messages(graph,sweeps,meter)
    if state.query:
        k=next((k for k,f in enumerate(graph.factors) if set(state.query)<=set(f.vars)),None)
        if k is None:
            raise ValueError("BP marginal requires a covering belief")
        f=graph.factors[k]
        logs=f.logv.copy()
        for a,v in enumerate(f.vars):
            shape=[1]*len(f.vars);shape[a]=2
            cavity=np.array([0.,2*m["fields"][v]])-m["messages"][k][a]
            logs+=cavity.reshape(shape)
        belief=softmax(logs.ravel()).reshape(logs.shape)
        extra=tuple(i for i,v in enumerate(f.vars) if v not in state.query)
        belief=belief.sum(axis=extra)
        kept=[v for v in f.vars if v in state.query]
        estimate=belief.transpose([kept.index(v) for v in state.query]).ravel().tolist()
    else:
        estimate=m["logz"]
    return dict(kind="marginal" if state.query else "logz",query=list(state.query),
                estimate=estimate,lower=None,upper=None,work=state.work+meter.work,
                peak_entries=max(state.peak_entries,meter.peak_entries),basis="empirical_finite_bp_belief")

def execute(doc,model,budget=Budget(),*,evidence=None,checkpoint=None,inspect=False,observe=None):
    """Execute one validated program; the optional in-process observer belongs to the broker."""
    validate(doc)
    step_count=sum(len(s["scopes"]) if s["op"]=="observable_chain" else 1 for s in doc["steps"])
    if step_count>budget.max_steps or model.n>budget.max_spins:
        raise ValueError("resource ceiling")
    events=[]; s=None; ref=None; guide_cost=0; profile_cost=0; step=None
    wall=perf_counter()
    try:
        for step in doc["steps"]:
            op=step["op"]
            tick=perf_counter()
            nb=len(s.history) if s is not None else 0
            if op=="saw":
                if checkpoint is not None:
                    raise ValueError("original SAW cannot consume a checkpoint")
                result=saw_result(model,doc["query"],step["depth"],budget)
            else:
                if s is None:
                    init=dict(evidence=evidence,max_work=budget.max_work,max_entries=budget.max_entries)
                    if checkpoint is None:
                        s=State.start(model,doc["query"],**init)
                    elif isinstance(checkpoint,State):
                        # An authenticated in-process receipt still needs the recipient's original target.
                        original=State.start(model,doc["query"],**init)
                        if checkpoint.target!=original.target:
                            raise ValueError("checkpoint belongs to another model or boundary")
                        s=checkpoint
                    else:
                        s=State.from_dict(checkpoint,model,query=doc["query"],**init)
                    if tuple(doc["query"])!=s.query or s.max_work>budget.max_work or s.max_entries>budget.max_entries:
                        raise ValueError("incompatible checkpoint query or allowance")
                if op in ("ve","slice"):
                    s=prefix(s,step,model.positions)
                elif op=="gauge":
                    s=s.gauge()
                elif op=="ve_site":
                    s=s.eliminate_sliced([step["site"]])
                elif op in ("observable","observable_chain"):
                    from .observable_residual import certify
                    scopes=step["scopes"] if op=="observable_chain" else [step["scope"]]
                    result=certify(s,model.positions,scopes[0] or None,step["fit"],step["method"],
                                   step["iterations"],extra_scopes=scopes[1:])
                elif op=="factor_envelope":
                    from .query_envelope import split
                    from .query_partitions import choose_partition
                    s,rows,_=choose_partition(s,step["axis"],seed=119)
                    s=split(s,step["method"],partition=rows)
                elif op=="bucket_envelope":
                    from .query_envelope import pre_rank2,stream_split
                    if step["method"]=="rank2":
                        s=pre_rank2(s,step["variable"],step["rows"])
                    else:
                        s=stream_split(s,step["variable"],step["rows"],step["method"])
                elif op=="query_certificate":
                    from .query_envelope import query_certificate
                    result=query_certificate(s)
                elif op=="query_switch":
                    from .query_switch import apply
                    result=apply(s,model.positions,step)
                elif op=="compact_query":
                    from .query_routing import route
                    result=route(s,model.positions,**{k:v for k,v in step.items() if k!="op"})
                elif op=="grid_joint":
                    from .query_transfer import grid_joint
                    result=grid_joint(s,model.positions)
                elif op=="cutset_query":
                    from .query_routing import cutset_query
                    result=cutset_query(s,model.positions,step["geometry"])
                elif op=="reference":
                    from .trajectory_corrections import reference
                    ref=reference(s,step["family"],sweeps=step["sweeps"])
                    guide_cost=ref.work
                elif op=="residual":
                    from .trajectory_corrections import residual_state
                    s=residual_state(s,ref)
                    ref=None
                    guide_cost=0
                elif op=="ve_until":
                    s=until_bucket(s,step["entries"])
                elif op=="feature_rank":
                    from .trajectory_tensor import rank_split
                    prof=s.profile()
                    x=features(prof)[step["feature"]]
                    accept=(x<=step["cut"])==step["le"] and any(len(f.scope)>=3 for f in s.factors)
                    s=s._advance(s.factors,"measure_switch",dict(feature=step["feature"],value=x,accepted=accept),prof["profile_work"],0)
                    if accept:
                        s=rank_split(s,step["splits"])
                elif op=="size_finish":
                    if len(s.remaining)>step["remaining_above"]:
                        s=planned(s,model.positions)
                    result=s.finish()
                elif op=="route_rank":
                    if len(s.remaining)>step["remaining_above"]:
                        s=gate(s,step["ratio"],step["force"])
                        s=planned(s,model.positions)
                    result=s.finish()
                    result["switches"]=[t for t in s.events if t["op"] in ("rank_gate","structural_planning")]
                elif op in ("plan","light_plan"):
                    s=planned(s,model.positions,try_fill_first=op=="light_plan")
                elif op=="guard_rank":
                    from .trajectory_tensor import rank_split
                    if any(len(f.scope)>=3 for f in s.factors):
                        candidate=rank_split(s,1)
                        row=candidate.factors[-2]
                        ratio=float(np.max(np.nextafter(row.hi/row.lo,np.inf)))
                        accept=ratio<=step["ratio"]
                        s=s._advance(candidate.factors if accept else s.factors,"guard_rank",
                                     dict(ratio=ratio,accepted=accept),candidate.work-s.work+row.lo.size*2,candidate.peak_entries)
                    else:
                        s=s._advance(s.factors,"guard_rank",dict(accepted=False,reason="no higher-order factor"),len(s.factors),0)
                elif op=="split_rank":
                    from .trajectory_tensor import rank_split
                    s=rank_split(s,step["splits"],full_residual=step["full"])
                elif op=="split":
                    from .trajectory_corrections import split_state
                    s=split_state(s,step["range"],step["arity"])
                elif op=="shear":
                    from .trajectory_tensor import shear_then_contract
                    result=shear_then_contract(s,step["choice"])
                elif op=="bp_point":
                    result=bp_point(s, step["sweeps"])
                elif op=="finish":
                    result=s.finish()
                elif op in ("rank","loop"):
                    from .trajectory_tensor import loop_then_contract,rank_then_contract
                    result=(rank_then_contract(s,step["splits"]) if op=="rank" else loop_then_contract(s,step["cuts"]))
                else:
                    from . import trajectory_corrections as corr
                    if op=="ais":
                        result=corr.annealed(s,ref,step["draws"],step["levels"],step["seed"])
                    elif op=="kernel":
                        result=corr.transitions(s,step["family"],ref,sweeps=step["sweeps"],seed=step["seed"])
                    elif op=="screen":
                        result=corr.screened_finish(s,step["radius"],step["iterations"])
                    elif op=="is":
                        result=corr.importance(s,ref,draws=step["draws"],seed=step["seed"])
                    elif op=="correct":
                        result=corr.corrected(s,ref)
                    elif op=="simplify":
                        result=corr.simplify(s,max_log_range=step["range"])
                    else:
                        result=corr.gibbs(s,sweeps=step["sweeps"],seed=step["seed"])
            event=dict(step=step,seconds=perf_counter()-tick)
            if op not in TERMINAL:
                event["transitions"]=s.events[nb:]
                event.update(state_work=s.work,reference_work=guide_cost,remaining=len(s.remaining),kind=s.kind)
                if inspect:
                    t=perf_counter()
                    profile=s.profile()
                    event.update(profile=profile,profile_seconds=perf_counter()-t)
                    profile_cost+=profile["profile_work"]
                if observe:
                    observe(step,s,ref)
            else:
                event.update(work=result["work"],basis=result.get("basis"))
            events.append(event)
        return dict(status="ok",output=result,events=events,work_units=result["work"],profile_work=profile_cost,
                    peak_entries=result["peak_entries"],wall_s=perf_counter()-wall)
    except (ValueError,TypeError,ArithmeticError,TimeoutError) as err:
        # Some older numerical routines can stop inside a kernel. Preserve the known work lower bound.
        return dict(status="failed",error=str(err),error_type=type(err).__name__,failed_step=step,events=events,
                    work_units=max((s.work if s else 0)+guide_cost,getattr(err,"work",0)),profile_work=profile_cost,
                    work_accounting="completed work or last metered checkpoint; wall includes failed kernel",
                    peak_entries=max((s.peak_entries if s else 0),getattr(err,"peak_entries",0)),
                    requested_entries=getattr(err,"requested_entries",None),wall_s=perf_counter()-wall)
