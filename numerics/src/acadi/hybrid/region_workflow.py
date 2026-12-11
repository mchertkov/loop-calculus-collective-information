"""Region selection, GBP and a normalized correction proposal."""
from ..workflow import digest
from ..landscape_policy import POLICIES, execute_policy
from ..cutset import cutset_logz, valid_params as valid_cutset
from ..landscape_regions import METHODS, RegionalState, contract_region, finish
from . import regions

SIGNATURES=[("select_regions","graph","region_graph"),("gbp","region_graph","region_beliefs"),
            ("kikuchi","region_beliefs","logz"),("region_reference","region_beliefs","reference"),
            ("certified_cutset","model","logz"),("weak_edge_cutset","model","logz"),("regional_start","model","regional_state"),
            ("regional_contract","regional_state","regional_state"),("regional_finish","regional_state","logz")]
KEYS={"certified_cutset":{"heuristic","resolution","epsilon","max_sectors"},"select_regions":{"parents"},"gbp":{"sweeps","tolerance","damping","outer"},
      "weak_edge_cutset":{"policy","epsilon"},"regional_contract":{"interior","method"},
      "regional_finish":{"epsilon"}}


def valid(op,p,num,integer):
    if op=="certified_cutset":return valid_cutset(p,num,integer)
    if op=="regional_contract":
        a=p["interior"]
        return (type(a) is list and 0<len(a)<=64 and all(integer(v,0,511) for v in a)
                and len(set(a))==len(a) and p["method"] in METHODS)
    if op=="regional_finish":return num(p["epsilon"]) and 0<p["epsilon"]<=1
    if op=="weak_edge_cutset":
        return p["policy"] in POLICIES and num(p["epsilon"]) and 0<p["epsilon"]<=1
    if op=="select_regions":
        x=p["parents"]
        return ((isinstance(x,str) and x in ("edges","cycles","plaquettes","active","large")) or
                (type(x)==list and 1<=len(x)<=256 and all(type(r)==list and 1<=len(r)<=12 and
                 all(integer(v,0,511) for v in r) and len(r)==len(set(r)) for r in x)))
    if op=="gbp":
        return (integer(p["sweeps"],0,500) and num(p["tolerance"]) and 0<=p["tolerance"]<=1 and
                num(p["damping"]) and 0<=p["damping"]<1 and integer(p["outer"],0,100))
    return True


def execute(op,a,p,meter,model,state,pending):
    if op=="certified_cutset":return cutset_logz(model,meter,**p)
    if op=="regional_start":return RegionalState.start(model,meter),{}
    if op=="regional_contract":return contract_region(a,p["interior"],p["method"],meter)
    if op=="regional_finish":return finish(a,meter,p["epsilon"]),{}
    if op=="weak_edge_cutset":
        return execute_policy(model,meter,p["policy"],p["epsilon"])
    if op=="select_regions":
        meter.charge(len(a.factors)+len(a.nodes)**2)
        parents=regions.parents_for(a,p["parents"],model.positions)
        return (a,parents),{"parents":parents}
    graph,data=a
    if op=="gbp":
        key=digest(["gbp-v1",data])
        init=state.messages.get(key) if state.warm_messages else None
        out=regions.solve(graph,data,p["sweeps"],p["tolerance"],p["damping"],meter,p["outer"],init)
        if state.warm_messages:pending[key]=out.messages
        return (graph,out),{**out.metrics,"warm":init is not None}
    if op=="kikuchi":
        return {"logz":data.logz,"basis":"kikuchi_variational_float64"},{}
    return (graph,regions.proposal(graph,data)),{"family":"region singleton product"}
