"""Typed adapter for the original-model conditional marginal operation."""
from .local_oracle import Index, LOCAL, GLOBAL, query

SIGNATURE=("conditional_marginal","model","singleton")
PARAMS={"root","pins","method","epsilon","stages","region_cap"}

def valid(p,num,integer):
    pins=p["pins"]
    return (integer(p["root"],0,65535) and isinstance(pins,list) and len(pins)<=65536 and
        all(type(a) is list and len(a)==2 and integer(a[0],0,65535) and type(a[1]) is int and a[1] in (-1,1) for a in pins)
        and len({a[0] for a in pins})==len(pins) and p["method"] in LOCAL+GLOBAL and
        num(p["epsilon"]) and 0<=p["epsilon"]<=1 and integer(p["stages"],1,16) and integer(p["region_cap"],1,512))

def execute(model,p,meter):
    params=dict(p);params["pins"]=dict(p["pins"])
    r=query(Index(model,meter),meter=meter,seconds=None,**params)
    return dict(kind="singleton_p_plus",sites=[p["root"]],pins=p["pins"],values=[r["value"]],
                intervals=[r["interval"]],meets_tolerance=r["certified"],basis="outward_conditional_marginal"),r
