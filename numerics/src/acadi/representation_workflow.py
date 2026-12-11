"""Typed Pilot 3C sector calculus for the existing v3 workflow executor."""
from time import perf_counter
from .regional_evidence import combine_sector_rows, extract, sectors
from .workflow_factors import BudgetExceeded

SIGNATURES = [
    ("certify_region_table","model","certified_region_factor"),
    ("finish_region_partition","model certified_region_factor","logz"),
    ("fixed_region","model","boundary_conditioned_region"),
    ("clamp_region","boundary_conditioned_region","sector_pair"),
    ("paired_marginal","model","singleton"),
    ("jh_marginal","model","singleton"),
    ("clamp_sectors","model","sector_pair"),
    ("negative_sector","sector_pair","positive_sector"),
    ("positive_sector","sector_pair","positive_sector"),
    ("evaluate_sector","positive_sector","certified_mass"),
    ("marginal_from_sectors","certified_mass certified_mass","singleton"),
]
KEYS = {"certify_region_table":{"sites","representation","effort"}, "fixed_region":{"sites","boundary"}, "clamp_region":{"root"},
        "paired_marginal":{"root","inner"}, "jh_marginal":{"root","leaves","lp"}, "clamp_sectors":{"root"},"evaluate_sector":{"representation","effort"}}
REPRESENTATIONS = ("ve","loop","finite_gauge","fourier","fractional","gbp","signed_wire")


def valid(op,p,integer):
    if op=="certify_region_table":
        sites=p["sites"]
        return (type(sites) is list and 1<=len(sites)<=16 and all(integer(v,0,65535) for v in sites)
                and len(set(sites))==len(sites) and p["representation"] in REPRESENTATIONS
                and integer(p["effort"],0,4))
    if op=="fixed_region":
        sites, edges=p["sites"],p["boundary"]
        return (type(sites) is list and 2<=len(sites)<=17
                and all(integer(v,0,65535) for v in sites) and len(set(sites))==len(sites)
                and type(edges) is list and len(edges)<=2048 and
                all(type(v) is list and len(v)==2 and integer(v[0],0,65535) and
                    type(v[1]) is int and v[1] in (-1,1) for v in edges)
                and len({v[0] for v in edges})==len(edges))
    if op in ("paired_marginal","jh_marginal"):
        return integer(p["root"],0,65535) and (integer(p["inner"],1,12) if op=="paired_marginal"
               else integer(p["leaves"],1,256) and type(p["lp"]) is bool)
    if op in ("clamp_sectors","clamp_region"):
        return integer(p["root"],0,65535)
    if op=="evaluate_sector":
        return p["representation"] in REPRESENTATIONS and integer(p["effort"],0,4)
    return True


def mass(model,method,effort,work_cap=5_000_000,cell_cap=65536, **options):
    """One partition producer. Trust its outward proof, retain the physical log offset separately."""
    from .landscape_increments import _contexts
    from .hybrid.verified import _eliminated_factors, _table_product
    from .workflow_factors import Meter,Scope
    from .workflow import Budget
    from .factors import order_minfill
    if not 1<=model.n<=16 or work_cap<=0 or cell_cap<=0:
        raise BudgetExceeded("positive bounded 1–16-spin sector required")
    start=perf_counter()
    if method=="ve":
        m=Meter(Budget(max_work=work_cap,max_entries=cell_cap))
        scopes=[Scope((i,)) for i in range(model.n)]+[Scope((u,v)) for u,v,_ in model.edges]
        m.charge((model.n+len(model.edges))**2)
        order=order_minfill(scopes)
        lo,hi=_contexts()
        z=_table_product(_eliminated_factors(model,order,m,lo,hi),m,lo,hi).values[()]
        row=dict(z_interval=list(map(str,z)),work=m.work,peak_cells=m.peak_entries,order=order,status="complete")
    elif method in ("loop","finite_gauge","fourier"):
        from .loop_calculus import loop_partition
        gauge={"loop":"fixed_bp","finite_gauge":"partial_bp","fourier":"zero"}[method]
        gauge=options.get("gauge",gauge)
        sweeps=options.get("sweeps", (24,48,64,80,96)[effort] if method=="loop" else effort)
        terms=options.get("terms",(1,16,128,1024,8192)[effort])
        # Bound allocation and subset count before entering the finite kernel.
        terms=min(terms,max(1,work_cap//64))
        edge_count=len(model.edges)
        if max(4,2*edge_count+model.n)>cell_cap:
            raise BudgetExceeded("gauge preparation exceeds storage cap")
        r=loop_partition(model,gauge=gauge,bp_sweeps=sweeps,max_terms=terms,precision=40, max_work=work_cap,max_cells=cell_cap)
        ops=r.pop("work")
        work=ops["charged_work"]
        cells=r["memory"]["charged_cells"]
        row=dict(z_interval=[r.pop("lower"),r.pop("upper")],work=work,peak_cells=cells,
                 operations=ops,**r)
    elif method=="signed_wire":
        from .gauge_contraction import gauge_contract
        gauge=("identity","shear","optimized","optimized","optimized")[effort]
        row=gauge_contract(model,gauge=gauge,max_cells=cell_cap,max_work=work_cap)
        row.update(gauge=gauge,status="complete")
    elif method in ("fractional","gbp"):
        from .regional_reparam import regional_reparam
        opts={"depth": min(model.n,(0,2,4,7,16)[effort]), "sweeps":6,
              "samples":16, "max_work":work_cap, "max_cells":cell_cap,**options}
        row=regional_reparam(model,method,opts)
        row["status"]="complete" if row["depth"]==model.n else "bounded_prefix"
    else:
        raise ValueError("unsupported sector representation")
    row.update(method=method,seconds=perf_counter()-start)
    return row


def execute(op,args,p,meter):
    if op=="certify_region_table":
        from .complementary_tables import regional_factor
        return regional_factor(args[0],p["sites"],p["representation"],p["effort"],meter)
    if op=="finish_region_partition":
        from .complementary_tables import finish_partition
        return finish_partition(args[0],args[1],meter)
    if op=="fixed_region":
        from .local_oracle import Index
        sites=sorted(p["sites"]); pins=dict(p["boundary"]); parent=args[0]
        if sites[-1]>=parent.n:
            raise ValueError("region site outside model")
        m,_=extract(Index(parent,meter),sites,pins,sites[0])
        return (m,sites,p["boundary"]),dict(sites=sites,boundary=p["boundary"])
    if op in ("paired_marginal","jh_marginal"):
        from .paired_correction import paired_separator,conditional_jh_marginal
        remaining=meter.budget.max_work-meter.work
        if remaining<1:
            raise BudgetExceeded("no remaining marginal work")
        opts=dict(max_work=remaining,max_cells=meter.budget.max_entries)
        if op=="paired_marginal":
            result=paired_separator(args[0],p["root"],max_inner=p["inner"],**opts)
        else:
            result=conditional_jh_marginal(args[0],p["root"],use_lp=p["lp"],max_leaves=p["leaves"],**opts)
        meter.charge(result["work"],result["peak_entries"])
        interval=result["interval"]
        return dict(kind="singleton_p_plus",sites=[p["root"]],pins=[],intervals=[interval],
                    values=[sum(map(float,interval))/2],basis=op),result
    if op in ("clamp_sectors","clamp_region"):
        model=args[0] if op=="clamp_sectors" else args[0][0]
        labels=list(range(model.n)) if op=="clamp_sectors" else args[0][1]
        pins=[] if op=="clamp_sectors" else args[0][2]
        if p["root"] not in labels:
            raise ValueError("query outside region")
        local_root=labels.index(p["root"])
        if model.n>17:
            raise ValueError("invalid region or root")
        meter.charge(2*(model.n+len(model.edges)))
        pair=sectors(model,local_root)
        return (object(),(p["root"],pins),pair),dict(root=p["root"])
    if op in ("positive_sector","negative_sector"):
        key,root,pair=args[0]
        index=int(op=="positive_sector")
        return (key,root,index,*pair[index]),dict(sign=2*index-1)
    if op=="evaluate_sector":
        key,root,index,model,offset=args[0]
        row=mass(model,p["representation"],p["effort"],meter.budget.max_work-meter.work,
                 meter.budget.max_entries)
        meter.charge(row["work"],row["peak_cells"])
        return (key,root,index,{**row,"log_offset":offset}),row
    neg,pos=args
    if neg[0] is not pos[0] or neg[2]!=0 or pos[2]!=1:
        raise ValueError("require opposite ordered sectors from the same root clamp")
    meter.charge(12)
    result=combine_sector_rows([neg[3],pos[3]])
    return dict(kind="singleton_p_plus",sites=[neg[1][0]],pins=neg[1][1],intervals=[result["interval"]],
                values=[sum(map(float,result["interval"]))/2],basis="outward_complementary_sectors"),result
