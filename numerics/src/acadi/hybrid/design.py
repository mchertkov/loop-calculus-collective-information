"""Numerical controls for the small hybrid campaign; each generated DAG can be edited."""
from ..stage2.programs import Proposal
from ..workflow import Budget

BUDGET = Budget(max_steps=16,max_spins=144,max_entries=262144,max_work=12_000_000,
                max_cache_entries=262144)


def design(*, subset="interiors", result="importance", sweeps=None, family="product",
           tighten=False, draws=512, seed=81, coef=None, refine=0, tolerance=0., levels=8):
    steps=[]
    def add(op, inputs, **params):
        key=f"s{len(steps)}"
        steps.append(dict(id=key,op=op,inputs=inputs,params=params))
        return key
    g=add("factors",["model"])
    if subset is not None:
        g=add("eliminate",[g],subset=subset)
    bp=add("bp",[g],sweeps=sweeps,tolerance=tolerance) if sweeps is not None else None
    if result=="exact":
        end=add("exact",[g])
    elif result=="bethe":
        end=add("bethe",[bp])
    else:
        if bp:
            q=add("guided_reference",[g,bp])
        elif coef is not None:
            q=add("predicted_reference",[g],coefficients=coef,refine=refine)
        else:
            q=add("reference",[g],family=family)
        r=add("residual",[g,q])
        if tighten:
            r=add("tighten",[r])
        params={"draws":draws,"seed":seed}
        if result=="ais":
            params["levels"]=levels
        end=add(result,[r],**params)
    return Proposal.freeze(dict(version=3,steps=steps,output=end))


def gated(kind, seed=17, tolerance=.05):
    """Compile the two frozen conditional strategies from the public design exchange."""
    if kind not in ("checked_is", "forest_gate"):
        raise ValueError("unknown scientific proposal")
    params = {"tolerance": tolerance}
    if kind == "checked_is":
        params.update(draws=512, seed=seed)
    steps = [
        dict(id="f",op="factors",inputs=["model"],params={}),
        dict(id="g",op="eliminate",inputs=["f"],params={"subset":"interiors"}),
        dict(id="q",op="reference",inputs=["g"],params={"family":"forest"}),
        dict(id="z",op=kind,inputs=["g","q"],params=params),
    ]
    return Proposal.freeze(dict(version=3,steps=steps,output="z"))
