"""Original positive binary model -> independently enclosed conditional singleton."""

from ..saw import marginal

SIGNATURE = ("saw_marginal", "model", "singleton")
PARAMS = {
    "root",
    "pins",
    "depth",
    "max_nodes",
    "max_path_cells",
    "order",
    "strategy",
    "hybrid_entries",
    "tolerance",
}


def valid(p, num, integer):
    pins = p["pins"]
    return (
        integer(p["root"], 0, 511)
        and type(pins) is list
        and len(pins) <= 512
        and all(
            type(pair) is list
            and len(pair) == 2
            and integer(pair[0], 0, 511)
            and type(pair[1]) is int
            and pair[1] in (-1, 1)
            for pair in pins
        )
        and len({i for i, _ in pins}) == len(pins)
        and integer(p["depth"], 0, 512)
        and integer(p["max_nodes"], 1, 262144)
        and integer(p["max_path_cells"], 1, 262144)
        and integer(p["hybrid_entries"], 0, 262144)
        and p["order"] in ("ascending", "descending")
        and p["strategy"] in ("adaptive", "breadth")
        and num(p["tolerance"])
        and 0 <= p["tolerance"] <= 1
    )


def execute(model, p, meter):
    result = marginal(model, meter=meter, **{**p, "pins": dict(p["pins"])})
    return (
        dict(
            kind="singleton_p_plus",
            sites=[p["root"]],
            values=[result["value"]],
            intervals=[result["interval"]],
            pins=p["pins"],
            basis="outward_binary_saw",
            meets_tolerance=result["meets_tolerance"],
        ),
        result,
    )
