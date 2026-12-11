"""Versioned data-only grammar shared by constructors, executors, and evaluators."""
from dataclasses import dataclass, fields
import hashlib
import json
import re


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@dataclass(frozen=True)
class Budget:
    max_steps: int = 16
    max_spins: int = 64
    max_entries: int = 16384       # single dense binary factor/table
    max_work: int = 200000         # cumulative operation-specific charges
    max_cache_entries: int = 4096  # total retained float64 values per arm

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{f.name} must be a positive integer")


@dataclass(frozen=True)
class Signature:
    inputs: tuple[str, ...]
    output: str


# Programs have no imports, oracle callbacks, arbitrary paths, or code-valued parameters.
OPS = {
    "inspect": Signature(("model",), "structure"),
    "select_separator": Signature(("structure",), "separator"),
    "decompose": Signature(("model", "separator"), "parts"),
    "cache": Signature(("parts",), "cache_plan"),
    "conditional_exact": Signature(("parts",), "tables"),
    "conditional_cached": Signature(("cache_plan",), "tables"),
    "aggregate": Signature(("tables",), "logz"),
    "eliminate": Signature(("model",), "logz"),
    "bp": Signature(("model",), "logz"),
    "mini_bucket": Signature(("model",), "interval"),
    "sample": Signature(("model",), "samples"),
    "verify_bound": Signature(("logz", "interval"), "logz"),
}

# Parameters are required when listed. Bounds limit proposal-controlled loops.
PARAMS = {
    "select_separator": {"strategy": ("ports", "max_degree")},
    "bp": {"iterations": (1, 500)},
    "mini_bucket": {"width": (2, 16)},
    "sample": {"count": (1, 1024), "seed": (0, 2**32 - 1)},
}


@dataclass(frozen=True)
class Step:
    id: str
    op: str
    inputs: tuple[str, ...]
    parameters: tuple[tuple[str, int | str], ...]

    def record(self):
        return dict(id=self.id, op=self.op, inputs=list(self.inputs), params=dict(self.parameters))


@dataclass(frozen=True, init=False)
class Workflow:
    """A validated immutable proposal. The hash covers every edge and parameter."""
    steps: tuple[Step, ...]
    output: str

    def __init__(self, document):
        if type(document) is not dict or set(document) != {"version", "steps", "output"}:
            raise ValueError("expected version, steps and output")
        if type(document["version"]) is not int or document["version"] != 1:
            raise ValueError("unsupported grammar version")
        raw_steps = document["steps"]
        if type(raw_steps) is not list or not 1 <= len(raw_steps) <= 64:
            raise ValueError("expected 1 to 64 steps")
        types = {"model": "model"}
        steps = []
        for row in raw_steps:
            if type(row) is not dict or set(row) != {"id", "op", "inputs", "params"}:
                raise ValueError("invalid step schema")
            name, op, inputs, params = (row[k] for k in ("id", "op", "inputs", "params"))
            if type(name) is not str or not re.fullmatch("[a-z][a-z0-9_]{0,31}", name) or name in types:
                raise ValueError("invalid or duplicate step id")
            if type(op) is not str or op not in OPS:
                raise ValueError("unknown operation")
            sig = OPS[op]
            if (type(inputs) is not list or len(inputs) != len(sig.inputs)
                    or any(type(i) is not str or types.get(i) != t for i, t in zip(inputs, sig.inputs))):
                raise ValueError(f"{name} requires earlier inputs of types {sig.inputs}")
            spec = PARAMS.get(op, {})
            if type(params) is not dict or params.keys() != spec.keys():
                raise ValueError(f"{name} expects parameters {list(spec)}")
            for key, allowed in spec.items():
                value = params[key]
                if isinstance(allowed[0], str):
                    valid = type(value) is str and value in allowed
                else:
                    valid = type(value) is int and allowed[0] <= value <= allowed[1]
                if not valid:
                    raise ValueError(f"invalid {op}.{key}")
            steps.append(Step(name, op, tuple(inputs), tuple(sorted(params.items()))))
            types[name] = sig.output
        output = document["output"]
        if type(output) is not str or types.get(output) not in {"logz", "interval", "samples"}:
            raise ValueError("expected terminal scientific output")
        needed = {output}
        for step in reversed(steps):
            if step.id not in needed:
                raise ValueError(f"unused step {step.id}")
            needed.update(step.inputs)
        object.__setattr__(self, "steps", tuple(steps))
        object.__setattr__(self, "output", output)

    def document(self):
        return {"version": 1, "steps": [s.record() for s in self.steps], "output": self.output}

    @property
    def sha256(self):
        return digest(self.document())
