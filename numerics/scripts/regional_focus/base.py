"""Shared public fixtures and authenticated scientific implementations, all offline."""

import sys
from pathlib import Path
from functools import lru_cache
import importlib.util
import os

ROOT = Path(__file__).resolve().parents[2]
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(ROOT / "scripts/hybrid_campaign"))
from cases import generate, exact, enumerate_original, np, OUT as CAMPAIGN
from score import assess
from tiles import interval_coeff
from functional import states
from coarse_reference import solve_sparse

SOURCES = CAMPAIGN / "evaluation/sources"


@lru_cache(None)
def source(name):
    if name == "t10":
        sys.modules["parent_t02"] = source("t02")
    spec = importlib.util.spec_from_file_location(name, SOURCES / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def joint(H, V, h, geometry, task="full", extra=None):
    policy = dict(**geometry, strict=True, max_states=524288, side_cap=3, leg_bits=10)
    policy.update(extra or {})
    return source("public_t16_syntax").solve(H, V, h, task, policy)


def baseline(a, method, task="full", **options):
    H, V, h, g = a
    return source("conventional").solve(H, V, h, task, dict(**g, method=method, **options))
