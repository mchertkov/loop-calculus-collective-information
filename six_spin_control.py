"""Enumerate the paper's two triangles and compare the finite and linked cutoffs."""
from itertools import product
import json
import math

edges=[(0,1),(1,2),(2,0),(2,3),(3,4),(4,5),(5,3)]
j=math.atanh(.5)
z=math.fsum(math.exp(j*sum(s[a]*s[b] for a,b in edges)) for s in product((-1,1),repeat=6))
bethe=64*math.cosh(j)**len(edges)
ratio=z/bethe
assert abs(ratio-81/64)<1e-13
print(json.dumps(dict(states=64,tanh_J=.5,exact_ratio=ratio,expected_ratio=81/64,
                     finite_single_loop_cutoff=1.25,exponentiated_first_linked_order=math.exp(.25),
                     absolute_tolerance=1e-13),indent=2))
