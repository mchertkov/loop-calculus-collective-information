"""Published 4x4 OBC D=2 and D=4 U(1) Hubbard PEPS, using the authors' pinned archive."""

import os

for k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[k] = "1"
import hashlib, io, json, sys, time, zipfile
from pathlib import Path
import numpy as np
import h5py
import quimb, quimb.tensor as qtn, symmray
from symmray.hamiltonians import ham_fermi_hubbard_from_edges
from joblib.numpy_pickle import NumpyUnpickler


class StateReader(NumpyUnpickler):
    classes = {
        "quimb.tensor.tn2d.core.PEPS",
        "quimb.tensor.tensor_core.Tensor",
        "quimb.utils.oset",
        "symmray.sparse.sparse_fermionic_array.U1FermionicArray",
        "symmray.sparse.sparse_index.BlockIndex",
        "symmray.fermionic_local_operators.FermionicOperator",
        "symmray.symmetries.U1",
        "joblib.numpy_pickle.NumpyArrayWrapper",
        "numpy.ndarray",
        "numpy.dtype",
    }

    def find_class(self, module, name):
        if module + "." + name not in self.classes:
            raise ValueError("unrecognized checkpoint class " + module + "." + name)
        return super().find_class(module, name)


def run(path, bond=2):
    raw = Path(path).read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "5bada029f530b10d5197d9ae92639f55d2a6ca866ce55b09b3eca1cdfb5e14c9"
    ):
        raise ValueError("unexpected public archive digest")
    z = zipfile.ZipFile(io.BytesIO(raw))
    blob = z.read(next(n for n in z.namelist() if f"/psi_D{bond}_" in n))
    if (
        hashlib.sha256(blob).hexdigest()
        != {
            2: "3a0bb2ba3cd1d0605ab875c404c0ef378223b1d5aa1e4014b2c48385771f69ef",
            4: "3df7c87db05606722911f4ed3ebf6b2fab8be16a1800d926599ffc40e60467e7",
        }[bond]
    ):
        raise ValueError("unexpected state digest")
    psi = StateReader(path, io.BytesIO(blob)).load()
    ham = qtn.LocalHamGen(
        ham_fermi_hubbard_from_edges("U1", qtn.edges_2d_square(4, 4), U=8.0, mu=0.0)
    )
    result = dict(
        quimb=quimb.__version__,
        symmray=symmray.__version__,
        D=psi.max_bond(),
        sites=psi.nsites,
        terms=len(ham.terms),
        rows=[],
    )

    def published(file, var, sel):
        name = next(
            n for n in z.namelist() if n.endswith("/" + file + "_fermi_hubbard_U8_square_obc.h5")
        )
        with h5py.File(io.BytesIO(z.read(name))) as f:
            ds = f[var]
            keys = [list(d.values())[0].name[1:] for d in ds.dims]
            ix = []
            for k in keys:
                if k not in sel and len(f[k]) != 1:
                    raise ValueError(f"unselected archive coordinate {k}")
                ix.append(int(np.where(f[k][...] == sel[k])[0][0]) if k in sel else 0)
            return float(ds[tuple(ix)])

    for chi in (8, 16) if bond == 2 else (32,):
        t = time.process_time()
        energy = 0.0
        for axis in [0, 1]:
            terms = {k: h for k, h in ham.terms.items() if k[0][axis] == k[1][axis]}
            energy += (
                psi.compute_local_expectation(
                    terms,
                    max_bond=chi,
                    cutoff=1e-12,
                    normalized=True,
                    mode="mps",
                    contract_optimize="greedy",
                )
                / psi.nsites
            )
        ref = published(
            "energy_full",
            "energy",
            dict(L=4, D=bond, chi=chi, symm=b"U1", site_charge=b"uniform-1"),
        )
        result["rows"].append(
            dict(
                method="boundary MPS",
                chi=chi,
                energy=float(energy),
                archive=ref,
                cpu_s=time.process_time() - t,
            )
        )
    p = psi.copy()
    gauges = {}
    t = time.process_time()
    p.gauge_all_simple_(256, tol=5e-6, damping=0.1, gauges=gauges)
    result["gauge_cpu_s"] = time.process_time() - t
    for k in [0, 4, 6] if bond == 2 else [6]:
        t = time.process_time()
        info = {}
        energy = (
            p.compute_local_expectation_gloop_expand(
                ham.terms,
                gauges=gauges,
                gloops=k,
                grow_from="alldangle",
                num_joins=1,
                strict_size=False,
                combine="prod",
                normalized=True,
                optimize="greedy",
                info=info,
                autocomplete=True,
                autoreduce=True,
            )
            / p.nsites
        )
        ref = published("energy_gloop_expand", "energy_gloop_expand", dict(L=4, D=bond, max_size=k))
        result["rows"].append(
            dict(
                method="loop cluster product",
                sites=k,
                energy=float(energy),
                archive=ref,
                cpu_s=time.process_time() - t,
            )
        )
        if k == 6:
            for name, mode in [("sum", "local"), ("separate", "separate")]:
                t = time.process_time()
                energy = (
                    p.compute_local_expectation_gloop_expand(
                        ham.terms,
                        gauges=gauges,
                        gloops=k,
                        grow_from="alldangle",
                        combine="sum",
                        normalized=mode,
                        optimize="greedy",
                        info=info,
                        autocomplete=True,
                        autoreduce=True,
                    )
                    / p.nsites
                )
                result["rows"].append(
                    dict(
                        method="loop cluster " + name,
                        sites=k,
                        energy=float(energy),
                        cpu_s=time.process_time() - t,
                        reuse="product environments",
                    )
                )
    if bond == 4:
        import pickle

        class ScalarReader(pickle.Unpickler):
            def find_class(self, mod, name):
                if (mod, name) == ("numpy._core.multiarray", "scalar"):
                    return np.core.multiarray.scalar
                if (mod, name) == ("numpy", "dtype"):
                    return np.dtype
                raise ValueError((mod, name))

        info = ScalarReader(
            io.BytesIO(z.read(next(n for n in z.namelist() if "/info_D4_" in n)))
        ).load()
        result["checkpoint_paired_info"] = {
            str(k): float(v)
            for k, v in info.items()
            if isinstance(k, tuple) and k[0].startswith("energy")
        }
    else:
        t = time.process_time()
        energy = (
            sum(psi.local_expectation_exact(h, k, optimize="greedy") for k, h in ham.terms.items())
            / psi.nsites
        )
        result["exact_contraction"] = dict(energy=float(energy), cpu_s=time.process_time() - t)
    return result


if __name__ == "__main__":
    t = time.process_time()
    result = run(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    result["process_cpu_after_import_s"] = time.process_time() - t
    with open(sys.argv[2], "x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
