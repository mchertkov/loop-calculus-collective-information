# Gauge transformations and loop calculus revisited

## From local marginals to collective boundary information

Michael (Misha) Chertkov

This repository accompanies the December 11, 2026 working manuscript. It contains vector figures, numerical implementations, recorded evidence and reproduction commands.

- [Find each experiment and its implementation](NUMERICAL_INDEX.md)
- [Inspect revision checks](checks/)

The scientific comparisons cover gauge loop calculus, connected corrections, GBP, response-preserving regional elimination, boundary MPS and collective boundary information. Each numerical record retains its model, requested outputs and accuracy contract. Frozen comparisons and exploratory controls are identified in the numerical index and manuscript.

## Quick reproduction

Use Python 3.10 or later. The recorded classical environment used Python 3.12.7, NumPy 1.26.4 and SciPy 1.13.1. The portable runner sets one thread for BLAS and OpenMP and writes execution receipts in a fresh temporary directory. It prints that directory when finished.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py verify
.venv/bin/python reproduce.py controls
.venv/bin/python reproduce.py replay
.venv/bin/python reproduce.py figures
```

`verify` checks the distributed SHA-256 manifest. `controls` runs joint physical-marginal and MI checks, a 3,072-path entropy control and the six-spin loop example. `replay` recomputes 56 frozen predictions and eight independently computed physical references in separate processes. It compares the recorded numerical outputs at absolute tolerance `1e-10`. `figures` regenerates the vector plots and schematics from the supplied tables. Two retained raster figures are supplied with their generating numerical source and data indexed below.

The controls took approximately two wall seconds and the frozen replay approximately 47 wall seconds during the export check. Timings depend on the host and numerical libraries. The full recorded input population and output arrays are included. Larger experiment commands appear in [the numerical index](NUMERICAL_INDEX.md).

An explicit output directory must be new.

```sh
.venv/bin/python reproduce.py controls --output /tmp/loop-paper-controls-new
```

## Evidence and interpretation

The scalar, all field derivatives, all field and nearest-neighbor bond derivatives, MI-only and joint-output tasks have separate costs. Timing records distinguish numerical kernels, cold execution and repeated inference where measured. Stored failures, applicability refusals and negative probability entries are part of the evidence.

The two final frozen MI comparisons each have four independent disorder parents and paired seam variations. Joint shared-bank tests use released cases. The wide 32-port example establishes execution feasibility with recorded memory use. Its physical MI error remains unverified. Positive-law entropy bounds concern their represented distribution. Physical error bounds require the additional assumptions given in the paper.

The exported numerical modules retain their original bytes, recorded in `numerics/SOURCE_HASHES.json`. A standalone `common.py` supplies numerical paths and write-once JSON helpers. The wrapper and six-spin enumeration are provided specifically for this public reproduction. The source snapshot, data manifest and execution receipts identify this export independently of any external project history.

## Figure regeneration

`make_paper_schematics.py` draws the overview, section dependencies and generalized loops, with text-fit assertions for its boxed diagrams. `make_collective_figures.py` invokes it on each full replot. The public file manifest describes the released snapshot. After regenerating PDF metadata, Git identifies the changed files.

## Quantum state data

The AKLT controls are self-contained. The optional Fermi–Hubbard PEPS reproduction requires the versioned public upstream state archive and additional packages. Its commands, checksums and distinction between state-paired and aggregate data are given in [the numerical index](NUMERICAL_INDEX.md). Source papers are cited in the manuscript.

## Language-model assistance

Language models supported scientific exploration, numerical implementation and manuscript editing. Author-directed scientific agents proposed theory and code and received separately executed numerical feedback. The author reviewed the results and takes responsibility for the paper. A separate account of agentic research practice is planned.
