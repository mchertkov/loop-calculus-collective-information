# Numerical source and evidence

All paths below are relative to `numerics/`. Scalar and functional outputs, represented entropy and physical MI have the contracts stated in the manuscript. Stored timing fields report their original executing environment. Replays generate new timing receipts.

| Paper material | Implementation | Recorded evidence and status |
| --- | --- | --- |
| Generalized loops and the two-triangle example | `../six_spin_control.py` | Independent enumeration of all 64 physical states |
| GBP, two-layer face factorization and dual parity | `external/collective_information/acadi_two_layer_gbp/` and `scripts/collective_information/verify_import.py` | Original supplied bulk, finite-field, checkerboard and dual tables plus `results/collective_information/public/imported.json`. Exploratory controls |
| Tensor-index R1/R2, Villain and triangular branches | `scripts/comparative_loops/frustrated.py`, `frustrated_controls.py`, `scripts/loop_followup/triangular_cells.py`, `triangular_polish.py` | `results/comparative_loops/classical.json`, `frustrated-controls.json`, `frustrated-slower.json`, `results/loop_followup/triangular-cells.json`, `triangular-polished.json`. Preserves nonconvergence and reproduction discrepancies |
| Square-Ising polymer coefficients | `scripts/comparative_loops/square.py`, `scripts/loop_followup/replication.py` | `results/loop_followup/replication.json`, `results/comparative_loops/finite-control.json` |
| CDL opened-bond transfer and interacting extension | `scripts/comparative_loops/cdl.py`, `cdl_interaction.py`, `scripts/loop_followup/marker_check.py` | `results/comparative_loops/classical.json`, `cdl-interaction.json`, `results/loop_followup/replication.json`, `cdl-weight-intervals.json`. Work-proxy and normalization qualifications remain explicit |
| AKLT physical outcomes and marks | `scripts/collective_information/aklt.py` | `results/collective_information/public/aklt.json` |
| Exact regional masses, all physical marks and analytic response | `scripts/regional_focus/regions.py`, `rectangle.py`, `controls.py`, `response_checks.py` | `results/regional_focus/identity.json`, `source-checks.json`, `sparse.json`, `results/differentiable_hybrid/supplied/functional/files/`. Public controls and original field-only implementation |
| Batched free and BP-dressed CCE | `scripts/regional_focus/rectangle.py`, `scripts/loop_followup/batched.py`, `scripts/comparative_loops/dressed.py` | `results/loop_followup/batch-public.json`, `deployment.json`, `evaluation/`. Frozen production panel has three disorder seeds with four paired settings, six methods and 72 predictions |
| Corrected boundary-field stationarity | `scripts/loop_followup/stationary.py`, `offshell.py`, `stationary_check.py` | `results/loop_followup/stationarity.json`, `offshell-normalization.json`, `stationary-evaluation/`. Separate three-seed paired narrow comparison, including failed improvement |
| Dense Taylor and coefficient error | `scripts/regional_focus/dense.py`, `interface.py`, `variance.py`, `scripts/loop_followup/dense_errors.py`, `coefficients.py` | `results/regional_focus/dense-identities.json`, `interfaces.json`, `results/loop_followup/dense-errors.json`, `coefficient-vectors.npz`, `coefficients.json` |
| Full physical marginal tables and shared MI | `scripts/scientific_consolidation/joint.py`, `joint_panel.py`, `scripts/collective_information/marginals.py` | `results/scientific_consolidation/joint-control.json`, `joint-public.json`, `tables/` and related result files. Released-case comparisons, with a common-law contract only on the exact domain |
| Nearly two-nat local-pair discrepancy | `scripts/boundary_entropy/attribution.py`, `laws.py` | `results/boundary_entropy/attribution.json`, `exact.json`. Public regular and irregular physical cases |
| Connected entropy windows and positive-law intervals | `scripts/boundary_entropy/laws.py`, `check.py`, `exteriors.py`, `study.py` | `results/boundary_entropy/controls.json`, `environments.json`, `higher-orders.json`, `sampling.json` and `results/information_refinement/small-controls.json` |
| Variable windows, weak bounds and information response | `scripts/information_refinement/adaptive_windows.py`, `refine.py`, `response.py`, `curvature.py`, `projective.py` | `results/information_refinement/dev-*.json`, `curvature-*.json`, `registration.json`, `predictions.json`, `prediction-seal.json`, `scores.json`. Public development followed by a frozen four-parent paired panel |
| Final feasibility policy and memory | `scripts/scientific_consolidation/policy.py`, `mi.py`, `compare.py` | `results/scientific_consolidation/registration.json`, `predictions.json`, `prediction-seal.json`, `scores.json`, `wide-feasibility.json`. Separate frozen four-parent paired panel |
| Fermi–Hubbard state-paired energies | `scripts/comparative_loops/peps.py` | `results/comparative_loops/peps*.json`. Public upstream state and archive coordinates remain distinct |

The complete released collective-inference evaluation, including source snapshots, physical instances, compressed prediction arrays and separately computed references, is in `results/collective_campaign/evaluation/`. Earlier labels and source digests identify scientific lineage within these records. The imported two-layer source has a separate member manifest at `external/collective_information/provenance.json`.

## Running additional classical calculations

Start from the repository root with the environment described in the README. These commands use fresh output files. Single-thread settings and the exported package path apply to all of them.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD/numerics/src"
run=$(mktemp -d)
.venv/bin/python numerics/scripts/regional_focus/controls.py "$run/regional.json"
.venv/bin/python numerics/scripts/regional_focus/response_checks.py "$run/response.json"
.venv/bin/python numerics/scripts/comparative_loops/finite_control.py "$run/finite.json"
.venv/bin/python numerics/scripts/comparative_loops/classical_panel.py "$run/classical.json"
.venv/bin/python numerics/scripts/comparative_loops/cdl_interaction.py "$run/cdl.json"
.venv/bin/python numerics/scripts/comparative_loops/dressed_control.py "$run/dressed.json"
.venv/bin/python numerics/scripts/comparative_loops/dense_control.py "$run/dense.json"
.venv/bin/python numerics/scripts/collective_information/run.py "$run/physical" --jobs mechanisms imported aklt
.venv/bin/python numerics/scripts/information_refinement/replay.py frozen "$run/refinement"
```

The classical panel originally used about 37 CPU seconds, with the heterogeneous functional panel around 27 seconds and dense directional comparison around 23 seconds. Large exact references have exponential frontier costs. The full information replay uses widths 16 and 20. These times are historical measurements, while `checks/` contains the current export tests.

The two-layer package scripts write their local JSON outputs. Copy that folder to a new directory before rerunning its README commands. The complete experimental record includes alternative initializations and unsuccessful algorithms. The original evaluation-registration scripts are retained as source evidence. New registrations require a new experimental protocol and independently generated cases.

## Optional quantum reproduction

Download the pinned versioned archive and use a separate environment. The executable checks the archive and chosen state's SHA-256 before interpreting the state checkpoint with an allowlist. The D=4 command preserves the state-paired energy comparison and reports the aggregate archive coordinates separately. [Published code and data](https://doi.org/10.5281/zenodo.19601138)

```sh
run=$(mktemp -d)
curl -fL 'https://zenodo.org/api/records/19601138/files/jcmgray/tn-loop-cluster-expansions-v1.0.0.zip/content' -o "$run/gray.zip"
python3 -m venv "$run/quantum"
"$run/quantum/bin/python" -m pip install 'numpy==1.26.4' 'scipy==1.16.3' 'quimb==1.16.0' 'symmray==0.5.0' 'cotengra==0.8.4' 'autoray==0.11.0' 'joblib==1.4.2' 'h5py==3.11.0' 'numba==0.60.0'
export NUMBA_CACHE_DIR="$run/numba"
"$run/quantum/bin/python" numerics/scripts/comparative_loops/peps.py "$run/gray.zip" "$run/peps-D4.json" 4
```

The current manuscript revision checked the classical standalone export and existing records. The optional quantum environment and upstream state download were retained from the completed reproduction study.

## Figures and precision

`data/collective_figures.json` holds rounded plot inputs at the precision of the paper tables. Full-precision values are retained under `numerics/results/`. The overview, graph and geometry drawings are explanatory schematics. The two retained PNG figures are generated by `numerics/scripts/loop_followup/figures.py` from the dense-error and batched-comparison records. Running that script writes these plots under `numerics/figures/loop_followup/`. The manuscript distinguishes digitized literature markers, independently computed controls and physical reference values.
