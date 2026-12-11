# ACADI: removing intermediate edge regions, and alternative two-layer factorizations

Exploratory public calculations, independent of the Codex campaign. No API charges or repository writes. All numerical values are float64. The baseline called GBP is the *physical-spin* plaquette/edge/site Kikuchi model (Appendix A.2 of Tindall–Sommers–Kappen, arXiv:2604.24760v2), not their tensor-index R1 or R2 construction. Their R1/R2 entropies are external quoted comparisons, not measured timing controls.

## Zero-field bulk

`two_layer.py`: all-face BP allocates each interaction equally between its two faces. For a checkerboard of square faces or upward triangles only, every bond has one owner and full strength. `cluster()` contracts a product of physical face factors with independent uniform spin base measure, analytically propagating the beta tangent. Rectangular connected truncation uses the double difference of the embedded log normalizers in the chosen face-grid coordinates. Square checkerboard coordinates are rotated; for `tri_all` a cell contains both an up and a down triangle. Its order-one cell is not pure two-layer BP. `face_bp` separately gives all-face BP and its adjacent-face pair CCE. All entropy densities are dimensionless, `pressure=logZ/N`, `energy=-dp/dbeta`, `entropy=p+beta*energy`. At beta=infinity, locally shifted positive factors are replaced by their ground-constraint indicators. The exact bulk references use midpoint numerical integration of the Villain and Houtappel formulas (1024 quadrature nodes per direction) or known residual entropies at infinity. `gbp()` solves the symmetry-preserving physical-spin plaquette equation, not an optimized stationary-branch search.

`dual.py`: binary edge satisfaction variables, each face imposing odd parity; at h=0 the Bethe pressure of the face-edge parity graph equals physical-spin plaquette GBP on the symmetric branch, up to the global spin degeneracy (zero density) and the topology qualifications described in the analysis. Its free-face restricted normalizers have boundary weight u and internal weight beta. Rectangular double differences at k>=2 cancel the Bethe normalization constants; k=1 is explicitly the uncorrected GBP-equivalent BP reference. A beta tangent includes the implicit derivative of u. This is a different representation from all-face spin BP. Nonzero fields do not preserve this simple local parity model.

`bulk_results.json`, `dual_results.json`, `extended.json`: numerical outputs. In particular, the rectangular k labels are side lengths, not original loop lengths or equivalent work budgets. Bulk translational symmetry amortizes each representative contraction. No claim of matched-time dominance over GBP or MPS follows from these tables.

## Finite fields

`finite.py`: two-layer all-face spin BP with factor ownership weights, rectangular face-subset CCE on a calibrated BP reference, and physical three-layer plaquette/edge/node GBP. Finite open 5x5 Villain, two seeds, heterogeneous bond magnitudes (2% spread) and fields uniform in [-.15,.15]. Exact original-grid row transfer reference with independent 3x3 enumeration check. Gradients of BP+CCE include the implicit BP fixed-point adjoint; anchored gradients also archived. GBP reports convergence of region consistency, not a global variational optimum. The full-size 4x4 CCE check verifies F and all gradients. The finite field tests do NOT establish general superiority to GBP.

`checker.py`: checkerboard full-strength plaquettes, plus uncovered perimeter pair factors, with all connected factor-support cumulants through sizes 4,5,6. Leaf-factor pruning is exact on the calibrated BP branch because a factor attached to the retained support by a single spin integrates out using the matching singleton belief. It also evaluates all requisite subclusters for Möbius subtraction. Analytic fixed-point adjoint and anchored gradients. Exact reconstruction on a tiny 3x3 case is independently checked. This uses brute-force cluster enumeration rather than an optimized contraction/caching implementation; it is not a fair timing contest.

`finite_results.json`, `checker_results.json` contain all settings and errors. Finite-difference directional checks are included; at beta=1 the all-face BP branch has appreciable sensitivity to tolerance/perturbation size. `checks.py` includes more stringent refits and tiny full-graph verification. Do not interpret the selected small-direction checks as a theorem of stability.

## Replay

Dependencies: Python 3, NumPy, SciPy. For numerical work use one BLAS thread.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python two_layer.py
python finite.py
python checker.py
python dual.py
python checks.py
```

Scripts overwrite their local JSON output, so preserve originals or run in a fresh copy. All cases are public exploratory controls, not a sealed holdout. Future comparisons should use matched tolerances and complete costs, larger grids with independent references, and separately examine the stability/branch of BP and GBP. No full differential extension of the dual parity representation to general distributed fields is supplied.
