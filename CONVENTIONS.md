# fe2d: conventions

2D nonlinear finite elements from scratch. Phases: (1) linear elasticity,
(2) finite-strain hyperelasticity, (3) small-strain phase-field fracture,
(4) finite-strain phase-field fracture. A phase starts only after the previous
one is validated and the user has given the go-ahead.

## Rules
- No FE library in `src/`. scikit-fem only in `tests/`, as a cross-check.
- No Python loop over elements in `src/`: batched einsum, then COO to CSR.
- Never tune parameters, tolerances or reference values to pass a test. Find the
  cause or report the discrepancy.
- Reference values carry their source. Mark them "unverified" if the original
  paper was not read.
- Code mirrors the equations in `docs/theory.md`, with the same symbols.
- Commit after every working step.

## Units
mm, kN, kN/mm^2 (= GPa); energy kN mm; Gc in kN/mm. Dimensionless benchmarks
(patch test, manufactured solution, linear Cook) say so in the script.

## Indices and arrays
- Batched arrays: element `e`, quadrature point `q`, node `a, b`, spatial `i, j, k, l`,
  material `J, L`, in this order, e.g. `dNdX[e, q, a, J]`, `P[e, q, i, J]`,
  `A[e, q, i, J, k, L]`.
- `H[i, J] = du_i/dX_J`, deformation gradient `F = I + H`.
- One element kernel for all phases: `f_aI = int P_iJ N_a,J dV`,
  `K = int N_a,J A_iJkL N_b,L dV`. Linear elasticity is `P = sigma`, `A = C`.

## DOF numbering
Displacement: `dof = 2 * node + i`, i = 0 (x), 1 (y). The phase field (phase 3) is
a separate vector with `dof = node`.

## Voigt order
`(11, 22, 12)` with engineering shear `gamma_12 = 2 eps_12`. The 33 components are
stored separately (`sigma_33` in plane strain, `eps_33` in plane stress).
Voigt is used for output and theory only, not in the element kernel.

## Sign conventions
- Tension positive. Nodes counter-clockwise, so `det J > 0`.
- Residual `R = f_int - f_ext`. Reactions are `R` at the Dirichlet DOFs, i.e. the
  force the support exerts on the body.
- Dirichlet conditions by elimination, never by penalty.
- Tractions are per undeformed area; thickness `t` multiplies all integrals.

## Finite strain
- Total Lagrangian, plane strain: `F` is the in-plane 2 x 2 part, `F_33 = 1`, `I1 = F:F + 1`.
- `P[i, J]` first Piola-Kirchhoff, `A = dP/dF`, `G = F^-T`. Cauchy stress only for output.
- F-bar: `F_bar = (J_0/J)^(1/2) F`, in-plane exponent 1/2, `J_0` at the element centre.
- Load factor `t` in (0, 1] scales loads and prescribed displacements. `J <= 0` raises
  `InvertedElement`; the solver halves the search step or cuts the load step back.
- Relative residual tolerance 1e-9. For nu = 0.499 the round-off floor is about 1e-11.

## Phase field (phases 3, 4)
- AT2: `gamma = d^2/(2 l) + l/2 |grad d|^2`, so the 1D profile is `exp(-|x|/l)`.
  `d = 0` intact, `d = 1` broken, `g(d) = (1-d)^2 + k`, `k = 1e-7`. Use `h <= l/5` along the
  crack path; the discrete toughness is `Gc (1 + h/(2 l))` and is not corrected.
- `H` in `phasefield.py` and `staggered.py` is the history field at the quadrature points, updated
  from the last converged step. In `materials/` `H` is the displacement gradient.
- Splits: `plus(H)` returns `psi_plus, sigma_plus, C_plus`; the minus part is the rest of Hooke's law.
- A step has converged if `d` changes by at most 1e-3 at every node between two passes and the
  relative equilibrium residual is below 1e-6. Do not use a residual norm for `d`.
- Finite-strain energies (`finite_split.py`) have the same interface: `plus(H)` returns `W_plus, P_plus, A_plus`.
  `VolumetricSplit` is plane strain, `IncompressibleSheet` plane stress. `finite_strain = True` selects LDL^T and the
  step control on J. `Gc` and `l` refer to the undeformed body.
- `run` raises `RunFailed` if the smallest step fails; its `result` holds the accepted steps.
- Prescribed displacements are `t * bc.values`; `force` is work-conjugate to `t`.
- Energy balance is recorded in every run: `work - elastic - surface + history` is zero before the
  crack grows and may only increase, at crack jumps. `history` is the surplus of the history field.

## Application (`src/fe2d_app`)
- Input in mm, N, MPa, Gc in N/mm; `model.py` converts to kN and kN/mm^2 at the border. Everything sent to the window is in mm, N, MPa.
- `shapes.py` geometry and mesh, `model.py` calculation, `engine.py` subprocess (can be stopped), `server.py` HTTP on 127.0.0.1 only,
  `static/` window without external libraries. No solver code there; the solver does not know the application.
- Hints about accuracy shown in the window must be backed by a documented check.

## Reference elements
Q4/Q8 on `[-1,1]^2`, corners counter-clockwise from (-1,-1), then the midsides of
edges 1-2, 2-3, 3-4, 4-1 (same order as gmsh and VTK). T3 on (0,0), (1,0), (0,1).

## Commands (virtual environment active)
- `pip install -r requirements.txt`
- `python -m pytest`            fast tests
- `python -m pytest -m slow`    long tests (about 5 min)
- `python -m fe2d_app`         the application; `--no-window --port N` for development
- `python benchmarks/<name>.py` one benchmark, fracture 10 min to 1 h; plot and CSV go to `benchmarks/results/`
