# fe2d

2D nonlinear finite elements in Python, written from scratch: linear elasticity, finite-strain
hyperelasticity and small-strain phase-field fracture (done), finite-strain phase-field fracture (planned). Conventions: [CONVENTIONS.md](CONVENTIONS.md). Derivations:
[docs/theory.md](docs/theory.md).

## Install and run

Python 3.11+, also on Windows, inside a virtual environment:

    pip install -r requirements.txt
    python -m pytest                     # fast tests
    python benchmarks/mms.py             # plot and CSV in benchmarks/results/
    python benchmarks/cook_linear.py
    python benchmarks/newton_convergence.py
    python benchmarks/cantilever_elastica.py
    python benchmarks/cook_nonlinear.py  # about 1 min
    python benchmarks/phasefield_1d.py
    python benchmarks/notched_tension.py   # about 10 min
    python benchmarks/fracture_studies.py  # about 20 min
    python benchmarks/notched_shear.py     # about 1 h
    python benchmarks/shear_studies.py     # about 45 min, needs the CSV of notched_shear.py
    python -m pytest -m slow             # 2 to 4 min

## Results

### Phase 1: linear elasticity

| Benchmark | Reference | This code | Error | Source |
|---|---|---|---|---|
| Patch test, distorted and curved meshes | exact | exact | < 1e-12 relative | analytical |
| MMS, T3: L2 / H1 order | 2 / 1 | 2.00 / 1.00 | < 0.01 | theory |
| MMS, Q4: L2 / H1 order | 2 / 1 | 2.00 / 1.00 | < 0.01 | theory |
| MMS, Q8, subdivided mesh | 3 / 2 | 3.00 / 2.00 | < 0.01 | theory |
| MMS, Q8, congruent trapezoids | falls to 2 / 1 | 2.28 / 1.09 at n = 128, still falling | - | Arnold, Boffi & Falk 2002 |
| Cook, u_y(48,52), Q8 n = 128 | 23.96 | 23.966 | +0.02 % | secondary sources, **unverified** |
| Cook, u_y(48,52), extrapolated, T3 / Q4 / Q8 | 23.96 | 23.966 / 23.967 / 23.968 | +0.02 to +0.03 % | as above |
| Cook, energy order, Q8 | 1.354 | 1.402 on n = 32, 64, 128 | +0.048 | corner singularity (Williams 1952) |

Displacements for Cook's membrane with T3, Q4 and Q8 also agree with scikit-fem to 1e-9 on the same mesh.

![Convergence orders](benchmarks/results/mms.png)
![Cook's membrane](benchmarks/results/cook_linear.png)

### Phase 2: finite-strain hyperelasticity

| Benchmark | Reference | This code | Error | Source |
|---|---|---|---|---|
| P, A, element force and tangent | complex-step derivative | equal | < 1e-13 relative | analytical |
| Rigid rotation by 63 degrees | zero stress | < 1e-13 mu | - | analytical |
| Simple shear, gamma <= 1, distorted mesh | mu gamma, mu gamma^2, 0 | equal | 3e-15 mu | analytical |
| Cantilever, P L^2/EI = 1, L/h = 80: u/L, v/L | 0.05643, 0.30172 | 0.05644, 0.30175 | +0.005 %, +0.009 % | elastica, solved to 1e-10 |
| Cantilever, P L^2/EI = 10, L/h = 80: u/L, v/L | 0.55500, 0.81061 | 0.55505, 0.81081 | +0.010 %, +0.025 % | elastica, solved to 1e-10 |
| Cook, lambda/mu = 5000, f = 32, F-bar, n = 64 | 21.531 | 21.412 | -0.6 % | Neunteufel et al., arXiv:2009.03928 |
| the same, extrapolated, f = 8 / 16 / 24 / 32 | 8.506 / 14.204 / 18.265 / 21.531 | 8.497 / 14.144 / 18.215 / 21.498 | -0.11 / -0.42 / -0.27 / -0.15 % | as above; its methods differ by up to 0.4 % |
| the same, standard Q4, f = 32, n = 64 | 21.531 | 15.910 | -26 % (locking) | as above |
| Cook, nu = 0.499, standard Q4, n = 4 ... 30 | 2.2867 ... 4.7028 | 2.2867 ... 4.7031 | < 0.01 %, except +2 % at n = 25 | OpenGeoSys |
| Cook, nu = 0.499, F-bar, n = 30 | 6.8914 | 6.8943 | +0.04 % | OpenGeoSys |

![Newton convergence](benchmarks/results/newton_convergence.png)
![Cantilever](benchmarks/results/cantilever_elastica.png)
![Nonlinear Cook's membrane](benchmarks/results/cook_nonlinear.png)

### Phase 3: small-strain phase-field fracture (AT2)

| Benchmark | Reference | This code | Error | Source |
|---|---|---|---|---|
| Homogeneous bar: d and stress | 2H/(2H + Gc/l) | equal | 2e-15 | analytical |
| Homogeneous bar: peak stress | (9/16) sqrt(E Gc/(3 l)) = 0.324760 | 0.324754 | -0.002 % | analytical |
| Crack profile, energy / Gc, h = l/5, crack on one node / in one element | 1 / 1.10 | 1.0017 / 1.1017 | +0.17 / +0.15 % | analytical; 1 + h/(2l) derived in docs/theory.md |
| d for a given history field, distorted mesh | scikit-fem | equal | < 1e-10 | cross-check |
| Notched plate, tension, no split: peak force | 0.7012 kN | 0.6979 kN | -0.5 % | Miehe et al. 2010, digitised by PhaseFieldX, **unverified** |
| the same, displacement at the peak | 0.00555 mm | 0.00565 mm | +1.8 % | as above |
| Notched plate, tension, Amor / Miehe split: peak force | 0.7012 kN | 0.6983 / 0.7118 kN | -0.4 / +1.5 % | as above |
| Notched plate, tension: surface energy of the crack per length / Gc | 1.10 | 1.097 | -0.2 % | 1 + h/(2l) |
| Notched plate, shear, Miehe split: peak force | 0.5312 kN | 0.5194 kN | -2.2 % | as above |
| the same, whole curve up to 0.0134 mm, converged passes | - | rms difference 6.9 % of the peak | see below | as above |
| the same, one-pass scheme with steps of 0.01 um | 0.5312 kN | 0.5311 kN, rms difference 1.5 % | 0.0 % | as above |
| Notched plate, shear, Amor split / no split: peak force | 0.5312 kN | 0.4728 / 0.4763 kN | -11.0 / -10.3 % | as above; the source does not state its split |

Studies on the notched plate in tension (no split, base case l = 0.015 mm, h = l/5, peak 0.6979 kN):

| Varied | Values | Change of the peak force |
|---|---|---|
| h | l/2, l/3, l/10 | +3.8 %, +1.6 %, -1.0 % |
| l | 0.03, 0.0075 mm | -8.7 %, +4.8 % |
| tolerance on d (base 1e-3) | 1e-2, 1e-4 | +1.1 %, -0.1 % |
| largest step (base 0.2 um) | 0.05 um | 0.0 % |
| one-pass scheme, step | 0.1, 0.02, 0.005 um | +10.7 %, +3.0 %, +0.9 % |

The notched plate in shear, Miehe split (base case l = 0.015 mm, h = l/5):

- **Up to crack initiation** (0.0085 mm) the curve agrees with the reference (rms 0.9 % of the peak). **After it** the converged force is lower,
  by up to 19 % at 0.0113 mm, and 21 % at the last force drop. The tolerance is not the cause: 1e-3 and 1e-4 differ by
  0.4 % rms (h = l/3), and by up to 7 % only where a sudden force drop shifts slightly.
- **Mesh:** h = l/3 and l/2 lie closer to the reference, but only because their discrete toughness is 17 % and 25 % too high. Scaled
  with sqrt(1 + h/(2l)) the three curves agree within 2 % rms, 7 % at most (right panel of the figure).
- **Scheme:** the one-pass scheme with steps of 0.01 um reproduces the whole reference curve. The difference between the converged solution and
  the reference is as large as the error of the one-pass scheme at that step. Whether the paper used this step is **not verified**.
- **Crack path:** with the Miehe and Amor splits the crack grows down to the right, into the tensile region. Without a split tension and compression
  are equivalent, and the crack takes either of the two mirrored paths, here the unphysical one. Mirroring the mesh mirrors the crack.

![1D solutions](benchmarks/results/phasefield_1d.png)
![Notched plate in tension](benchmarks/results/notched_tension.png)
![Studies in tension](benchmarks/results/fracture_studies.png)
![Notched plate in shear](benchmarks/results/notched_shear.png)
![Studies in shear](benchmarks/results/shear_studies.png)

## Limitations

- 2D, isotropic, static, dead loads, direct solver. No arc-length control: limit points cannot be passed under load control.
- Finite strain is plane strain only (plane stress follows in phase 4).
- F-bar exists for Q4 only and penalises only the volume change at the element centre. Under strong compression or
  bending on coarse meshes J can reach zero at a quadrature point and the load steps stall.
- The F-bar tangent is not symmetric in general.
- Q8 loses one order on meshes whose elements stay non-parallelogram. Q8 also converges slowly for nearly
  incompressible material; there is no mixed Q8 element.
- The linear Cook reference 23.96 comes from secondary sources. The results here point to 23.967, slightly more than the
  rounding of 23.96 allows.
- Neunteufel et al. print lambda = 40 889.8. Their results are only reproduced with 400 889.8, which is used here.
- De Souza Neto et al. (1996) was not accessible. The F-bar formulation was derived in docs/theory.md, not checked
  against the paper.
- Miehe, Hofacker & Welschinger (2010) was not accessible. The reference curves are the digitised ones of the PhaseFieldX
  project, which does not state figure, l or split. Agreement with them is a plausibility check, not a validation.
- AT2 has no elastic limit: d is about 0.04 in the whole plate at the peak load, which softens the plate and adds surface energy
  that belongs to no crack. The strength depends on l; l is a material parameter here, not a numerical one.
- The effective toughness is Gc (1 + h/(2l)), i.e. +10 % for h = l/5. It is reported, not corrected.
- With the history field d is not the minimiser of the energy. The surplus is recorded in every run; d can exceed 1
  slightly (by about 1 to 3 %) next to a crack.
- Quasi-static: at unstable growth the released energy is simply lost (about 26 % of the work in tension). The crack
  arrives in one step, its real speed is not described.
- The staggered scheme needs hundreds of passes per step while the crack grows. Shear runs therefore take long.
