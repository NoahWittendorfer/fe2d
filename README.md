# fe2d

2D nonlinear finite elements in Python, written from scratch: linear elasticity, finite-strain
hyperelasticity, phase-field fracture at small and at finite strain. Conventions: [CONVENTIONS.md](CONVENTIONS.md). Derivations:
[docs/theory.md](docs/theory.md).

## Application

![The application](docs/app.png)

    pip install -e .
    python -m fe2d_app              # opens the window
    python -m fe2d_app --shortcut   # puts a shortcut on the desktop (Windows)

Choose a shape (beam, tapered beam, plate with a hole, L-bracket, notched plate), a material, supports and loads, and press
*Calculate*. Three calculations: small deformation, large deformation, crack growth. Results: coloured stresses and displacements on the
deformed part, support forces, force-displacement curve, every load step; export as PNG, CSV and VTU (ParaView). *Examples* holds six
ready projects. Input is in mm, N, MPa and N/mm (Gc).

The application runs only on this computer: a small web server on 127.0.0.1 and a window of Chrome, Edge or the default browser. It
ends when the window is closed. `src/fe2d_app/` contains no mechanics of its own beyond load assembly and stress output;
`tests/test_app_model.py` compares it with beam theory, the exact uniaxial solution of the rubber sheet and direct calls of the solver.

## Install and run

Python 3.11+, inside a virtual environment. Tested on Windows only. The fast solver PARDISO is installed on Windows and Linux with an
x86-64 processor; elsewhere the slower SciPy solver is used:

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
    python benchmarks/rubber_sheet.py      # about 8 min
    python benchmarks/finite_strain_studies.py  # about 15 min, needs the CSV of rubber_sheet.py
    python benchmarks/rubber_length_scale.py    # about 25 min, needs the CSV of rubber_sheet.py
    python benchmarks/rubber_convergence.py     # about 2 h, about 3 min with the stored rubber_conv_*.csv
    python -m pytest -m slow             # about 5 min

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

### Phase 4: finite-strain phase-field fracture (AT2)

| Benchmark | Reference | This code | Error | Source |
|---|---|---|---|---|
| P, A of both energies and their degraded parts; force and tangent with damage | finite differences | equal | tests | analytical |
| Notched plate, strain scale e = 0.1 / 1 / 10 / 30, curve up to the peak | phase 3, Amor split | - | 0.06 / 0.6 / 4.6 / 15 % of the peak | phase 3; first order in e |
| Rubber sheet: surface energy per area / Gc, middle of the ligament | 1.100 | 1.103 | +0.3 % | 1 + h/(2l) |
| Rubber sheet: energy balance before the crack jump | 0 | - | <= 0.04 % of the work | analytical |

**Double-edge-notched rubber sheet** (SBR, 80 x 200 x 3 mm, plane stress, incompressible neo-Hookean, l = 1 mm, h = l/5). The curves are those
of Hocine et al. (2002), read from Fig. 4(b) of Arunachala et al., CMAME 410 (2023) 115982; the original was not
accessible, so they are **unverified**. mu = 0.2325 N/mm^2 and Gc = 2.159 N/mm come from the test with a = 16 mm only, with
elastic runs and Griffith's criterion. The other four rows are predictions. Rupture: force down to half of its peak.

| a [mm] | Peak force, test / FE [N] | Error | Rupture, test / FE [mm] | Error | Rupture by Griffith [mm] | Error |
|---|---|---|---|---|---|---|
| 12 | 37.51 / 36.00 | -4.0 % | 63.60 / 60.29 | -5.2 % | 66.64 | +4.8 % |
| 16 (calibration) | 33.77 / 31.01 | -8.2 % | 57.01 / 52.99 | -7.0 % | 57.01 | 0, by construction |
| 20 | 28.81 / 26.70 | -7.3 % | 54.24 / 47.73 | -12.0 % | 50.74 | -6.5 % |
| 24 | 24.99 / 22.41 | -10.3 % | 47.53 / 43.11 | -9.3 % | 46.01 | -3.2 % |
| 28 | 20.11 / 18.42 | -8.4 % | 41.77 / 38.19 | -8.6 % | 41.83 | +0.1 % |

- **The trend with a is predicted, but every sheet breaks 5 to 12 % too early,** the calibration sheet included. Gc was calibrated with
  a sharp crack; the phase-field sheet with l = 1 mm softens around the notch tip and breaks before G reaches Gc. Gc was not refitted to hide this.
- **Influence of l** (a = 28 mm, h = l/5): l = 2 / 1 / 0.5 mm breaks 18.1 / 13.2 / 8.5 % before Griffith's criterion with the discrete toughness
  Gc (1 + h/(2l)). The difference falls with l; for smaller l see the convergence study below.
- **Influence of h** (l = 1 mm): rupture at 40.57 / 39.28 / 38.20 / 37.38 mm for h = l/2, l/3, l/5, l/10. Relative to Griffith with the discrete
  toughness that is a constant 13 to 14 %, so the mesh acts through the toughness only. The good agreement of the coarse mesh with the test (41.77 mm) is accidental.
- **The test data themselves** do not have one Gc: the energy release rate at the measured rupture is 2.00, 2.16, 2.43, 2.29, 2.15 N/mm, within 11 % of the mean.
- **Not resolved:** Arunachala et al. quote 1.26 N/mm from Hocine et al. for crack initiation, about half the value found here at rupture.

**The same five sheets with l = 0.5 mm**, h = l/5, mu and Gc unchanged:

| a [mm] | Peak force, test / FE [N] | Error (l = 1 mm) | Rupture, test / FE [mm] | Error (l = 1 mm) | Against Griffith with 1.1 Gc (l = 1 mm) |
|---|---|---|---|---|---|
| 12 | 37.51 / 38.43 | +2.5 % (-4.0 %) | 63.60 / 63.15 | -0.7 % (-5.2 %) | -10.5 % (-14.5 %) |
| 16 (calibration) | 33.77 / 33.01 | -2.3 % (-8.2 %) | 57.01 / 55.17 | -3.2 % (-7.0 %) | -8.4 % (-12.0 %) |
| 20 | 28.81 / 28.40 | -1.4 % (-7.3 %) | 54.24 / 49.63 | -8.5 % (-12.0 %) | -7.3 % (-10.8 %) |
| 24 | 24.99 / 24.16 | -3.3 % (-10.3 %) | 47.53 / 45.04 | -5.2 % (-9.3 %) | -7.0 % (-11.0 %) |
| 28 | 20.11 / 19.72 | -1.9 % (-8.4 %) | 41.77 / 40.28 | -3.6 % (-8.6 %) | -8.5 % (-13.2 %) |

- All sheets break later and lie closer to the test: peak force within 3.3 %, rupture 0.7 to 8.5 % too early.
- **This is not convergence to the test.** Two errors partly cancel: the finite l lets the sheet break too early, the discrete toughness 1.1 Gc
  too late (see the convergence study below for a = 28 mm). If the sheets approach Griffith with 1.1 Gc for l -> 0 at fixed h/l, they will overshoot the test for a = 12, 16, 24 and 28 mm
  (by 2 to 11 %). l = 0.5 mm is therefore no better founded than l = 1 mm; choosing it for its agreement would be a calibration of l.

**Convergence for l -> 0**, a = 28 mm, h = l/3, tolerance 1e-4 on d, mu and Gc unchanged. Griffith's criterion with the discrete toughness
1.167 Gc gives 45.35 mm (other elastic mesh or difference in a: 45.33 to 45.41 mm).

| l [mm] | Rupture [mm] | Against Griffith | Force at u = 36 mm against the sharp crack | a_eff - a [mm] | G(a_eff) / (1.167 Gc) |
|---|---|---|---|---|---|
| 2 | 36.65 | -19.2 % | -11.6 % | 5.05 | 0.89 |
| 1 | 39.23 | -13.5 % | -6.2 % | 4.51 | 0.98 |
| 0.5 | 41.13 | -9.3 % | -3.6 % | 2.78 | 0.96 |
| 0.25 | 43.23 | -4.7 % | -2.1 % | 2.70 | 1.05 |
| 0.125 | 44.85 | -1.1 % | -1.2 % | 1.91 | 1.08 |

- **Before cracking the solution converges to the sharp crack:** halving l divides the error of the force at u = 36 mm by 1.9, 1.7, 1.7, 1.7
  (order about 0.8 in l).
- **The rupture displacement comes within 1.1 % of Griffith, but convergence to it is not shown.** The increments per halving are 2.57, 1.91, 2.10
  and 1.63 mm; the last one is three times the remaining 0.49 mm. The next halving may well overshoot.
- **Why the sheets break early:** a_eff is the length of the sharp crack with the same force at the last step before rupture. With a_eff instead of a, Griffith's
  criterion holds within about 5 % for l = 1 to 0.25 mm and 8 % for l = 0.125 mm. a_eff also contains the softening by diffuse damage, so this is a diagnosis,
  not a proof.
- **The reference is less certain than its digits.** The surface energy per area in the broken ligament (l = 1 and 0.5 mm) is 1.18 and 1.17 Gc for x = 32-37 mm, but
  1.21 Gc next to the notch (x = 29-32 mm), 3.7 % above 1 + h/(2l). With 1.21 Gc Griffith gives about 46.2 mm and l = 0.125 mm would lie 3 % below.
- **Tolerance on d:** 1e-5 instead of 1e-4 changes the rupture by at most 0.06 mm. The default 1e-3 breaks up to 0.53 mm later (l = 0.5 mm), so the rupture
  displacements computed with the default carry an error of up to 1.3 % from the tolerance.
- The sequence with h = l/5 (l = 1, 0.5, 0.25 mm: -13.1, -8.4, -3.9 %) shows the same trend. From l = 0.25 mm on the sheet breaks later than in the
  test (41.77 mm): with this Gc and this mesh ratio the agreement at l = 0.5 mm is a coincidence of two errors, as stated above.

![Rubber sheet](benchmarks/results/rubber_sheet.png)
![Rubber sheet, l = 0.5 mm](benchmarks/results/rubber_length_scale.png)
![Convergence for l -> 0](benchmarks/results/rubber_convergence.png)
![Finite-strain studies](benchmarks/results/finite_strain_studies.png)

## Limitations

- 2D, isotropic, static, dead loads, direct solver. No arc-length control: limit points cannot be passed under load control.
- Convergence of the rupture displacement to Griffith's criterion for l -> 0 is not shown. At practical l (0.5 to 1 mm) the rubber sheet breaks 8 to 13 %
  before Griffith; Gc from a sharp-crack analysis and a finite l do not match.
- Finite strain is plane strain, or plane stress for the incompressible neo-Hookean sheet only.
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
- The rubber is neo-Hookean, without the stiffening of the polymer chains at large stretch. The notches are sharp; Arunachala et al. assume a
  root radius of 1 mm. Fracture is rate-independent, real SBR is not.
- The incompressible sheet has no split: compression would also drive a crack. The volumetric split still degrades shear under
  compression, and there is no F-bar in the fracture elements, so plane strain near nu = 0.5 would lock.
- A crack starts too late from a notch that is only a slit in the mesh (d = 0 on its faces). Acrylic plate of the application (100 x 100 mm,
  a = 50 mm, plane strain, h = l/5): Griffith 0.133 mm (0.139 mm with 1.1 Gc), calculated break at 0.165 to 0.167 mm for l = 3 and 1.5 mm. With d = 1
  on the notch faces the crack starts at about 0.135 to 0.14 mm. The application and the benchmarks use the undamaged slit.
- The application has five fixed shapes, one part, one material, and crack growth only with prescribed displacements. A rubber sheet in the
  application is incompressible.
- At very large strain the staggered scheme can fail after the peak: the notched plate at e = 30 (16 % mean strain) stops at 85 % of its peak force, where
  broken elements are stretched by a factor of several hundred. `RunFailed` keeps the results up to that point.

## License

[MIT](LICENSE), copyright 2026 Noah Wittendorfer. Exceptions in `benchmarks/reference/`:

- `miehe2010_*_phasefieldx.csv` come from [PhaseFieldX](https://github.com/CastillonMiguel/phasefieldx), MIT, copyright 2023 Miguel Castillón
  ([licence text](benchmarks/reference/LICENSE-PhaseFieldX.txt)).
- `hocine2002_dent_arunachala2023.csv` holds measured values of Hocine et al. (2002), read from a figure of Arunachala et al. (2023), see above.
  Cite these papers if you use the data.

The dependencies are installed separately and have their own licences, for example gmsh (AGPL) and Intel MKL (used by pypardiso).
