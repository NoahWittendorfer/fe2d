# fe2d

2D nonlinear finite elements in Python, written from scratch: linear elasticity (done), finite-strain
hyperelasticity, phase-field fracture (planned). Conventions: [CONVENTIONS.md](CONVENTIONS.md). Derivations:
[docs/theory.md](docs/theory.md).

## Install and run

Python 3.11+, also on Windows, inside a virtual environment:

    pip install -r requirements.txt
    python -m pytest                     # fast tests
    python benchmarks/mms.py             # plot and CSV in benchmarks/results/
    python benchmarks/cook_linear.py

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

## Limitations

- 2D only, small strains, isotropic material, static loads, direct solver.
- Q8 loses one order on meshes whose elements stay non-parallelogram.
- Standard displacement elements: they lock for nearly incompressible material (phase 2 adds a remedy).
- The Cook reference 23.96 comes from secondary sources. The primary paper was not accessible. The results here
  point to 23.967, slightly more than the rounding of 23.96 allows.
