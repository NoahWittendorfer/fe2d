# Theory

Symbols match the code. Batched arrays carry the element index `e` and the quadrature
point index `q` in front of the indices written here.

| Symbol | Code | Meaning |
|---|---|---|
| $N_a$, $N_{a,J}$ | `N[q,a]`, `dNdX[e,q,a,J]` | shape function, gradient with respect to $X_J$ |
| $H_{iJ}$ | `H` | displacement gradient $\partial u_i/\partial X_J$ |
| $P_{iJ}$, $A_{iJkL}$ | `P`, `A` | stress and tangent $\partial P_{iJ}/\partial H_{kL}$ |
| $\mathrm dV$ | `dV[e,q]` | $`\det\mathbf J\; w_q\; t`$ |
| $\lambda^*, \mu$ | `lam_star`, `mu` | in-plane Lamé constants |

# Phase 1: linear elasticity

## Strong and weak form

Find $\mathbf u$ with $\mathbf u=\bar{\mathbf u}$ on $\Gamma_D$ and

```math
\sigma_{ij,j} + b_i = 0 \ \text{in } \Omega, \qquad \sigma_{ij} n_j = \bar t_i \ \text{on } \Gamma_N, \qquad
   \sigma_{ij} = C_{ijkl}\,\varepsilon_{kl}, \quad \varepsilon_{ij} = \tfrac12 (u_{i,j}+u_{j,i}).
```

Multiply by a test function $\delta u_i$ that vanishes on $\Gamma_D$, integrate by parts and insert the
traction condition:

```math
\int_\Omega \delta u_{i,j}\,\sigma_{ij}\,\mathrm dV
   = \int_\Omega \delta u_i\, b_i\,\mathrm dV + \int_{\Gamma_N} \delta u_i\,\bar t_i\,\mathrm dA
   \qquad \forall\,\delta\mathbf u.
```

Because $\boldsymbol\sigma$ is symmetric, $\delta u_{i,j}\sigma_{ij}=\delta\varepsilon_{ij}\sigma_{ij}$. The code
keeps the full gradient. The same kernel then serves phase 2, where $\mathbf P$ is not symmetric.

## Material

```math
C_{ijkl} = \lambda^*\delta_{ij}\delta_{kl} + \mu(\delta_{ik}\delta_{jl}+\delta_{il}\delta_{jk}),\qquad
   \lambda = \frac{E\nu}{(1+\nu)(1-2\nu)},\quad \mu=\frac{E}{2(1+\nu)}.
```

*Plane strain:* $\varepsilon_{33}=0$, so $\lambda^*=\lambda$ and $\sigma_{33}=\lambda(\varepsilon_{11}+\varepsilon_{22})$.

*Plane stress:* $\sigma_{33}=\lambda(\varepsilon_{11}+\varepsilon_{22}+\varepsilon_{33})+2\mu\varepsilon_{33}=0$ gives
$\varepsilon_{33}=-\frac{\lambda}{\lambda+2\mu}(\varepsilon_{11}+\varepsilon_{22})$. Inserted into $\sigma_{11},\sigma_{22}$:

```math
\lambda^* = \lambda - \frac{\lambda^2}{\lambda+2\mu} = \frac{2\lambda\mu}{\lambda+2\mu}.
```

## Discretisation

Isoparametric elements: $X_J=\sum_a N_a(\boldsymbol\xi)X_{aJ}$ and $u_i=\sum_a N_a u_{ai}$. With
$J_{Jr}=\partial X_J/\partial\xi_r$,

```math
N_{a,J} = \frac{\partial N_a}{\partial\xi_r}\,(\mathbf J^{-1})_{rJ}, \qquad H_{iJ}=\sum_a u_{ai}N_{a,J}.
```

Inserting $`\delta u_i=\sum_a N_a\,\delta u_{ai}`$ into the weak form gives

```math
f^{int}_{ai}=\int P_{iJ}N_{a,J}\,\mathrm dV,\qquad
   f^{ext}_{ai}=\int N_a b_i\,\mathrm dV+\int_{\Gamma_N}N_a\bar t_i\,\mathrm dA, \qquad
   K_{ai\,bk}=\frac{\partial f^{int}_{ai}}{\partial u_{bk}}=\int N_{a,J}A_{iJkL}N_{b,L}\,\mathrm dV.
```

In phase 1 $\mathbf P=\boldsymbol\sigma$, $\mathbf A=\mathbf C$ and the problem is linear, so
$\mathbf K\mathbf u=\mathbf f^{ext}$.

**B-matrix form.** With $\boldsymbol\varepsilon^V=(\varepsilon_{11},\varepsilon_{22},2\varepsilon_{12})^T$ and

```math
\mathbf B_a=\begin{pmatrix}N_{a,1}&0\\0&N_{a,2}\\N_{a,2}&N_{a,1}\end{pmatrix},
```

the minor symmetries of $\mathbf C$ give $`\mathbf K_{ab}=\int\mathbf B_a^T\mathbf C^V\mathbf B_b\,\mathrm dV`$. This is the same
matrix (`test_element_stiffness_equals_B_matrix_form`).

## Quadrature

| Element | Stiffness | Loads, error norms |
|---|---|---|
| T3 | 1 point (exact: constant integrand) | 4 x 4 collapsed Gauss |
| Q4 | 2 x 2 | 4 x 4 |
| Q8 | 3 x 3 | 5 x 5 |

On non-affine quadrilaterals $N_{a,J}N_{b,L}\det\mathbf J$ is a rational function, so no Gauss rule is
exact. The patch test only needs $`\int N_{a,J}\,\mathrm dV`$. There $\det\mathbf J$ cancels the denominator, the
integrand is a polynomial and the rules above are exact, also for curved Q8 edges.

## Dirichlet conditions and reactions

Split the DOFs into free $F$ and prescribed $D$:

```math
\mathbf K_{FF}\mathbf u_F=\mathbf f_F-\mathbf K_{FD}\bar{\mathbf u},\qquad
   \mathbf R=\mathbf K\mathbf u-\mathbf f^{ext}.
```

$\mathbf R_F=\mathbf 0$, and $\mathbf R_D$ are the reactions acting on the body.

## Convergence

For a smooth solution and complete polynomials of degree $p$ (T3, Q4: $p=1$, Q8: $p=2$)

```math
|\mathbf u-\mathbf u_h|_{H^1}\le C h^{p},\qquad \|\mathbf u-\mathbf u_h\|_{L^2}\le C h^{p+1}.
```

The $L^2$ result (Aubin-Nitsche) also needs $H^2$ regularity of the dual problem. A corner between Dirichlet
and Neumann edges can violate it, so the test with tractions only requires the $H^1$ order.

**Q8 on distorted meshes.** On a bilinearly mapped element, optimal order requires the reference space to
contain all of $Q_p$. Q8 contains $Q_1$ and $P_2$ but not $\xi^2\eta^2\in Q_2$, so on meshes whose elements stay
non-parallelogram the orders drop to 2 ($L^2$) and 1 ($H^1$). If a mesh is refined by joining edge midpoints, the
elements approach parallelograms and orders 3 and 2 return. Source: Arnold, Boffi and Falk, *Approximation by
quadrilateral finite elements*, Math. Comp. 71 (2002) 909-922 (read in the arXiv version math/0005036).

**Corner singularity (Cook's membrane).** Near a clamped-free corner of angle $\omega$, $\mathbf u\sim r^{\alpha}$
with the smallest root of

```math
\sin^2(\alpha\omega)=\frac{(\kappa+1)^2}{4\kappa}-\frac{\alpha^2}{\kappa}\sin^2\omega,\qquad
   \kappa=\frac{3-\nu}{1+\nu}\ \text{(plane stress)}.
```

At $(0,44)$, $\omega=90^\circ+\arctan(16/48)=108.4^\circ$ and $\nu=1/3$ give $\alpha=0.677$. On uniform
meshes the $H^1$ error is limited to $O(h^{\alpha})$ and the energy error to $O(h^{2\alpha})=O(h^{1.35})$ for every $p$.
Q8 shows this order on the meshes used. T3 and Q4 still show about 1.8, because their regular error part dominates.
The formula is from Williams, J. Appl. Mech. 19 (1952) 526-528, quoted from memory; the paper itself was not read.

# Phase 2: finite-strain hyperelasticity

| Symbol | Code | Meaning |
|---|---|---|
| $F_{iJ}=\delta_{iJ}+u_{i,J}$, $J=\det\mathbf F$ | `F`, `det(F)` | deformation gradient, volume ratio |
| $G_{iJ}=F^{-1}_{Ji}$ | `G`, `inverse_transpose(F)` | $\mathbf F^{-T}$ |
| $\mathbf P=\partial W/\partial\mathbf F$, $\mathbf A=\partial\mathbf P/\partial\mathbf F$ | `P`, `A` | first Piola-Kirchhoff stress, tangent |
| $J_0$, $r=(J_0/J)^{1/2}$, $\bar{\mathbf F}=r\mathbf F$ | `F_0`, `r` | F-bar quantities |
| $t$ | `t` | load factor (thickness is `thickness`) |

## Weak form (total Lagrangian)

All integrals are over the reference configuration. With dead tractions $\bar{\mathbf T}$ per undeformed area

```math
R(\mathbf u;\delta\mathbf u)=\int_{\Omega_0} \delta u_{i,J}\,P_{iJ}\,\mathrm dV
   -\int_{\Omega_0}\delta u_i B_i\,\mathrm dV-\int_{\Gamma_N}\delta u_i\bar T_i\,\mathrm dA=0 .
```

This is the stationarity condition of $`\Pi(\mathbf u)=\int W(\mathbf F)\,\mathrm dV-\Pi_{ext}(\mathbf u)`$.

**Linearisation.** $\Delta F_{kL}=\Delta u_{k,L}$ and dead loads do not depend on $\mathbf u$, so

```math
\mathrm DR[\Delta\mathbf u]=\int \delta u_{i,J}\,A_{iJkL}\,\Delta u_{k,L}\,\mathrm dV,\qquad
   f^{int}_{ai}=\int P_{iJ}N_{a,J}\,\mathrm dV,\quad K_{ai\,bk}=\int N_{a,J}A_{iJkL}N_{b,L}\,\mathrm dV .
```

This is the phase 1 kernel with $(\boldsymbol\sigma,\mathbf C)$ replaced by $(\mathbf P,\mathbf A)$.

**Material and geometric part.** With $\mathbf P=\mathbf F\mathbf S$ and $`\mathbb C=2\,\partial\mathbf S/\partial\mathbf C`$

```math
A_{iJkL}=\underbrace{F_{iI}\,\mathbb C_{IJKL}\,F_{kK}}_{\text{material}}+\underbrace{\delta_{ik}S_{JL}}_{\text{geometric}} .
```

The code computes $\mathbf A$ directly, which contains both (`test_tangent_is_material_plus_geometric_part`).

## Materials (plane strain, $F_{33}=1$)

$F_{33}=1$ gives $I_1=F_{iJ}F_{iJ}+1$ and $J=\det$ of the in-plane part. Two derivatives are needed:

```math
\frac{\partial J}{\partial F_{iJ}}=J\,G_{iJ},\qquad \frac{\partial G_{iJ}}{\partial F_{kL}}=-G_{iL}G_{kJ}.
```

**`NeoHookean`:** $W=\frac\mu2(I_1-3-2\ln J)+\frac\lambda2(\ln J)^2$

```math
\mathbf P=\mu(\mathbf F-\mathbf G)+\lambda\ln J\,\mathbf G,\qquad
   A_{iJkL}=\mu\,\delta_{ik}\delta_{JL}+\lambda\,G_{iJ}G_{kL}+(\mu-\lambda\ln J)\,G_{iL}G_{kJ}.
```

**`NeoHookeanSplit`:** $W=\frac\mu2(J^{-2/3}I_1-3)+U(J)$, $U=\frac K2(J-1)^2$. With $m=\mu J^{-2/3}$

```math
\mathbf P=m\Big(\mathbf F-\frac{I_1}{3}\mathbf G\Big)+JU'\,\mathbf G,
```

```math
A_{iJkL}=m\Big[\delta_{ik}\delta_{JL}-\frac23(F_{iJ}G_{kL}+G_{iJ}F_{kL})+\frac{2I_1}{9}G_{iJ}G_{kL}
   +\frac{I_1}{3}G_{iL}G_{kJ}\Big]+(JU')'J\,G_{iJ}G_{kL}-JU'\,G_{iL}G_{kJ}.
```

Both reduce to Hooke's law with the same $\mu$ and $\lambda=K-\frac23\mu$ at $\mathbf F=\mathbf I$. The split version is needed
for the published F-bar benchmark and for the tension-compression split in phase 4.

**Simple shear** $`\mathbf F=\mathbf I+\gamma\,\mathbf e_1\otimes\mathbf e_2`$: $J=1$ and
$\boldsymbol\sigma=\mu(\mathbf F\mathbf F^T-\mathbf I)$, so $\sigma_{12}=\mu\gamma$, $\sigma_{11}=\mu\gamma^2$,
$\sigma_{22}=\sigma_{33}=0$ for `NeoHookean`. `NeoHookeanSplit` differs by a hydrostatic stress.

## Volumetric locking and the F-bar element

For $\lambda/\mu\to\infty$ every quadrature point enforces $J\approx1$. Q4 with 2 x 2 points has four constraints per element
but on average only two DOFs, so it locks. F-bar (de Souza Neto et al. 1996) enforces one constraint per element: the stress is
evaluated with

```math
\bar{\mathbf F}=r\,\mathbf F,\qquad r=\Big(\frac{J_0}{J}\Big)^{1/2},\qquad \det\bar{\mathbf F}=J_0,
```

$J_0$ at the element centre. In 3D the exponent is $1/3$. In plane strain it is $1/2$, applied to the in-plane part only, because
$F_{33}$ must stay 1.

**Residual.** The method uses the Cauchy stress $\boldsymbol\sigma(\bar{\mathbf F})$ in the standard spatial virtual work,
$`f_{ai}=\int\sigma_{ij}(\bar{\mathbf F})\,N_{a,j}\,J\,\mathrm dV`$. With $\boldsymbol\sigma(\bar{\mathbf F})=\bar{\mathbf P}\bar{\mathbf F}^T/J_0$,
$`N_{a,j}=N_{a,J}F^{-1}_{Jj}`$ and $`\bar{\mathbf F}^T\mathbf F^{-T}=r\mathbf I`$, the integrand is
$`\frac{J}{J_0}r\,\bar P_{iJ}N_{a,J}`$, and $J/J_0=r^{-2}$:

```math
f_{ai}=\int \frac1r\,\bar P_{iJ}\,N_{a,J}\,\mathrm dV,\qquad \bar{\mathbf P}=\mathbf P(\bar{\mathbf F}).
```

**Tangent.** $\Delta r/r=\frac12(\mathbf G_0:\Delta\mathbf F_0-\mathbf G:\Delta\mathbf F)$ and
$`\Delta\bar{\mathbf F}=r\Delta\mathbf F+\Delta r\,\mathbf F`$ give

```math
K_{ai\,bk}=\int N_{a,J}\bar A_{iJkL}N_{b,L}\,\mathrm dV+\int N_{a,J}Q_{iJ}\,(g^0_{bk}-g_{bk})\,\mathrm dV,
```

```math
\mathbf Q=\frac{1}{2r}(\bar{\mathbf A}:\bar{\mathbf F}-\bar{\mathbf P}),\qquad g_{bk}=N_{b,L}G_{kL}.
```

The second term is not symmetric in general, so an unsymmetric solver is required.

**Special case: F-bar equals Q1P0.** Let $W=\frac\mu2\mathbf F:\mathbf F+U(J)$, which includes `NeoHookean` with
$U=\frac\lambda2(\ln J)^2-\mu\ln J$. Then $`\bar{\mathbf P}/r=\mu\mathbf F+U'(J_0)\,J\,\mathbf G`$. In a Q4 element $J\det\mathbf J$ is the Jacobian
determinant of the current element, which is linear in $\boldsymbol\xi$, so $`\int J\,\mathrm dV=J_0V`$ holds exactly and

```math
\int U'(J_0)\,J\,G_{iJ}N_{a,J}\,\mathrm dV=U'(J_0)\frac{\partial}{\partial u_{ai}}\int J\,\mathrm dV
   =\frac{\partial}{\partial u_{ai}}\,V\,U(J_0).
```

F-bar is then the mean-dilatation element Q1P0 with the potential $`\int\frac\mu2\mathbf F:\mathbf F\,\mathrm dV+VU(J_0)`$, and its tangent
is symmetric (`test_fbar_equals_mean_dilatation_element`). For `NeoHookeanSplit` the isochoric part depends on $J$, and the tangent
is not symmetric.

**Limitation.** Only $J_0$ is penalised. Under strong compression or bending on coarse meshes $J$ at a quadrature point can reach
zero without resistance, and the load steps stall.

## Newton-Raphson with adaptive load steps

For the load factor $t\in(0,1]$ solve $`\mathbf R(\mathbf u)=\mathbf f^{int}(\mathbf u)-t\,\mathbf f^{ext}=\mathbf 0`$ on the free DOFs with
$`\mathbf u_D=t\,\bar{\mathbf u}`$:

```math
\mathbf K_{FF}\Delta\mathbf u_F=-\mathbf R_F-\mathbf K_{FD}\Delta\mathbf u_D,\qquad \mathbf u\leftarrow\mathbf u+s\,\Delta\mathbf u.
```

- **Convergence:** $`\|\mathbf R_F\|\le 10^{-9}\max(\|t\mathbf f^{ext}\|,\|\mathbf f^{int}\|)`$. For $\nu=0.499$ round-off limits the
  relative residual to about $10^{-11}$.
- **First iteration:** carries all of $\Delta\mathbf u_D$ and is taken in full ($s=1$).
- **Line search:** $\mathcal G(s)=\Delta\mathbf u\cdot\mathbf R(\mathbf u+s\Delta\mathbf u)$ is the slope of $\Pi$ along the search direction. $s=1$ is
  accepted if $`|\mathcal G(1)|\le0.8\,|\mathcal G(0)|`$. Otherwise a root of $\mathcal G$ is located by regula falsi. $s$ is halved first while
  any $J\le0$.
- **Cutback:** the step is halved if $J\le0$ after the first iteration, on a singular tangent, or after 15 iterations. It grows by 1.5
  after at most 6 iterations.

Near the solution $s=1$, and the consistent tangent gives $`\|\mathbf R_{n+1}\|\le C\|\mathbf R_n\|^2`$.

## Cantilever and elastica

With $k=PL^2/(EI)$ and arc length $s\in[0,1]$

```math
\theta''=-k\cos\theta,\quad\theta(0)=0,\ \theta'(1)=0,\qquad \frac vL=\int_0^1\sin\theta\,\mathrm ds,\quad 1-\frac uL=\int_0^1\cos\theta\,\mathrm ds.
```

For $\nu=0$: $\lambda=0$, $\mu=E/2$ and $I=h^3/12$ per unit thickness. The elastica neglects axial strain, shear strain and the nonlinear stress-strain
relation. Bending strains are of order $h/L$. The effects linear in them cancel over the symmetric cross-section, so the solid
differs from the elastica by $O((h/L)^2)$, as observed.

# Phase 3: phase-field model of brittle fracture, small strain

| Symbol | Code | Meaning |
|---|---|---|
| $d\in[0,1]$ | `d` | phase field, 0 intact, 1 broken |
| $`\boldsymbol\varepsilon=\mathrm{sym}\,\mathbf H`$ | `eps`, `H` in `materials/split.py` | strain; there `H` is the displacement gradient |
| $\psi^\pm,\ \boldsymbol\sigma^\pm,\ \mathbf C^\pm$ | `plus(H)`, `minus(H)` | degraded and undegraded part of the energy, stress, tangent |
| $g(d)=(1-d)^2+k$ | `g(d)` | degradation, $k=10^{-7}$ keeps the stiffness matrix regular |
| $\mathcal H$ | `H` in `phasefield.py` and `staggered.py` | history field at the quadrature points |
| $G_c,\ l$ | `Gc`, `l` | fracture toughness, length scale |

## Energy functional

Griffith's crack energy $`\int_\Gamma G_c\,\mathrm dA`$ is replaced by a volume integral (AT2 regularisation):

```math
E(\mathbf u,d)=\int_\Omega \big[g(d)\,\psi^+(\boldsymbol\varepsilon)+\psi^-(\boldsymbol\varepsilon)\big]\mathrm dV
   +\int_\Omega G_c\,\gamma\,\mathrm dV,\qquad \gamma=\frac{d^2}{2l}+\frac l2|\nabla d|^2 .
```

**Weak form.** Stationarity with respect to $\mathbf u$ and $d$:

```math
\int \delta u_{i,J}\,(g\,\sigma^+_{iJ}+\sigma^-_{iJ})\,\mathrm dV=0,\qquad
   \int \Big[G_c\Big(\frac{d\,\delta d}{l}+l\,\nabla d\cdot\nabla\delta d\Big)-2(1-d)\,\psi^+\,\delta d\Big]\mathrm dV=0 .
```

**Irreversibility.** $\psi^+$ in the second equation is replaced by the history field
$\mathcal H(\mathbf X,t)=\max_{\tau\le t}\psi^+(\boldsymbol\varepsilon(\mathbf X,\tau))$ (Miehe et al. 2010). Then $d$ does not decrease on unloading.
With $\mathcal H\neq\psi^+$ the equation is no longer the derivative of $E$, see *Energy balance*.

## Discretisation

$\mathbf u$ and $d$ use the same shape functions. For fixed $\mathbf u$ the second equation is linear in $d$:

```math
K^d_{ab}=\int\Big[\Big(\frac{G_c}{l}+2\mathcal H\Big)N_aN_b+G_c\,l\,N_{a,J}N_{b,J}\Big]\mathrm dV,\qquad f^d_a=\int 2\mathcal H\,N_a\,\mathrm dV .
```

For fixed $d$ the first equation has the phase 1 kernel with $`\mathbf C\to g\,\mathbf C^++\mathbf C^-`$. Without a split it is linear. With a split
it is piecewise linear and is solved with Newton's method. Both matrices are symmetric positive definite.

## Energy splits (plane strain, $\varepsilon_{33}=0$)

| Split | $\psi^+$ |
|---|---|
| none | $`\psi=\frac\lambda2\mathrm{tr}^2\boldsymbol\varepsilon+\mu\,\boldsymbol\varepsilon:\boldsymbol\varepsilon`$ |
| Amor | $`\frac K2\langle\mathrm{tr}\,\boldsymbol\varepsilon\rangle_+^2+\mu\,\mathbf e:\mathbf e`$, with $K=\lambda+\frac23\mu$ and the 3D deviator $\mathbf e$ |
| Miehe | $`\frac\lambda2\langle\mathrm{tr}\,\boldsymbol\varepsilon\rangle_+^2+\mu\sum_a\langle\varepsilon_a\rangle_+^2`$ with the principal strains $\varepsilon_a$ |

Without a split, compressed material cracks too. With the Amor split volumetric compression is carried by the crack, but shear on it is not.
With the Miehe split, material whose principal strains are all negative does not degrade.

**Tangent of the Miehe split.** With $`\mathbf D=(\boldsymbol\varepsilon-\frac12\mathrm{tr}\,\boldsymbol\varepsilon\,\mathbf I)/\varrho`$, $\varrho=(\varepsilon_1-\varepsilon_2)/2$,
$\mathbf M_{1,2}=\frac12(\mathbf I\pm\mathbf D)$, $h_a=1$ for $\varepsilon_a\ge0$ and 0 otherwise:

```math
\frac{\partial\boldsymbol\varepsilon^+}{\partial\boldsymbol\varepsilon}=\sum_a h_a\mathbf M_a\otimes\mathbf M_a
   +\theta\Big(\mathbb I^{sym}-\sum_a\mathbf M_a\otimes\mathbf M_a\Big),\qquad
   \theta=\frac{\langle\varepsilon_1\rangle_+-\langle\varepsilon_2\rangle_+}{\varepsilon_1-\varepsilon_2} .
```

The first term changes the eigenvalues, the second rotates the principal axes.

## Staggered solution

$E$ is convex in $\mathbf u$ and in $d$ separately, but not in both together. Each displacement step therefore alternates:

1. $\mathcal H=\max(\mathcal H_n,\psi^+(\mathbf u))$, solve $\mathbf K^d\mathbf d=\mathbf f^d$,
2. one Newton iteration for $\mathbf R(\mathbf u;\mathbf d)=\mathbf 0$.

- **Converged** if $\max_a|\Delta d_a|\le10^{-3}$ between two passes and $`\|\mathbf R_F\|\le10^{-6}\|\mathbf R\|`$. A relative residual of the
  phase-field equation is not suitable: $\mathcal H$ inside a crack is so large that it hides the error at the crack tip.
- **History:** $\mathcal H_n$ comes from the last accepted step, so iterates never enter it.
- **Step size:** a step is rejected and cut to a quarter if the surface energy grows by more than $2lG_c$, i.e. the crack by about $2l$.
  At the minimum step any growth is accepted, because no step is small enough for an unstable crack.
- **One-pass scheme** (Miehe et al. 2010): $d$ is computed once per step from $\mathcal H_n$. $d$ lags behind $\mathbf u$, so the steps must be small.

## One-dimensional solutions

**Homogeneous bar** ($\nu=0$, $\mathcal H=\frac12E\varepsilon^2$):

```math
d=\frac{2\mathcal H}{2\mathcal H+G_c/l},\qquad \sigma=(1-d)^2E\varepsilon,\qquad
   \sigma_c=\frac9{16}\sqrt{\frac{EG_c}{3l}}\ \text{ at }\ \varepsilon_c=\sqrt{\frac{G_c}{3lE}},\ d=\frac14 .
```

$l$ is therefore a material parameter: it sets the strength. AT2 has no elastic limit, $d\gt 0$ from the first load on.

**Crack.** For $\mathcal H=0$ outside $x=0$: $d=e^{-|x|/l}$, and $`\int G_c\gamma\,\mathrm dx=G_c`$.

**Discrete toughness.** $d=1$ at a single node gives $G_c(1+O(h^2/l^2))$. A crack that forms by itself localises the strain in one element row,
where $d\approx1$ over the whole width $h$. The term $d^2/(2l)$ adds $h/(2l)$:

```math
G_c^{num}=G_c\Big(1+\frac h{2l}\Big) .
```

For $h=l/5$ the discrete toughness is 10 % too high. If $l$ is small compared to the plate, linear fracture mechanics applies: a crack of
given length grows at $u,F\propto\sqrt{G_c}$, which gives up to 5 % in both. After the peak the force falls steeply, so the same shift in $u$
changes $F(u)$ much more (24 % between $h=l/2$ and $h=l/5$ in the shear benchmark). Divided by $\sqrt{1+h/(2l)}$, the curves $F(u)$ for
$`h=l/2,\,l/3,\,l/5`$ agree within 2 % rms and 7 % at most (`shear_studies.py`). $G_c$ is not corrected for this in the benchmarks.

**One-pass scheme.** $d$ lags one step behind $u$. The crack grows too slowly and the force is overestimated, by an amount that vanishes with
the step size. The error is largest during crack growth, not at the peak.

**Background damage.** Since AT2 has no elastic limit, the intact plate has $d_0=\eta/(1+\eta)$ with $\eta=2\mathcal Hl/G_c$. In the notched
plate $d_0\approx0.04$ at the peak load. Over the plate height $L=1$ mm this adds $`G_cL\,d_0^2/(2l)\approx0.05\,G_c`$ per crack length to the total
surface energy. The crack energy is therefore measured with $\mathcal H$ kept only in the broken elements.

## Energy balance

External work by the trapezoidal rule, $W_{n+1}=W_n+\frac12(F_n+F_{n+1})(t_{n+1}-t_n)$, against elastic and surface energy. Testing the
phase-field equation with $\dot d$ gives the rate of the surface energy, and equilibrium gives $\dot W$:

```math
\dot E_s=\int2(1-d)\,\mathcal H\,\dot d\,\mathrm dV,\qquad
   \dot W-\dot E_{el}=\int2(1-d)\,\psi^+\,\dot d\,\mathrm dV .
```

```math
\Rightarrow\quad \dot W-\dot E_{el}-\dot E_s=-\int2(1-d)\,(\mathcal H-\psi^+)\,\dot d\,\mathrm dV=:-\dot E_{\mathcal H}\le0 .
```

- **Before the crack grows** $\mathcal H=\psi^+$ and the gap $W-E_{el}-E_s$ is zero up to the trapezoidal rule.
- **Stable growth:** where $\psi^+$ has dropped but $d$ still grows, the history field spends more surface energy than the elastic energy
  releases. The gap becomes slightly negative. This is a property of the model, not a numerical error: with the recorded term
  $E_{\mathcal H}$ (`history`) the balance closes.
- **Crack jump:** no quasi-static equilibrium path exists. The released energy exceeds the surface energy (in reality it becomes kinetic
  energy), and $W-E_{el}-E_s+E_{\mathcal H}$ increases by a positive amount.

# Phase 4: phase-field fracture at finite strain

## Energy functional

The functional of phase 3 in the reference configuration, with $W(\mathbf F)$ in place of $\psi(\boldsymbol\varepsilon)$:

```math
E(\mathbf u,d)=\int_{\Omega_0}\big[g(d)\,W^+(\mathbf F)+W^-(\mathbf F)\big]\mathrm dV+\int_{\Omega_0}G_c\,\gamma(d,\nabla_{\!X}d)\,\mathrm dV .
```

$G_c$ is an energy per undeformed area and $l$ a length in the undeformed body. With $\mathbf P=g\mathbf P^++\mathbf P^-$ and
$\mathbf A=g\mathbf A^++\mathbf A^-$ the weak form, the phase-field equation, the element kernel, the history field
$\mathcal H=\max W^+$ and the energy balance keep their form. The code is therefore the same (`PhaseFieldFracture`, `StaggeredSolver`);
only the material differs.

Two things are new in the solver. A Newton step is halved until $J$ stays above a tenth of its old value at every quadrature
point (the crack jump drives broken elements towards $J=0$); the prescribed displacement is then not reached and the iterate does not
count as converged. $\mathbf A$ can be indefinite (geometric stiffness), so $\mathbf K$ is
factorised as $\mathbf L\mathbf D\mathbf L^T$ instead of by Cholesky.

## Plane strain: volumetric split (`VolumetricSplit`)

```math
W^+=\tfrac\mu2(J^{-2/3}I_1-3)+\tfrac K2\langle J-1\rangle_+^2,\qquad W^-=\tfrac K2\langle J-1\rangle_-^2 .
```

*Why this split.*
- $J\lt 1$ is a volume decrease at any strain, so $W^-$ is objective and needs no eigenvalues. Stress and tangent are those of `NeoHookeanSplit`,
  with $K$ replaced by 0 for $W^+$ where $J\lt 1$.
- With $`J-1\to\mathrm{tr}\,\boldsymbol\varepsilon`$ and $`\frac\mu2(J^{-2/3}I_1-3)\to\mu\,\mathbf e:\mathbf e`$ it reduces to the Amor split of phase 3.
- A split in the principal stretches (the analogue of the Miehe split) fails for nearly incompressible material: in uniaxial tension the two
  transverse stretches are below 1. Their energy would stay undegraded and the crack faces would keep transmitting stress.

*Limits.* As with the Amor split, a crack carries volumetric compression but no shear, and shear under compression still drives it.

## Plane stress: incompressible sheet (`IncompressibleSheet`)

$`W=\frac\mu2(I_1-3)-p\,(\det\mathbf F-1)`$ in three dimensions. With the in-plane determinant $J$, incompressibility gives $F_{33}=1/J$. The
pressure follows from $`P_{33}=\mu F_{33}-p\,J=0`$, i.e. $p=\mu J^{-2}$. Inserted, only the in-plane part remains:

```math
W=\tfrac\mu2(\mathbf F:\mathbf F+J^{-2}-3),\qquad \mathbf P=\mu(\mathbf F-J^{-2}\mathbf G),\qquad
   A_{iJkL}=\mu\big[\delta_{ik}\delta_{JL}+J^{-2}(2G_{iJ}G_{kL}+G_{iL}G_{kJ})\big] .
```

- The constraint is satisfied exactly by the thickness, without a large bulk modulus. There is no volumetric locking and no local iteration.
- There is no volumetric energy, so the volumetric split degrades everything: $W^+=W$. If $g$ multiplies the whole energy, $p$ is
  degraded with it and $F_{33}=1/J$ does not depend on $d$.
- The sheet has no resistance to closing cracks. It is meant for tension.
- Small strain: Hooke's law in plane stress with $\nu=\frac12$, i.e. the 2D law without split and $\lambda\to2\mu$.

## Small-strain limit

With $\mathbf u\to\epsilon\mathbf u$ the energy scales with $\epsilon^2$. If $G_c$ is scaled with $\epsilon^2$ too, $d$ does not depend on $\epsilon$ to leading
order, and the scaled force converges to the phase 3 result with an error $O(\epsilon)$. This is tested up to the peak force. The jump after
it starts where equilibrium is only just lost, so its load step may differ by one.

## Calibration and Griffith's criterion for the rubber sheet

At fixed displacement the energy release rate of the elastic sheet with two notches of length $a$ is

```math
G(a,u)=-\frac1{2t}\frac{\partial U(a,u)}{\partial a} .
```

$U$ and $G$ are proportional to $\mu$. So $\mu$ follows from one loading curve and $G_c=G(a,u_c)$ from the rupture displacement $u_c$ of the same
test, without any phase-field run. The phase-field result can then be compared with the experiment and with Griffith's criterion $G(a,u)=G_c$.

The two criteria agree only for $l$ small against $a$ and the ligament. For finite $l$ the AT2 sheet softens around the notch tip before the
crack grows and breaks earlier. The discretisation acts the other way, through the discrete toughness $G_c(1+h/(2l))$. Studies
of $l$ are therefore compared with Griffith's criterion for the discrete toughness.
