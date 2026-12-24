# Theory

Symbols match the code. Batched arrays carry the element index `e` and the quadrature
point index `q` in front of the indices written here.

| Symbol | Code | Meaning |
|---|---|---|
| $N_a$, $N_{a,J}$ | `N[q,a]`, `dNdX[e,q,a,J]` | shape function, gradient with respect to $X_J$ |
| $H_{iJ}$ | `H` | displacement gradient $\partial u_i/\partial X_J$ |
| $P_{iJ}$, $A_{iJkL}$ | `P`, `A` | stress and tangent $\partial P_{iJ}/\partial H_{kL}$ |
| $\mathrm dV$ | `dV[e,q]` | $\det\mathbf J\; w_q\; t$ |
| $\lambda^*, \mu$ | `lam_star`, `mu` | in-plane Lamé constants |

# Phase 1: linear elasticity

## Strong and weak form

Find $\mathbf u$ with $\mathbf u=\bar{\mathbf u}$ on $\Gamma_D$ and

$$ \sigma_{ij,j} + b_i = 0 \ \text{in } \Omega, \qquad \sigma_{ij} n_j = \bar t_i \ \text{on } \Gamma_N, \qquad
   \sigma_{ij} = C_{ijkl}\,\varepsilon_{kl}, \quad \varepsilon_{ij} = \tfrac12 (u_{i,j}+u_{j,i}). $$

Multiply by a test function $\delta u_i$ that vanishes on $\Gamma_D$, integrate by parts and insert the
traction condition:

$$ \int_\Omega \delta u_{i,j}\,\sigma_{ij}\,\mathrm dV
   = \int_\Omega \delta u_i\, b_i\,\mathrm dV + \int_{\Gamma_N} \delta u_i\,\bar t_i\,\mathrm dA
   \qquad \forall\,\delta\mathbf u. $$

Because $\boldsymbol\sigma$ is symmetric, $\delta u_{i,j}\sigma_{ij}=\delta\varepsilon_{ij}\sigma_{ij}$. The code
keeps the full gradient. The same kernel then serves phase 2, where $\mathbf P$ is not symmetric.

## Material

$$ C_{ijkl} = \lambda^*\delta_{ij}\delta_{kl} + \mu(\delta_{ik}\delta_{jl}+\delta_{il}\delta_{jk}),\qquad
   \lambda = \frac{E\nu}{(1+\nu)(1-2\nu)},\quad \mu=\frac{E}{2(1+\nu)}. $$

*Plane strain:* $\varepsilon_{33}=0$, so $\lambda^*=\lambda$ and $\sigma_{33}=\lambda(\varepsilon_{11}+\varepsilon_{22})$.

*Plane stress:* $\sigma_{33}=\lambda(\varepsilon_{11}+\varepsilon_{22}+\varepsilon_{33})+2\mu\varepsilon_{33}=0$ gives
$\varepsilon_{33}=-\frac{\lambda}{\lambda+2\mu}(\varepsilon_{11}+\varepsilon_{22})$. Inserted into $\sigma_{11},\sigma_{22}$:

$$ \lambda^* = \lambda - \frac{\lambda^2}{\lambda+2\mu} = \frac{2\lambda\mu}{\lambda+2\mu}. $$

## Discretisation

Isoparametric elements: $X_J=\sum_a N_a(\boldsymbol\xi)X_{aJ}$ and $u_i=\sum_a N_a u_{ai}$. With
$J_{Jr}=\partial X_J/\partial\xi_r$,

$$ N_{a,J} = \frac{\partial N_a}{\partial\xi_r}\,(\mathbf J^{-1})_{rJ}, \qquad H_{iJ}=\sum_a u_{ai}N_{a,J}. $$

Inserting $\delta u_i=\sum_a N_a\,\delta u_{ai}$ into the weak form gives

$$ f^{int}_{ai}=\int P_{iJ}N_{a,J}\,\mathrm dV,\qquad
   f^{ext}_{ai}=\int N_a b_i\,\mathrm dV+\int_{\Gamma_N}N_a\bar t_i\,\mathrm dA, \qquad
   K_{ai\,bk}=\frac{\partial f^{int}_{ai}}{\partial u_{bk}}=\int N_{a,J}A_{iJkL}N_{b,L}\,\mathrm dV. $$

In phase 1 $\mathbf P=\boldsymbol\sigma$, $\mathbf A=\mathbf C$ and the problem is linear, so
$\mathbf K\mathbf u=\mathbf f^{ext}$.

**B-matrix form.** With $\boldsymbol\varepsilon^V=(\varepsilon_{11},\varepsilon_{22},2\varepsilon_{12})^T$ and

$$ \mathbf B_a=\begin{pmatrix}N_{a,1}&0\\0&N_{a,2}\\N_{a,2}&N_{a,1}\end{pmatrix}, $$

the minor symmetries of $\mathbf C$ give $\mathbf K_{ab}=\int\mathbf B_a^T\mathbf C^V\mathbf B_b\,\mathrm dV$. This is the same
matrix (`test_element_stiffness_equals_B_matrix_form`).

## Quadrature

| Element | Stiffness | Loads, error norms |
|---|---|---|
| T3 | 1 point (exact: constant integrand) | 4 x 4 collapsed Gauss |
| Q4 | 2 x 2 | 4 x 4 |
| Q8 | 3 x 3 | 5 x 5 |

On non-affine quadrilaterals $N_{a,J}N_{b,L}\det\mathbf J$ is a rational function, so no Gauss rule is
exact. The patch test only needs $\int N_{a,J}\,\mathrm dV$. There $\det\mathbf J$ cancels the denominator, the
integrand is a polynomial and the rules above are exact, also for curved Q8 edges.

## Dirichlet conditions and reactions

Split the DOFs into free $F$ and prescribed $D$:

$$ \mathbf K_{FF}\mathbf u_F=\mathbf f_F-\mathbf K_{FD}\bar{\mathbf u},\qquad
   \mathbf R=\mathbf K\mathbf u-\mathbf f^{ext}. $$

$\mathbf R_F=\mathbf 0$, and $\mathbf R_D$ are the reactions acting on the body.

## Convergence

For a smooth solution and complete polynomials of degree $p$ (T3, Q4: $p=1$, Q8: $p=2$)

$$ |\mathbf u-\mathbf u_h|_{H^1}\le C h^{p},\qquad \|\mathbf u-\mathbf u_h\|_{L^2}\le C h^{p+1}. $$

The $L^2$ result (Aubin-Nitsche) also needs $H^2$ regularity of the dual problem. A corner between Dirichlet
and Neumann edges can violate it, so the test with tractions only requires the $H^1$ order.

**Q8 on distorted meshes.** On a bilinearly mapped element, optimal order requires the reference space to
contain all of $Q_p$. Q8 contains $Q_1$ and $P_2$ but not $\xi^2\eta^2\in Q_2$, so on meshes whose elements stay
non-parallelogram the orders drop to 2 ($L^2$) and 1 ($H^1$). If a mesh is refined by joining edge midpoints, the
elements approach parallelograms and orders 3 and 2 return. Source: Arnold, Boffi and Falk, *Approximation by
quadrilateral finite elements*, Math. Comp. 71 (2002) 909-922 (read in the arXiv version math/0005036).

**Corner singularity (Cook's membrane).** Near a clamped-free corner of angle $\omega$, $\mathbf u\sim r^{\alpha}$
with the smallest root of

$$ \sin^2(\alpha\omega)=\frac{(\kappa+1)^2}{4\kappa}-\frac{\alpha^2}{\kappa}\sin^2\omega,\qquad
   \kappa=\frac{3-\nu}{1+\nu}\ \text{(plane stress)}. $$

At $(0,44)$, $\omega=90^\circ+\arctan(16/48)=108.4^\circ$ and $\nu=1/3$ give $\alpha=0.677$. On uniform
meshes the $H^1$ error is limited to $O(h^{\alpha})$ and the energy error to $O(h^{2\alpha})=O(h^{1.35})$ for every $p$.
Q8 shows this order on the meshes used. T3 and Q4 still show about 1.8, because their regular error part dominates.
The formula is from Williams, J. Appl. Mech. 19 (1952) 526-528, quoted from memory; the paper itself was not read.
