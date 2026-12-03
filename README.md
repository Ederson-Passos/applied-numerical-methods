# Applied Numerical Methods
## Semi-Implicit Shallow Water Equations — Casulli (1990)

**Language / Idioma:** **English** | [Português (Brasil)](README.pt-BR.md)  
**Interactive Website:** [English (`/en/`)](https://ederson-passos.github.io/applied-numerical-methods/en/) · [Português (`/pt-BR/`)](https://ederson-passos.github.io/applied-numerical-methods/pt-BR/)  
**Manuscripts (PDF):** [English](docs/manuscript/en/main.pdf) · [Português (Brasil)](docs/manuscript/pt-BR/main.pdf)  
**Notebooks:** [`implementation.en.ipynb`](docs/computational_work/scripts/implementation.en.ipynb) · [`implementation.pt-BR.ipynb`](docs/computational_work/scripts/implementation.pt-BR.ipynb) · **Canonical:** [`implementation.ipynb`](docs/computational_work/scripts/implementation.ipynb)  
**Seminar Presentation (Portuguese only):** [`apresentacao_casulli_1990.html`](docs/computational_work/apresentacao_casulli_1990.html)

**Author:** Éderson Passos Silva  
**Institution:** Universidade Federal do Rio Grande do Sul (UFRGS)  
**Graduate Program:** Programa de Pós-Graduação em Matemática Aplicada (PPGMap)  
**Course:** Métodos Numéricos Aplicados  

**Primary Computational Artifact:** [`docs/computational_work/scripts/implementation.ipynb`](https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/scripts/implementation.ipynb) · **Interactive Seminar Presentation:** [`docs/computational_work/apresentacao_casulli_1990.html`](https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/apresentacao_casulli_1990.html)

This repository documents the computational implementation, algebraic verification, spectral analysis, solver benchmarking, and methodological auditing of Casulli's (1990) semi-implicit finite-difference formulation for the two-dimensional Shallow Water Equations (2D SWE). Built from first principles in NumPy (`float64`) without relying on black-box linear solvers, the study connects staggered-grid discretization and Eulerian–Lagrangian advection to the spectral structure and wall-clock efficiency of matrix-free Krylov solvers, preconditioning strategies, and alternating-direction decompositions across multi-cycle $M_2$ tidal simulations.

---

## Table of Contents

- [1. Overview](#1-overview)
- [2. Scientific Reference](#2-scientific-reference)
- [3. Mathematical Model](#3-mathematical-model)
- [4. Numerical Methodology (Stages 0-5)](#4-numerical-methodology-stages-0-5)
- [5. Complementary Computational Experiments (Stages 6-7)](#5-complementary-computational-experiments-stages-6-7)
- [6. Results and Discussion (Stage 8 Synthesis)](#6-results-and-discussion-stage-8-synthesis)
- [7. Visual Results](#7-visual-results)
- [8. Repository Structure](#8-repository-structure)
- [9. Notebook Navigation](#9-notebook-navigation)
- [10. Seminar Presentation](#10-seminar-presentation)
- [11. Reproducibility](#11-reproducibility)
- [12. References](#12-references)

---

## 1. Overview

The central problem investigated in this work is **how the semi-implicit discretization of the two-dimensional Shallow Water Equations produces sparse linear systems, and how the spectral and structural properties of these discrete operators govern the convergence and wall-clock cost of iterative solvers and preconditioners**.

The computational pipeline links six interdependent layers documented throughout [`implementation.ipynb`](https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/scripts/implementation.ipynb):

1. **Hydrodynamic Modeling:** Free-surface incompressible flow in an idealized channel–shelf basin forced by an $M_2$ semidiurnal tide with quadratic Chézy bottom friction and bathymetric discontinuity.
2. **Numerical Discretization:** Staggered finite-difference placement of scalar elevation and face-normal velocities paired with sub-stepped Eulerian–Lagrangian Method (ELM) backtracking for convective terms, bypassing explicit Courant–Friedrichs–Lewy (CFL) wave-speed restrictions.
3. **Numerical Linear Algebra:** Algebraic elimination of implicit velocities into a pentadiagonal system $A\boldsymbol{\eta}^{k+1} = \boldsymbol{b}^k$ implemented purely in matrix-free stencil form using five NumPy coefficient arrays.
4. **Spectral Analysis:** Verification of symmetry and strict positive definiteness (SPD), exact dense eigendecomposition on reference grids, matrix-free extreme eigenvalue estimation (Power Method, Inverse Power with inner CG, and reorthogonalized Lanczos), and sensitivity to Courant number $C_r$, bathymetry, and mesh refinement.
5. **Iterative Solvers:** Controlled comparison between unpreconditioned Conjugate Gradient (`CG`), diagonal Jacobi preconditioning (`PCG-Jacobi`), symmetric successive over-relaxation (`PCG-SSOR`), and an Alternating Direction Implicit scheme (`ADI`) using a vectorized Thomas tridiagonal solver.
6. **Computational Performance:** Separating algebraic iteration compression ($N_{\mathrm{iter}}$) from per-iteration vectorization cost ($T_{\mathrm{iter}}$) in NumPy, followed by complementary CPU portability and scaling experiments in JAX/XLA (`float64`).

---

## 2. Scientific Reference

This project uses the following paper as its methodological and computational benchmark:

> **Casulli, Vincenzo (1990).** *Semi-implicit finite difference methods for the two-dimensional shallow water equations.*  
> *Journal of Computational Physics*, **86**(1), 56–74.  
> DOI: [`https://doi.org/10.1016/0021-9991(90)90091-E`](<https://doi.org/10.1016/0021-9991(90)90091-E>)

Because raw binary fields and CRAY X-MP/48 machine code from 1990 are not published, the notebook explicitly separates scientific reproduction into three levels (Stage 1.2):

- **Methodological fidelity:** Exact manual implementation of Casulli's staggered semi-implicit equations, ELM convective tracking, Chézy bottom friction, channel–shelf geometry, and tidal boundary condition, including an additive Stage 5.7 audit aligning temporal boundary-level splitting and departure-point friction evaluation with Sections 3 and 7 of the paper.
- **Numerical verification:** Independent confirmation of algebraic operator invariants (symmetry, positive definiteness, discrete Green's identity, telescoping flux cancellation), strict mass conservation, linear solver convergence ($\le 10^{-10}$), stability above $C_r = 1$, and dynamic periodic steady state across 10 tidal cycles ($108\ \mathrm{h}$ vs. $120\ \mathrm{h}$).
- **Controlled hardware comparison:** Relative wall-clock benchmarking of CG, PCG-Jacobi, PCG-SSOR, and batched ADI under identical linear systems and `float64` precision on modern CPU hardware.

---

## 3. Mathematical Model

Under the hydrostatic pressure assumption—valid when the characteristic horizontal wavelength $L$ is much larger than the vertical water column depth $H$ ($H/L \ll 1$)—two-dimensional free-surface flow of an incompressible fluid forms a quasilinear hyperbolic system of partial differential equations in $(x, y, t)$. Following Casulli (1990) and the Stage 0–1 formulation in the notebook, where free-surface elevation is denoted interchangeably by $z(x,y,t)$ or $\eta(x,y,t)$, the governing momentum and continuity equations are:

$$
\begin{aligned}
& \frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y} = -g\frac{\partial \eta}{\partial x} - \gamma u + \tau_x, \\\\[6pt]
& \frac{\partial v}{\partial t} + u\frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y} = -g\frac{\partial \eta}{\partial y} - \gamma v + \tau_y, \\\\[6pt]
& \frac{\partial \eta}{\partial t} + \frac{\partial (Hu)}{\partial x} + \frac{\partial (Hv)}{\partial y} = 0,
\end{aligned}
$$

where:
- $u(x,y,t)$ and $v(x,y,t)$ are the depth-averaged horizontal velocity components ($\mathrm{m/s}$);
- $\eta(x,y,t)$ (or $z$) is the free-surface elevation measured from the undisturbed reference level ($\mathrm{m}$);
- $h(x,y)$ is the bathymetric depth below the reference plane ($\mathrm{m}$), giving total water column depth $H(x,y,t) = h(x,y) + \eta(x,y,t)$;
- $g = 9.81\ \mathrm{m/s^2}$ is gravitational acceleration and $\tau_x = \tau_y = 0$ represent neglected surface wind stresses;
- $\gamma$ is the quadratic bottom-friction coefficient parametrized via Chézy's law ($C_z = 80\ \mathrm{m^{1/2}/s}$):

$$
\gamma = \frac{g\sqrt{u^2 + v^2}}{C_z^2 H}.
$$

### Physical Domain, Bathymetry, and Boundary Conditions

Characteristic analysis of the hyperbolic first-order matrix form $\partial_t W + A(W)\partial_x W + B(W)\partial_y W = D(W)$ decouples slow fluid advection ($\mathbf{u}$) from fast surface gravity waves propagating along the characteristic cone at celerity $c = \sqrt{gH}$.

To benchmark the scheme, the notebook reproduces Casulli's rectangular basin $\Omega = [0, 6000] \times [0, 3000]\ \mathrm{m^2}$ traversed longitudinally by a $300\ \mathrm{m}$-wide central channel $\Omega_{\mathrm{canal}} = [0, 6000] \times [1350, 1650]\ \mathrm{m^2}$:

$$
h(x,y) =
\begin{cases}
5.0\ \mathrm{m}, & (x,y) \in \Omega_{\mathrm{canal}}, \\\\[4pt]
0.5\ \mathrm{m}, & (x,y) \in \Omega \setminus \Omega_{\mathrm{canal}}.
\end{cases}
$$

- **Initial condition ($t = 0$):** fluid at rest throughout $\Omega$, $u(x,y,0) = v(x,y,0) = \eta(x,y,0) = 0$.
- **Open tidal boundary ($\Gamma_{\mathrm{open}} = \{0\} \times [1350, 1650]\ \mathrm{m}$):** Dirichlet free-surface elevation prescribed solely at the western channel mouth via an $M_2$ semidiurnal wave of amplitude $A = 0.4\ \mathrm{m}$ and period $T = 12\ \mathrm{h}$ ($43\,200\ \mathrm{s}$):

$$
\eta_b(t) = A\sin\!\left(\frac{2\pi t}{T}\right), \qquad y \in [1350, 1650], \quad t \ge 0.
$$

- **Closed solid walls ($\Gamma_{\mathrm{closed}} = \partial\Omega \setminus \Gamma_{\mathrm{open}}$):** impermeability condition imposing zero normal velocity $\mathbf{u} \cdot \mathbf{n} = 0$ while leaving tangential components unconstrained.
- **Reference grids:** Coarse $40 \times 20$ ($\Delta x = \Delta y = 150\ \mathrm{m}$, $N = 800$ cells, $2$ cells across channel width, $80$ channel cells) and Fine $120 \times 60$ ($\Delta x = \Delta y = 50\ \mathrm{m}$, $N = 7\,200$ cells, $6$ cells across channel width, $720$ channel cells).

![Physical domain, scales, and governing variables of the 2D shallow water model](docs/computational_work/figures/en/swe_physical_domain.png)

---

## 4. Numerical Methodology (Stages 0-5)

The core research program occupies **Stages 0 through 5** of `implementation.ipynb`. Each mathematical component is implemented manually in `float64` NumPy arrays and validated with automated unit checks before advancing to the next stage.

### Stage 0 — Benchmark Definition
Establishes the Casulli (1990) reference problem, physical meaning of each PDE term, characteristic-cone decomposition ($\det(qI + rA + sB) = 0$), and the three methodological pillars: (A) linearized semi-implicit treatment of barotropic pressure gradients and flow divergence, (B) Eulerian–Lagrangian convection, and (C) Alternating Direction Implicit directional splitting. Summarizes Casulli's published validation targets ($C_r = 8$ stability in the deep channel, mass conservation, $10$-cycle periodic convergence at $108\ \mathrm{h}$ vs. $120\ \mathrm{h}$, and $< 1\%$ ADI vs. 2D agreement at $\Delta t = 60\ \mathrm{s}$ versus up to $10\%$ splitting discrepancy at $\Delta t = 360\ \mathrm{s}$).

### Stage 1 — Mathematical Formulation and Computational Architecture
Specifies the continuous equations, geometry, initial/boundary conditions, and reference discretizations alongside the engineering architecture: an explicit dual-stack strategy keeping a transparent NumPy CPU baseline (zero black-box solvers) paired with a JAX CPU extension strictly enforcing `float64` precision parity, JIT warm-up exclusion, and synchronous timing (`block_until_ready()`).

### Stage 2 — Spatial and Temporal Discretization
Constructs the staggered finite-difference grid following NumPy `[j, i]` (`[y, x]`) indexing: $\eta \in \mathbb{R}^{N_y \times N_x}$ at cell centers, $u \in \mathbb{R}^{N_y \times (N_x+1)}$ on vertical faces, and $v \in \mathbb{R}^{(N_y+1) \times N_x}$ on horizontal faces. Horizontal bathymetric faces at the channel–shelf discontinuity ($y = 1350\ \mathrm{m}$ and $1650\ \mathrm{m}$) adopt the arithmetic average $h_v = 2.75\ \mathrm{m}$ between $5.0\ \mathrm{m}$ and $0.5\ \mathrm{m}$ adjacent cells (verified in Cell 14 and finalized in Cell 108). Implements central difference gradient operators $(G_x\eta, G_y\eta)$, conservative flux divergence $(D\mathbf{q})$, boundary masks, tidal forcing, and joint operator tests:
- Linear gradient max errors: $\le 1.17\times 10^{-17}$ (coarse) and $\le 3.56\times 10^{-17}$ (fine).
- Linear divergence max errors: `0.00e+00` on both grids.
- Telescoping discrete conservation errors: $2.05\times 10^{-12}$ (coarse) and $2.27\times 10^{-12}$ (fine).
- Discrete Green's identity $\langle \eta, D\mathbf{q}\rangle = -\langle G\eta, \mathbf{q}\rangle$ with closed walls: absolute error `0.0` on both grids.
- Open-west boundary global mass conservation: absolute error $3.126\times 10^{-12}$ (coarse) and $5.684\times 10^{-13}$ (fine).

### Stage 3 — Linear System Construction
Eliminates implicit velocities $(u^{k+1}, v^{k+1})$ from the discrete momentum equations:

$$
(1 + \gamma_u^k\Delta t)u^{k+1} = F_u^k - g\Delta t\,G_x\eta^{k+1} + \Delta t\,\tau_x,
\qquad
\alpha_u^k = \frac{1}{1+\gamma_u^k\Delta t},
\qquad
K_u^k = H_u^k \alpha_u^k,
$$

and substitutes them into continuity $\eta^{k+1} = \eta^k - \Delta t[D_x(H_u^k u^{k+1}) + D_y(H_v^k v^{k+1})]$, yielding the pentadiagonal linear system:

$$
\eta^{k+1} - g\Delta t^2\Bigl[D_x(K_u^k G_x \eta^{k+1}) + D_y(K_v^k G_y \eta^{k+1})\Bigr] = b^k
\quad\Longleftrightarrow\quad
A\boldsymbol{\eta}^{k+1} = \boldsymbol{b}^k,
$$

where the five-point stencil applies $(Ax)_{i,j} = a_P x_{i,j} + a_E x_{i+1,j} + a_W x_{i-1,j} + a_N x_{i,j+1} + a_S x_{i,j-1}$ via a **matrix-free** vectorized operator (`apply_operator`) storing only five $(N_y, N_x)$ fields (adding the half-cell Dirichlet term $d_W = 2 c_x K_{u,1/2,j}$ on the open west channel mouth). Verifies operator linearity, symmetry, strict diagonal dominance (minimum margin `1.0`), quadratic-form positivity ($\mathbf{x}^\top A\mathbf{x} > 0$), unpreconditioned `conjugate_gradient` recovery against manufactured solutions, first-step velocity recovery (including physical corner acceleration at $y = 1275\ \mathrm{m}$ and $1725\ \mathrm{m}$ onto the shallow shelf), and coupled first-step conservation.

### Stage 4 — Spectral Analysis and Iterative Solvers
Assembles explicit dense reference matrices $A$ ($800 \times 800$ and $7200 \times 7200$) solely to validate the matrix-free operator and compute exact spectra via `numpy.linalg.eigvalsh`, followed by quantile/ECDF characterization and three matrix-free extreme-eigenvalue estimators: Power Method ($\lambda_{\max}$), Inverse Power Method with inner CG ($\lambda_{\min}$), and completely reorthogonalized Lanczos ($m = 120, 240, 480$). Investigates spectral sensitivity across $C_r \in \{2, 8, 20\}$, uniform vs. channel bathymetries, and mesh refinement ($40\times 20 \to 80\times 40 \to 120\times 60$) at fixed $C_r = 8$. Implements and benchmarks three acceleration strategies against `CG`:
- **PCG-Jacobi:** diagonal scaling $M_J = \mathrm{diag}(A) = a_P$ applied elementwise ($z = r/a_P$).
- **PCG-SSOR:** symmetric triangular sweeps $(D+\omega L)D^{-1}(D+\omega U)/[\omega(2-\omega)]$, with $\omega$ sensitivity scans ($\omega \in [0.5, 1.8]$).
- **ADI + Batched Thomas (TDMA):** directional splitting $A = A_x + A_y$ iterated with shift parameter $p$, accelerated across all independent rows/columns simultaneously using a vectorized Thomas solver and tuned across $p \in [0.1, 100]$.

### Stage 5 — Hydrodynamic Simulation
Integrates the full nonlinear semi-implicit solver over **10 $M_2$ tidal cycles ($120\ \mathrm{h}$)** using `PCG-Jacobi` (`tol = 1e-10`) across three reference setups:
1. Coarse $40 \times 20$, $\Delta t = 60\ \mathrm{s}$, $\tau = 30\ \mathrm{s}$ ($2$ ELM substeps, $7\,200$ steps).
2. Coarse $40 \times 20$, $\Delta t = 360\ \mathrm{s}$, $\tau = 30\ \mathrm{s}$ ($12$ ELM substeps, $1\,200$ steps).
3. Fine $120 \times 60$, $\Delta t = 60\ \mathrm{s}$, $\tau = 15\ \mathrm{s}$ ($4$ ELM substeps, $7\,200$ steps).

Sub-stepped ELM characteristic backtracking (`bilinear_interpolate_regular_grid`, test error $8.882\times 10^{-16}$) and Chézy friction ($\gamma_{\mathrm{analytic}} = 6.854946\times 10^{-5}\ \mathrm{s}^{-1}$ check) are coupled into time stepping. After observing local total-depth thinning near low tide, **Section 5.7 performs a formal methodological audit** against Casulli (1990, Sections 3 & 7) and adds isolated `_corrected` routines (preserving the baseline intact):
- **Correction I (Temporal boundary splitting):** uses $\eta_b^n = \eta_b(t^n)$ for explicit open-face continuity depth $H_{\mathrm{west}}^n = h_{\mathrm{west}} + \eta_b^n$, while keeping $\eta_b^{n+1} = \eta_b(t^{n+1})$ strictly in the future Dirichlet right-hand side and velocity recovery gradient.
- **Correction II (ELM Chézy departure evaluation):** evaluates bottom friction $\gamma^n$ at the characteristic departure points $(x_d, y_d)$ using bilinearly interpolated total depth $H^n(x_d, y_d)$ rather than at arrival faces.

Five unit tests (Tests A–E) and segmented 120 h reruns validate both corrections. Stage 5.8 replays the 10th cycle ($108\text{–}120\ \mathrm{h}$) at 10-minute frame resolution to generate 3D visualizations.

---

## 5. Complementary Computational Experiments (Stages 6-7)

> **Scope note:** Stages 6 and 7 are **complementary** to the primary linear-algebra and NumPy hydrodynamic scope (Stages 0–5). They test compiler portability and mesh scaling without altering the core methodological conclusions.

- **Stage 6 — JAX CPU Implementation (`jax 0.10.2`, XLA, `float64`):** The corrected Casulli time step is ported to pure XLA-jittable operations (`jax_enable_x64=True`, `jax.lax.scan`, JAX CG solver with Jacobi preconditioning). On CPU across all three 120 h configurations, JAX matches the NumPy reference closely: first-step errors of $6.868\times 10^{-15}\ \mathrm{m}$ ($\eta$) and $5.356\text{–}5.389\times 10^{-14}\ \mathrm{m/s}$ ($u,v$) on Coarse ($\Delta t = 60\ \mathrm{s}$); 120 h final state differences of $10^{-12}\text{–}10^{-11}$ and maximum historical errors $\le 1.579\times 10^{-9}$ (`9.06 s`, `4.19 s`, and `91.69 s` full 120 h runtimes on JAX CPU).
- **Stage 7.1–7.2 — NumPy vs. JAX CPU Benchmark & Mesh Scaling:** Controlled 12-step warmed benchmarks ($\Delta t = 60\ \mathrm{s}$, $\tau = 15\ \mathrm{s}$) show `4.90x` speedup on $40\times 20$ (`0.00665 s` $\to$ `0.00136 s/step`) and `5.44x` on $120\times 60$ (`0.07978 s` $\to$ `0.01466 s/step`). Scaling JAX CPU across four grids ($800$, $7\,200$, $28\,800$, and $115\,200$ cells) yields per-step times of `0.001357 s`, `0.014664 s`, `0.177511 s`, and `1.277762 s`, with an empirical log-log exponent of `1.397` across these four points.
- **Stage 7.3 — Transient Spatial Refinement Study:** Comparing restricted fields at $t = 1.5\ \mathrm{h}$ and $t = 3.0\ \mathrm{h}$ across $40\times 20$, $120\times 60$, and $240\times 120$ shows monotonic relative $L_2$ reduction only for longitudinal velocity $u$ (`0.147453` $\to$ `0.092980` at $1.5\text{ h}$), whereas $\eta$ (`0.004684` $\to$ `0.012423`), $H$, and $v$ (`0.131581` $\to$ `0.203943`) do not decrease systematically. Consequently, indicative spatial convergence order returns `NaN` across all fields.
- **GPU Status:** Although an `NVIDIA GeForce GTX 1650` was detected under WSL, CUDA backend installation for JAX was blocked by storage constraints; therefore, GPU acceleration was **not evaluated** (`cpu:0` only).

---

## 6. Results and Discussion (Stage 8 Synthesis)

All figures below report the **directly measured values** recorded in `implementation.ipynb` outputs, separated explicitly from methodological interpretations and scope boundaries.

### 6.1 Linear Operator Structure & Spectral Extremes (Stages 3–4)

| Metric / Operator Property | Coarse Grid ($40 \times 20$) | Fine Grid ($120 \times 60$) |
| :--- | :---: | :---: |
| Matrix Dimension ($N \times N$) | $800 \times 800$ | $7\,200 \times 7\,200$ |
| Stored Nonzero Entries (`nnz`) | $3\,880 / 640\,000$ ($99.39\%$ zeros) | $35\,640 / 51\,840\,000$ ($99.93\%$ zeros) |
| Symmetry Error $\lVert A - A^\top \rVert_\infty$ | $0.0$ | $0.0$ |
| Minimum Diagonal Dominance Margin | $1.0$ | $1.0$ |
| Smallest Eigenvalue $\lambda_{\min}(A)$ (`eigvalsh`) | $1.001952$ | $1.001940$ |
| Largest Eigenvalue $\lambda_{\max}(A)$ (`eigvalsh`) | $52.819746$ | $549.520284$ |
| Spectral Condition Number $\kappa_2(A)$ | **$52.716864$** | **$548.456405$** |
| Jacobi-Scaled Condition Number $\kappa_2(D^{-1/2}AD^{-1/2})$ | $30.456607$ ($-42.2\%$) | $299.470548$ ($-45.4\%$) |
| Power Method ($\lambda_{\max}$) Iter. / Rel. Err. | $9\,941$ / $4.036\times 10^{-16}$ | $83\,427$ / $1.241\times 10^{-15}$ |
| Inverse Power + Inner CG ($\lambda_{\min}$) Outer (Inner) / Rel. Err. | $1\,396$ ($17\,071$) / $3.324\times 10^{-15}$ | $1\,501$ ($62\,868$) / $1.044\times 10^{-13}$ |
| Reorthogonalized Lanczos ($\lambda_{\max}$ / $\lambda_{\min}$ Rel. Err.) | $m=240$: $4.036\times 10^{-16}$ / $4.875\times 10^{-15}$ | $m=480$: $1.241\times 10^{-15}$ / $2.851\times 10^{-4}$ ($\kappa_2 \approx 548.30$) |

- Under Courant-number and bathymetry sensitivity tests on $40 \times 20$ heterogeneous channel grids (Cell 182), $\kappa_2(A)$ rises sharply with $C_r$: $27.384$ ($C_r = 2$) $\to$ $416.947$ ($C_r = 8$) $\to$ $2403.114$ ($C_r = 20$). Under mesh refinement at fixed $C_r = 8$ ($40\times 20 \to 80\times 40 \to 120\times 60$, Cell 190), $\kappa_2$ grows modestly from $416.95$ to $480.35$ and $497.14$.

### 6.2 Iterative Solvers Benchmark (Stage 4.9 — Cell 246 vs. Stage 8)

All solvers were evaluated on the identical manufactured linear system (`seed=42`, relative tolerance `1e-10`, 1 warm-up + 5 timed repetitions; ADI $p = 3.5$ coarse / $14.0$ fine; SSOR $\omega = 1.2$ coarse / $1.5$ fine).

| Solver Method | Coarse Iter. ($N=800$) | Coarse Median Time (SD) | Coarse Rel. Residual | Fine Iter. ($N=7200$) | Fine Median Time (SD) | Fine Rel. Residual |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CG** (unpreconditioned) | $75$ | $0.002910\ \mathrm{s}$ ($\pm 0.000921$) | $6.891\times 10^{-11}$ | $229$ | $0.019725\ \mathrm{s}$ ($\pm 0.002120$) | $9.055\times 10^{-11}$ |
| **PCG-Jacobi** ($M = \mathrm{diag}(A)$) | $56$ | **$0.001831\ \mathrm{s}$** ($\pm 0.000263$) | $9.472\times 10^{-11}$ | $155$ | **$0.013955\ \mathrm{s}$** ($\pm 0.000597$) | $8.675\times 10^{-11}$ |
| **PCG-SSOR** | **$19$** | $0.032559\ \mathrm{s}$ ($\pm 0.001091$) | $6.136\times 10^{-11}$ | **$38$** | $0.521316\ \mathrm{s}$ ($\pm 0.060315$) | $6.049\times 10^{-11}$ |
| **ADI** (batched Thomas) | $37$ | $0.028108\ \mathrm{s}$ ($\pm 0.000422$) | $5.599\times 10^{-11}$ | $111$ | $0.248062\ \mathrm{s}$ ($\pm 0.016587$) | $9.654\times 10^{-11}$ |

> **Note:** Cells 251 and 335 in the notebook cite timing figures from an earlier benchmark run—CG `0.004069`/`0.015576 s`, PCG-Jacobi `0.002121`/`0.011851 s`, PCG-SSOR `0.029380`/`0.506606 s`, ADI `0.024757`/`0.230001 s`—which exhibit identical iteration counts, residuals $\le 10^{-10}$, and the exact same solver ranking; the table above reports the final saved DataFrame output in Cell 246 matching the Stage 4.9 figures.

Batched vectorization of the Thomas solver inside ADI accelerated ADI itself by **`4.88x`** on the coarse grid and **`9.48x`** on the fine grid (at $p=1$, Cell 237) with `0.000e+00` discrepancy. Nevertheless, because $T_{\mathrm{total}} \approx N_{\mathrm{iter}}\,T_{\mathrm{iter}}$, sequential triangular substitutions in Python make `PCG-SSOR` substantially slower per iteration than the vectorized elementwise division of `PCG-Jacobi`.

### 6.3 Audited Hydrodynamic Simulations — 10 $M_2$ Cycles / 120 h (Stages 5.7 & 8.1)

| Corrected Configuration | $H_{\min}$ Baseline $\to$ Corrected ($\Delta$ in mm) | $H_{\max}$ (m) | $\max\lvert u \rvert$ / $\max\lvert v \rvert$ (m/s) | PCG Iter. (Mean / Max) | Max Continuity Resid. (m) | Rel. Mass Balance Error | $\max\lvert \eta(120)-\eta(108) \rvert$ (m) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Coarse ($\Delta t = 60\ \mathrm{s}$, $\tau = 30\ \mathrm{s}$)** | $0.072901 \to 0.072664$ ($-0.237\ \mathrm{mm}$) | $5.434578$ | $1.120533$ / $0.471720$ | $47.86$ / $56$ | $5.591\times 10^{-10}$ | $2.014\times 10^{-7}$ | $1.316\times 10^{-12}$ |
| **Coarse ($\Delta t = 360\ \mathrm{s}$, $\tau = 30\ \mathrm{s}$)** | $0.073895 \to 0.073102$ ($-0.794\ \mathrm{mm}$) | $5.418887$ | $0.971899$ / $0.499273$ | $111.57$ / $130$ | $8.605\times 10^{-9}$ | $9.441\times 10^{-8}$ | $2.075\times 10^{-12}$ |
| **Fine ($\Delta t = 60\ \mathrm{s}$, $\tau = 15\ \mathrm{s}$)** | $0.076291 \to 0.075859$ ($-0.432\ \mathrm{mm}$) | $5.433344$ | $1.192279$ / $0.732899$ | $153.21$ / $180$ | $2.724\times 10^{-9}$ | $7.455\times 10^{-7}$ | $5.963\times 10^{-13}$ |

- Linear relative residuals remained close to the `1e-10` tolerance across all $7\,200$ / $1\,200$ steps (`9.999e-11`, `9.995e-11`, and `1.000e-10`).
- Local minimum depth ($H_{\min} = 0.075859\ \mathrm{m}$ in the corrected 10th-cycle fine replay at $t = 116.9667\ \mathrm{h}$) occurs symmetrically along the eastern channel–shelf interface ($x = 5\,975\ \mathrm{m}$, $y = 1\,325$ and $1\,675\ \mathrm{m}$) near low water ($\tau_\phi \approx 8.97\ \mathrm{h}$). A cumulative cycle continuity budget on those two cells confirms exact cancellation between longitudinal ($+1.077644\ \mathrm{m}$) and transversal ($-1.077644\ \mathrm{m}$) volume flux contributions, returning $H$ to its $108\ \mathrm{h}$ value of $0.516569\ \mathrm{m}$ within `4e-10 m` and `6e-10 m`.
- Correcting temporal boundary splitting and Chézy evaluation altered $H_{\min}$ by less than `0.8 mm`, proving that the localized thinning stems from the coupled channel–shelf hydrodynamic response rather than the earlier boundary/friction discrepancy.

### 6.4 Measured Evidence vs. Interpretations and Explicitly Recorded Limitations

- **Direct numerical measurements:** Operator sparsity (`99.93%` zeros), zero dense symmetry error, positive spectrum ($\lambda_{\min} > 1.0$, $\kappa_2: 52.72 \to 548.46$), PCG-Jacobi achieving the lowest median runtime while PCG-SSOR minimizes iteration counts, global mass balance errors $< 7.5\times 10^{-7}$, tight periodic differences ($\sim 10^{-13}\text{–}10^{-11}$ between $108\ \mathrm{h}$ and $120\ \mathrm{h}$), and `4.90x–5.44x` JAX CPU speedups over NumPy.
- **Interpretations and conclusions:** (1) Iteration count alone is an insufficient proxy for solver performance—algorithmic preconditioning gains only accelerate wall-clock execution when memory-access vectorization matches the execution platform; (2) the shelf bathymetry $h = 0.5\ \mathrm{m}$ is a rest bathymetry rather than a mathematical lower bound on instantaneous total depth $H = h + \eta$, because tidal amplitude ($0.4\ \mathrm{m}$) is forced at the deep-channel mouth rather than uniformly across the shelf.
- **Recorded limitations (Stage 8):**
  1. **No analytical exact solution or laboratory validation:** Tests establish algebraic, conservation, and methodological consistency rather than independent physical validation; furthermore, Casulli (1990) does not tabulate local $H_{\min}$ values for direct point-wise comparison.
  2. **Transient spatial convergence not established:** Comparing $40\times 20$, $120\times 60$, and $240\times 120$ up to $t = 3\ \mathrm{h}$ did not yield systematic error decay in $\eta$, $H$, or $v$ across the discontinuous bathymetric step.
  3. **Partial NumPy scalability benchmark:** Direct NumPy vs. JAX comparison was executed only on the two smaller meshes ($40\times 20$ and $120\times 60$), and reported memory footprint measures state arrays `(eta, u, v)` rather than total XLA/runtime RSS.
  4. **GPU backend unavailable:** CUDA installation for JAX on WSL2 (`GeForce GTX 1650`) could not be completed due to disk storage limits.

---

## 7. Visual Results

The figures below are generated directly from the repository scripts and notebook (`docs/computational_work/figures/` and `docs/computational_work/figures/results/`).

### Bathymetry, Staggered Grid, and Sparse Pentadiagonal Structure

![Fine mesh bathymetry and channel–shelf cross-section](docs/computational_work/figures/en/swe_bathymetry_fine.png)

![Casulli staggered grid vs collocated grid blind spot](docs/computational_work/figures/en/swe_staggered_grid.png)

![Explicit pentadiagonal matrix sparsity structure on the 120x60 fine grid](docs/computational_work/figures/pt-BR/results/matrices/swe_pentadiagonal_matrix_fine.png)

### Operator Spectrum and Linear Solver Comparison

![Complete eigenvalue spectrum on the 120x60 fine grid](docs/computational_work/figures/en/results/swe_full_spectrum_fine.png)

![Final linear solvers benchmark: iteration counts vs median wall-clock time](docs/computational_work/figures/en/results/swe_final_solvers_benchmark_bars.png)

![Convergence duality on the 120x60 fine grid: iteration vs accumulated time](docs/computational_work/figures/pt-BR/results/swe_final_solvers_convergence_duality.png)

### Hydrodynamic Evolution, Minimum Depth, and Conservation (120 h)

![Spatial anomaly of free surface elevation and circulation across the 10th M2 cycle](docs/computational_work/figures/pt-BR/results/casulli_stage5_fine_surface_evolution.png)

![Space-time diagnostics of regional minimum water depth over the M2 cycle](docs/computational_work/figures/pt-BR/results/casulli_stage5_minimum_depth_diagnostics.png)

![PCG-Jacobi iterations per time step, continuity residual, and mass balance error over 0-120 h](docs/computational_work/figures/pt-BR/results/casulli_stage5_solver_and_conservation.png)

### 3D Tidal Basin Simulation & Animation Preview

The full animated cycle [`casulli_stage59_hydrodynamic_cycle_3d.gif`](docs/computational_work/figures/pt-BR/results/casulli_stage59_hydrodynamic_cycle_3d.gif) is **9.95 MiB** (`10,436,808 bytes`, 73 frames spanning the 10th cycle $108\text{–}120\ \mathrm{h}$). Because files around $10\ \mathrm{MB}$ are close to GitHub's image-proxy rendering threshold and slow down page loads, a crisp static high-tide preview (`casulli_stage59_3d_high_tide.png`, $1.26\ \mathrm{MiB}$) is embedded below—**click the image or link to view the full 3D tidal animation**:

[![3D hydrodynamic visualization preview at high tide — click to open full M2 cycle GIF animation](docs/computational_work/figures/pt-BR/results/casulli_stage59_hydrodynamic_cycle_3d.gif)](docs/computational_work/figures/pt-BR/results/casulli_stage59_hydrodynamic_cycle_3d.gif)

- **Open full 3D cycle animation:** [`docs/computational_work/figures/pt-BR/results/casulli_stage59_hydrodynamic_cycle_3d.gif`](docs/computational_work/figures/pt-BR/results/casulli_stage59_hydrodynamic_cycle_3d.gif) (also paired with [`casulli_stage59_3d_low_water.png`](docs/computational_work/figures/pt-BR/results/casulli_stage59_3d_low_water.png)).

---

## 8. Repository Structure

The repository is organized around the primary Jupyter notebook inside `docs/computational_work/scripts/implementation.ipynb`, supported by modular analysis/plotting utilities, unit test suites, generated publication figures, LaTeX manuscript sources, and reference literature:

```text
applied-numerical-methods/
├── README.md
├── requirements.txt
└── docs/
    ├── Additional References/                     # Course & numerical linear algebra textbooks (PDF)
    ├── Template/                                  # Course LaTeX template & bibliography base
    └── computational_work/
        ├── main.tex                               # Final LaTeX manuscript
        ├── main.pdf                               # Compiled manuscript PDF
        ├── references.bib                         # BibTeX references
        ├── apresentacao_casulli_1990.html         # Self-contained offline interactive seminar presentation
        ├── docs/                                  # Reference papers (Casulli 1990; Delestre et al. 2012)
        ├── sections/                              # Modular LaTeX sections & appendices (00–10)
        ├── figures/                               # Conceptual schematics (SVG/PNG/PDF) & frontispiece
        │   └── results/                           # Notebook-generated plots, tables/, matrices/, and 3D GIF
        └── scripts/
            ├── implementation.ipynb               # PRIMARY COMPUTATIONAL ARTIFACT (Stages 0–8)
            ├── apresentacao_casulli_1990.html     # Presentation copy stored alongside scripts
            ├── generate_swe_*.py                  # Conceptual & methodological figure generators
            ├── analysis/                          # Editorial Tufte styling, spectral, solver & Stage 5 plots
            └── tests/                             # Staggered-grid, operator & conservation verification modules
```

---

## 9. Notebook Navigation

The complete executable code, tests, numerical tables, and Stage 8 analysis reside in:  
[`https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/scripts/implementation.ipynb`](https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/scripts/implementation.ipynb)

Because GitHub renders `.ipynb` files inside a sandboxed cross-origin `viewscreen` iframe where external URL hash fragments (`#anchor`) do not reliably scroll to individual cells, each entry below links to the full notebook paired with the **exact Markdown section heading and cell index** for immediate navigation via GitHub's notebook outline / Table of Contents menu or search (`Ctrl+F`):

| Stage / Section | Exact Notebook Markdown Heading | Key Contents | Notebook Link |
| :--- | :--- | :--- | :--- |
| **Stage 0** | `Etapa 0 - Definição  do Problema e Benchmark` *(Cell 1)* | Equations, characteristic cone, pillars, Casulli table | [Open notebook](https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/scripts/implementation.ipynb) |
| **Stage 1** | `Etapa 1 - Formulação Matemática e Arquitetura` *(Cell 3)* | NumPy/JAX design, PCG vs ADI rationale, domain specs | [Open notebook](https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/scripts/implementation.ipynb) |
| **Stage 2** | `Etapa 2 - Discretização Espacial e Temporal` *(Cell 5)* | Staggered grid, `h_v=2.75 m`, $G$, $D$, Green's identity | [Open notebook](https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/scripts/implementation.ipynb) |
| **Stage 3** | `Etapa 3 - Construção do Sistema Linear Pentadiagonal` *(Cell 52)* | $A\eta^{k+1}=b^k$, 5-point stencil, matrix-free CG | [Open notebook](https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/scripts/implementation.ipynb) |
| **Stage 4** | `Etapa 4 - Análise Espectral, Estudo e Implementação dos Solucionadores` *(Cell 116)* | `eigvalsh`, Power, Inverse Power, Lanczos, Jacobi, SSOR, ADI | [Open notebook](https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/scripts/implementation.ipynb) |
| **Stage 5** | `Etapa 5 - Reprodução numérica de Casulli` *(Cell 252)* | ELM tracking, Chézy friction, 10-cycle runs ($120\ \mathrm{h}$) | [Open notebook](https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/scripts/implementation.ipynb) |
| **Stage 5.6.1** | `5.6.1. Diagnóstico espaço-temporal da profundidade mínima no ciclo periódico` *(Cell 280)* | Regional $H_{\min}$ migration and low-tide phase analysis | [Open notebook](https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/scripts/implementation.ipynb) |
| **Stage 5.7** | `5.7. Auditoria e correção metodológica da implementação de Casulli (1990)` *(Cell 287)* | $\eta_b^n$/$\eta_b^{n+1}$ split, departure Chézy, unit tests A–E | [Open notebook](https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/scripts/implementation.ipynb) |
| **Stage 5.8** | `5.8. Visualização da evolução hidrodinâmica` *(Cell 310)* | 10th-cycle replay & 3D tidal GIF generation | [Open notebook](https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/scripts/implementation.ipynb) |
| **Stages 6–7** | `Etapa 6 - Implementação em JAX` / `Etapa 7 - Escalabilidade computacional` *(Cells 313, 318)* | Complementary JAX CPU (`float64`), scaling, refinement | [Open notebook](https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/scripts/implementation.ipynb) |
| **Stage 8** | `Etapa 8 - Discussão dos resultados` *(Cell 331)* | Consolidated tables, interpretations, and limitations | [Open notebook](https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/scripts/implementation.ipynb) |

---

## 10. Seminar Presentation

An interactive, single-file offline HTML seminar presentation styled after Edward Tufte monographs and 1980s–90s scientific journals accompanies this work:

- **GitHub URL:** [`https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/apresentacao_casulli_1990.html`](https://github.com/Ederson-Passos/applied-numerical-methods/blob/main/docs/computational_work/apresentacao_casulli_1990.html)
- **Local repository copies:** [`docs/computational_work/apresentacao_casulli_1990.html`](docs/computational_work/apresentacao_casulli_1990.html) and [`docs/computational_work/scripts/apresentacao_casulli_1990.html`](docs/computational_work/scripts/apresentacao_casulli_1990.html)

Because it embeds Latin Modern fonts, vector TeX equations, figures, tables, and the 3D tidal cycle animation directly inside a standalone `.html` file, download and open it locally in any modern web browser for offline projection.

---

## 11. Reproducibility

### Python Environment and Libraries

Pinned environment packages are declared in [`requirements.txt`](requirements.txt) (verified locally on **Python 3.11.9**):

- **Core numerical & scientific stack (`requirements.txt`):** `numpy==2.4.6`, `scipy==1.17.1`, `matplotlib==3.11.1`, `pillow==12.3.0`, `ipykernel==7.3.0`, `jupyter_client==8.9.1`.
- **Additional libraries imported inside `implementation.ipynb`:** `pandas` (observed `3.1.1` for tabular Stage 4–8 summaries) and `jax` (`0.10.2` with `jax.numpy` and `jax.lax`, required only in complementary Stages 6–7).
- **Helper modules:** `docs/computational_work/scripts/analysis/` (plotting and editorial styling) and `docs/computational_work/scripts/tests/` (operator and boundary verification).

### Inspecting and Running the Notebook

- **Primary artifact:** `docs/computational_work/scripts/implementation.ipynb`
- **Generated assets:** `docs/computational_work/figures/` and `docs/computational_work/figures/results/`

> **Execution Notice:** Do **not** blindly run "Run All" across the entire notebook without planning execution time. Several sections execute dense eigendecompositions (`7200 × 7200`), iterative parameter sweeps, multi-segment 10-cycle (`7,200`-step) baseline and corrected hydrodynamic integrations (the baseline fine NumPy run takes ~208 s, and the Stage 6–7 JAX CPU full/refinement loops add over 120 s plus JIT compilation time), and 73-frame 3D GIF rendering. Inspect stored cell outputs directly or execute targeted cells selectively with working directory set to `docs/computational_work/scripts/`.

---

## 12. References

### Primary Reference and Sources Cited in `implementation.ipynb`

1. **Casulli, V. (1990).** Semi-implicit finite difference methods for the two-dimensional shallow water equations. *Journal of Computational Physics*, 86(1), 56–74. [`https://doi.org/10.1016/0021-9991(90)90091-E`](<https://doi.org/10.1016/0021-9991(90)90091-E>) *(Local copy: [`docs/computational_work/docs/1-s2.0-002199919090091E-main.pdf`](docs/computational_work/docs/1-s2.0-002199919090091E-main.pdf))*
2. **Atkinson, K., & Han, W.** *Theoretical Numerical Analysis: A Functional Analysis Framework*, Chapter 6 (*Finite Difference Method*). Springer. [`https://link.springer.com/chapter/10.1007/978-1-4419-0458-4_6`](https://link.springer.com/chapter/10.1007/978-1-4419-0458-4_6) *(Cited in Stage 0 for finite-difference stability and the Lax Equivalence Theorem).*
3. **Evans, L. C.** *Partial Differential Equations*, Chapter 3 (Section 3.2) and Chapter 7 (Section 7.3). American Mathematical Society. *(Cited in Stage 0 for first-order hyperbolic systems and characteristic cones).*
4. **Horn, R. A., & Johnson, C. R.** *Matrix Analysis*, Chapter 1. Cambridge University Press. *(Cited in Stage 0 for characteristic polynomial formulation).*
5. **Courant, R. (1963).** *Cálculo Diferencial e Integral*, Vol. 2, Chapter 5 (Section 5.3). Editora Globo, Porto Alegre. *(Cited in Stage 2.5.1 for 2D integration by parts and Green's theorem).*
6. **NumPy & JAX Official Documentation.** [`https://numpy.org/doc/stable/`](https://numpy.org/doc/stable/) and [`https://docs.jax.dev/`](https://docs.jax.dev/) *(Cited in Stage 1.1 and Stage 4.2 regarding LAPACK `_syevd`/`_heevd` routines, `jax_enable_x64`, XLA JIT compilation, and asynchronous dispatch synchronization).*

### Repository & Course Study Library

Located in [`docs/Additional References/`](docs/Additional%20References), [`docs/computational_work/docs/`](docs/computational_work/docs), and [`docs/Template/references.bib`](docs/Template/references.bib):

- **Saad, Y.** *Iterative Methods for Sparse Linear Systems* (`docs/Additional References/Iterative Methods for Sparse Linear Systems - Saad.pdf`).
- **Golub, G. H., & Van Loan, C. F.** *Matrix Computations* (`docs/Additional References/Matrix Computations - Golub and Loan.pdf`).
- **Trefethen, L. N., & Bau, D.** *Numerical Linear Algebra* (`docs/Additional References/Numerical Linear Algebra - Trefethen and Bau.pdf`).
- **Stoer, J., & Bulirsch, R.** *Introduction to Numerical Analysis* (`docs/Additional References/Introduction to Numerical Analysis - Stoer.pdf`).
- **Nocedal, J., & Wright, S. J.** *Numerical Optimization* (`docs/Additional References/Numerical Optimization - Nocedal and Wright.pdf`).
- **Delestre, O. et al. (2012).** *SWASHES: a compilation of shallow water analytic solutions for hydraulic and environmental studies.* *International Journal for Numerical Methods in Fluids* (`docs/computational_work/docs/`).
- **Konzen, P. H. A. (2026).** *Matemática Numérica III: notas de aula* (`docs/Template/references.bib`).
