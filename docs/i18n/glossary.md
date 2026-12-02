# Bilingual Technical Glossary (`en` ↔ `pt-BR`)

**Project:** Semi-Implicit Shallow Water Equations — Casulli (1990)  
**Scope:** Authoritative terminology alignment across the Quarto website (`/en/` and `/pt-BR/`), Jupyter notebooks (`implementation.en.ipynb` and `implementation.pt-BR.ipynb`), written manuscripts (`docs/manuscript/en/` and `docs/manuscript/pt-BR/`), scientific figures, and repository documentation.

## Core Hydrodynamic & Mathematical Terms

| English (`en`) | Brazilian Portuguese (`pt-BR`) | Mathematical Symbol / Notes |
| :--- | :--- | :--- |
| Shallow Water Equations (SWE) | Equações de Águas Rasas (SWE) | 2D hydrostatic system |
| Free-surface elevation | Elevação da superfície livre | $\eta(x,y,t)$ or $z(x,y,t)$ |
| Total water depth / water column depth | Profundidade total da coluna d'água | $H = h + \eta$ |
| Bathymetry | Batimetria | $h(x,y)$ |
| Channel–shelf basin | Bacia canal–plataforma | $5.0\ \mathrm{m}$ channel / $0.5\ \mathrm{m}$ shelf |
| Hydrostatic approximation | Aproximação hidrostática | $H/L \ll 1$ |
| Chézy bottom friction | Atrito de fundo de Chézy | $C_z = 80\ \mathrm{m^{1/2}/s}$, $\gamma$ |
| $M_2$ semidiurnal tidal forcing | Forçamento de maré semidiurna $M_2$ | $A = 0.4\ \mathrm{m}$, $T = 12\ \mathrm{h}$ |
| Open tidal boundary | Fronteira aberta de maré | $\Gamma_{\mathrm{open}}$ |
| Impermeable solid wall | Parede sólida impermeável | $\Gamma_{\mathrm{closed}}$, $\mathbf{u}\cdot\mathbf{n} = 0$ |
| Characteristic cone | Cone característico | $\det(qI + rA + sB) = 0$ |
| Wave celerity | Celeridade da onda | $c = \sqrt{gH}$ |
| Courant–Friedrichs–Lewy (CFL) number | Número de Courant–Friedrichs–Lewy (CFL) | $C_r$ |

## Discretization & Numerical Linear Algebra Terms

| English (`en`) | Brazilian Portuguese (`pt-BR`) | Mathematical Symbol / Notes |
| :--- | :--- | :--- |
| Staggered grid | Malha escalonada | Arakawa C-type grid |
| Cell center / velocity face | Centro de célula / face de velocidade | $\eta_{i,j}$, $u_{i+1/2,j}$, $v_{i,j+1/2}$ |
| Discrete gradient operator | Operador gradiente discreto | $G = (G_x, G_y)$ |
| Conservative flux divergence operator | Operador divergência conservativo | $D\mathbf{q}$ |
| Discrete Green's identity | Identidade discreta de Green | $\langle \eta, D\mathbf{q}\rangle = -\langle G\eta, \mathbf{q}\rangle$ |
| Eulerian–Lagrangian Method (ELM) | Método Euleriano–Lagrangiano (ELM) | Characteristic backtracking |
| Departure point | Ponto de partida | $(x_d, y_d)$ |
| Sparse linear systems | Sistemas lineares esparsos | $A\boldsymbol{\eta}^{k+1} = \boldsymbol{b}^k$ |
| Five-point stencil | Estêncil de cinco pontos | $a_P, a_E, a_W, a_N, a_S$ |
| Pentadiagonal matrix | Matriz pentadiagonal | Bandwidth $N_x$ |
| Matrix-free operator | Operador *matrix-free* (livre de matriz) | `apply_operator` |
| Symmetric Positive Definite (SPD) | Simétrica Definida Positiva (SDP) | $A = A^\top \succ 0$ |
| Strict diagonal dominance | Dominância diagonal estrita | Minimum margin $1.0$ |
| Spectral condition number | Número de condição espectral | $\kappa_2(A) = \lambda_{\max}/\lambda_{\min}$ |
| Power Method / Inverse Power Method | Método das Potências / Potência Inversa | Extreme eigenvalue estimators |
| Reorthogonalized Lanczos algorithm | Algoritmo de Lanczos com reortogonalização | Krylov dimension $m$ |

## Solvers, Diagnostics & Performance Terms

| English (`en`) | Brazilian Portuguese (`pt-BR`) | Mathematical Symbol / Notes |
| :--- | :--- | :--- |
| Conjugate Gradient (CG) | Gradiente Conjugado (CG) | Unpreconditioned Krylov solver |
| Preconditioning | Precondicionamento | $M_J$, $M_{\mathrm{SSOR}}(\omega)$ |
| Alternating Direction Implicit (ADI) | Direções Alternadas Implícitas (ADI) | Shift parameter $p$ |
| Batched Thomas algorithm (TDMA) | Algoritmo de Thomas em lote (TDMA) | Vectorized 1D tridiagonal solve |
| Stopping tolerance | Tolerância de parada | $\mathrm{tol} = 10^{-10}$ |
| Relative residual | Resíduo relativo | $\lVert \mathbf{r}_m \rVert_2 / \lVert \mathbf{b} \rVert_2$ |
| Wall-clock execution time | Tempo de execução (*wall-clock*) | Median $\pm$ SD (s) |
| Hydrodynamic simulation | Simulação hidrodinâmica | Ten $M_2$ cycles ($120\ \mathrm{h}$) |
| Conservation residual | Resíduo de conservação | Continuity / global mass error |
| Minimum total depth | Profundidade total mínima | $H_{\min}$ |
| Methodological audit | Auditoria metodológica | Stage 5.7 baseline vs. corrected |
| State-array memory footprint | Consumo de memória dos arranjos de estado | `(\eta, u, v)` in MiB |
