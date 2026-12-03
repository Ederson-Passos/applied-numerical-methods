"""Render English variants of the figures linked from implementation.en.ipynb.

The figure builders are reused as-is. This wrapper translates only Matplotlib
text artists and routes their PNG, PDF, and SVG exports into figures/en/.
It does not execute the computational notebook.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.text import Text


ROOT = Path(__file__).resolve().parents[4]
SCRIPTS_DIR = ROOT / "docs/computational_work/scripts"
FIGURES_DIR = ROOT / "docs/computational_work/figures"
EN_FIGURES_DIR = FIGURES_DIR / "en"
sys.path.insert(0, str(SCRIPTS_DIR))


# Exact artist labels are used so mathematical notation and numeric values are
# preserved while the visible prose is translated.
TRANSLATIONS = {
    "generate_swe_figure.py": {
        r"nível de referência $z = 0$": r"reference level $z = 0$",
        "Profundidade total da coluna d'água": "Total water-column depth",
        r"Escala horizontal característica $L \gg H \quad \left(\frac{H}{L} \ll 1\right)$": r"Characteristic horizontal scale $L \gg H \quad \left(\frac{H}{L} \ll 1\right)$",
        r"Fundo do mar / leito impermeável   $z = -h(x,y)$": r"Seabed / impermeable bed   $z = -h(x,y)$",
        r"Superfície livre ondulante $z(x,y,t)$": r"Wavy free surface $z(x,y,t)$",
        r"Elevação medida a partir do nível não perturbado ($z = 0$);\nperturbações propagam-se com velocidade real e finita\nao longo das curvas características ($c = \sqrt{gH}$).": r"Elevation measured from the undisturbed level ($z = 0$);\nperturbations propagate at finite speeds\nalong characteristic curves ($c = \sqrt{gH}$).",
        r"Velocidades médias na vertical $u(x,y,t)$ e $v(x,y,t)$": r"Vertically averaged velocities $u(x,y,t)$ and $v(x,y,t)$",
        r"Componentes horizontais mediadas na coluna $H = h + z$,\ngovernadas pelo gradiente barotrópico $-g\nabla z$,\natrito com o fundo $-\gamma\mathbf{u}$ e estresse do vento $\boldsymbol{\tau}$.": r"Horizontal velocity components averaged over depth $H = h + z$,\ngoverned by the barotropic gradient $-g\nabla z$,\nbottom friction $-\gamma\mathbf{u}$, and wind stress $\boldsymbol{\tau}$.",
        r"Estresse do vento na superfície $(\tau_x, \tau_y)$": r"Wind stress at the surface $(\tau_x, \tau_y)$",
        r"Termos de forçamento cisalhante nas direções $x$ e $y$\natuando tangencialmente sobre a superfície livre.": r"Shear-forcing terms in the $x$ and $y$ directions,\nacting tangentially on the free surface.",
        r"Fluxo conservativo na coluna $(h+z)\mathbf{u}$": r"Conservative column flux $(h+z)\mathbf{u}$",
        r"Transporte horizontal integrado na profundidade $H = h + z$,\ngovernando a continuidade $\frac{\partial z}{\partial t} + \frac{\partial [(h+z)u]}{\partial x} + \frac{\partial [(h+z)v]}{\partial y} = 0$.": r"Depth-integrated horizontal transport $H = h + z$,\ngoverning continuity $\frac{\partial z}{\partial t} + \frac{\partial [(h+z)u]}{\partial x} + \frac{\partial [(h+z)v]}{\partial y} = 0$.",
        r"Atrito com o fundo $(\gamma, C_z)$ e batimetria $h(x,y)$": r"Bottom friction $(\gamma, C_z)$ and bathymetry $h(x,y)$",
        r"Resistência $-\gamma u$ e $-\gamma v$ imposta pelo leito marinho sobre $(u,v)$,\ncom $\gamma = \frac{g\sqrt{u^2 + v^2}}{C_z^2\,H}$ e coeficiente de fricção de Chézy $C_z$.": r"Resistance $-\gamma u$ and $-\gamma v$ exerted by the seabed on $(u,v)$,\nwith $\gamma = \frac{g\sqrt{u^2 + v^2}}{C_z^2\,H}$ and Chezy friction coefficient $C_z$.",
    },
    "generate_swe_momentum_figure.py": {
        r"Fundo do mar / leito impermeável   $z = -h(x,y)$   (coeficiente de rugosidade de Chézy $C_z$)": r"Seabed / impermeable bed   $z = -h(x,y)$   (Chezy roughness coefficient $C_z$)",
        r"Nível de referência não perturbado ($z = 0$)": r"Undisturbed reference level ($z = 0$)",
        r"$y$ (campo espacial $x \times y$)": r"$y$ (spatial coordinate $x \times y$)",
        r"$z(x,y,t) > 0$\n(superfície mais alta à esq.)": r"$z(x,y,t) > 0$\n(surface is higher on the left)",
        r"$z(x,y,t) < 0$\n(mais baixa à dir.)": r"$z(x,y,t) < 0$\n(surface is lower on the right)",
        r"Inclinação da superfície livre $\;\partial z/\partial x < 0$": r"Free-surface slope $\;\partial z/\partial x < 0$",
        r"Superfície mais alta à esquerda ($z_E$) que à direita ($z_D$):\no termo $-g\,\partial z/\partial x > 0$ impulsiona o fluido para a direita;\nse a inclinação se inverter ($\partial z/\partial x > 0$), o termo freia $u$.": r"The surface is higher on the left ($z_E$) than on the right ($z_D$):\n$-g\,\partial z/\partial x > 0$ drives the fluid to the right;\nif the slope reverses ($\partial z/\partial x > 0$), the term slows $u$.",
        "Pressão hidrostática\nà esquerda $p_E(z')$\n$\\mathbf{maior}$ (coluna $H_E$ maior)": r"Hydrostatic pressure\non the left $p_E(z')$\n$\mathbf{greater}$ (larger column $H_E$)",
        "Pressão hidrostática\nà direita $p_D(z')$\n$\\mathbf{menor}$ (coluna $H_D$ menor)": r"Hydrostatic pressure\non the right $p_D(z')$\n$\mathbf{smaller}$ (smaller column $H_D$)",
        r"Força de gradiente hidrostático: $\;-g\dfrac{\partial z}{\partial x} > 0$": r"Hydrostatic pressure-gradient force: $\;-g\dfrac{\partial z}{\partial x} > 0$",
        r"Desequilíbrio hidrostático ($p_E > p_D$) desloca a água da maior para a menor altura, acelerando $u$": r"Hydrostatic imbalance ($p_E > p_D$) moves water from higher to lower elevation, accelerating $u$",
        r"Velocidade $u(x,y,t)$ e variação total $\;\dfrac{\partial u}{\partial t} + u\dfrac{\partial u}{\partial x} + v\dfrac{\partial u}{\partial y}$": r"Velocity $u(x,y,t)$ and its total rate of change $\;\dfrac{\partial u}{\partial t} + u\dfrac{\partial u}{\partial x} + v\dfrac{\partial u}{\partial y}$",
        r"Mudança no tempo ($\partial u/\partial t$) e variação no campo espacial $x \times y$ ($\partial u/\partial x$ e $\partial u/\partial y$)": r"Time change ($\partial u/\partial t$) and spatial variation over $x \times y$ ($\partial u/\partial x$ and $\partial u/\partial y$)",
        r"Dissipação / amortecimento por atrito com o fundo: $\;-\gamma u < 0\quad (\gamma \geq 0)$": r"Dissipation / damping from bottom friction: $\;-\gamma u < 0\quad (\gamma \geq 0)$",
        r"Forçamento externo pelo vento na superfície $\;\tau_x$": r"External wind forcing at the surface $\;\tau_x$",
        r"(acelera o escoamento se $\tau_x > 0$ ou desacelera se $\tau_x < 0$, conforme a direção do vento)": r"(accelerates the flow if $\tau_x > 0$ or slows it if $\tau_x < 0$, depending on wind direction)",
        r"Elemento diferencial da coluna de água ($\Delta x$)": r"Differential water-column element ($\Delta x$)",
    },
    "generate_swe_continuity_figure.py": {
        "Profundidade\ntotal da coluna": "Total\ncolumn depth",
        r"Sem infiltração ($z = -h$)": r"No infiltration ($z = -h$)",
        r"1. Entra mais água do que sai  $\Longrightarrow$  Coluna sobe $\left(\dfrac{\partial z}{\partial t} > 0\right)$": r"1. More water enters than leaves  $\Longrightarrow$  The column rises $\left(\dfrac{\partial z}{\partial t} > 0\right)$",
        r"Convergência de fluxo: $\;\dfrac{\partial [(h+z)u]}{\partial x} + \dfrac{\partial [(h+z)v]}{\partial y} < 0$": r"Flux convergence: $\;\dfrac{\partial [(h+z)u]}{\partial x} + \dfrac{\partial [(h+z)v]}{\partial y} < 0$",
        r"Lado direito positivo: $-\nabla\cdot[(h+z)\mathbf{u}] > 0$ (acúmulo de volume $\Delta V > 0$)": r"Positive right-hand side: $-\nabla\cdot[(h+z)\mathbf{u}] > 0$ (volume accumulation $\Delta V > 0$)",
        r"2. Sai mais água do que entra  $\Longrightarrow$  Coluna desce $\left(\dfrac{\partial z}{\partial t} < 0\right)$": r"2. More water leaves than enters  $\Longrightarrow$  The column falls $\left(\dfrac{\partial z}{\partial t} < 0\right)$",
        r"Divergência de fluxo: $\;\dfrac{\partial [(h+z)u]}{\partial x} + \dfrac{\partial [(h+z)v]}{\partial y} > 0$": r"Flux divergence: $\;\dfrac{\partial [(h+z)u]}{\partial x} + \dfrac{\partial [(h+z)v]}{\partial y} > 0$",
        r"Lado direito negativo: $-\nabla\cdot[(h+z)\mathbf{u}] < 0$ (déficit de volume $\Delta V < 0$)": r"Negative right-hand side: $-\nabla\cdot[(h+z)\mathbf{u}] < 0$ (volume deficit $\Delta V < 0$)",
        r"Fluxos volumétricos por unidade de largura: $\;q_x = (h+z)u = H\,u\;$ e $\;q_y = (h+z)v = H\,v$": r"Volume fluxes per unit width: $\;q_x = (h+z)u = H\,u\;$ and $\;q_y = (h+z)v = H\,v$",
        r"Correspondem à profundidade total $H(x,y,t) = h(x,y) + z(x,y,t)$\nmultiplicada pelas velocidades $u$ e $v$ nas direções $x$ e $y$.": r"They are the total depth $H(x,y,t) = h(x,y) + z(x,y,t)$\nmultiplied by the velocities $u$ and $v$ in the $x$ and $y$ directions.",
        r"Fluido incompressível: sem evaporação, sem chuva e sem infiltração ($\text{soma} = 0$)": r"Incompressible fluid: no evaporation, rainfall, or infiltration ($\text{sum} = 0$)",
        "O balanço líquido dos fluxos governa o sobe-e-desce da superfície livre:": "The net flux balance governs the rise and fall of the free surface:",
        "Sem chuva ou evaporação": "No rainfall or evaporation",
        r"$[(h+z)u]_{\mathrm{sai}}$": r"$[(h+z)u]_{\mathrm{out}}$",
        r"$[(h+z)v]_{\mathrm{sai}}$": r"$[(h+z)v]_{\mathrm{out}}$",
    },
    "generate_swe_characteristic_cone_figure.py": {
        r"Plano espacial vertical $(x, y)$ em $t = 0$\n(projeção dos círculos concêntricos)": r"Vertical spatial plane $(x, y)$ at $t = 0$\n(projection of the concentric circles)",
        r"$t$ (tempo)": r"$t$ (time)",
        r"$(r, s)$ — direção espacial $(x, y)$": r"$(r, s)$ — spatial direction $(x, y)$",
        r"$q$ — direção temporal $t$": r"$q$ — time direction $t$",
        r"Eixo advectivo $\vec{u} = (u, v)$": r"Advective axis $\vec{u} = (u, v)$",
        r"$t_1$\n($\mathrm{raio} = c\,t_1$)": r"$t_1$\n($\mathrm{radius} = c\,t_1$)",
        r"$t_2$\n($\mathrm{raio} = c\,t_2$)": r"$t_2$\n($\mathrm{radius} = c\,t_2$)",
        r"$t_3$\n($\mathrm{raio} = c\,t_3$)": r"$t_3$\n($\mathrm{radius} = c\,t_3$)",
        r"$t_4$\n($\mathrm{raio} = c\,t_4$)": r"$t_4$\n($\mathrm{radius} = c\,t_4$)",
        r"Vetor normal $\vec{n} = (r, s, q)$\n(perpendicular à superfície do cone)": r"Normal vector $\vec{n} = (r, s, q)$\n(perpendicular to the cone surface)",
        r"Interior do cone:\nregião alcançada pela perturbação\n($\mathrm{raio} \leq c\,t$, com $c = \sqrt{gH}$)": r"Inside the cone:\nregion reached by the perturbation\n($\mathrm{radius} \leq c\,t$, with $c = \sqrt{gH}$)",
        r"Exterior do cone:\nregião onde a informação da perturbação ainda não chegou ($\mathrm{raio} > c\,t$)": r"Outside the cone:\nregion not yet reached by information from the perturbation ($\mathrm{radius} > c\,t$)",
        "Exterior do cone:\ninformação ainda não chegou": "Outside the cone:\ninformation has not arrived yet",
        r"Perturbação inicial em $(0, 0)$ ($t = 0$)": r"Initial perturbation at $(0, 0)$ ($t = 0$)",
        r"Origem da perturbação no plano espacial $(x, y);\na onda espalha-se em círculos cada vez maiores\ncom velocidade $c = \sqrt{gH}$ conforme o tempo $t$ avança.": r"Perturbation origin in the spatial plane $(x, y);\nthe wave spreads in increasingly large circles\nat speed $c = \sqrt{gH}$ as time $t$ advances.",
        r"Origem da perturbação no plano espacial $(x, y)$;\na onda espalha-se em círculos cada vez maiores\ncom velocidade $c = \sqrt{gH}$ conforme o tempo $t$ avança.": r"Perturbation origin in the spatial plane $(x, y)$;\nthe wave spreads in increasingly large circles\nat speed $c = \sqrt{gH}$ as time $t$ advances.",
        r"Superfície do cone característico ($x \times y \times t$)": r"Characteristic-cone surface ($x \times y \times t$)",
        r"Formada pelo empilhamento dos círculos de onda ao longo de $t$;\ndemarca a fronteira física até onde a informação\nda perturbação conseguiu chegar no espaço-tempo.": r"Formed by stacking wave circles over time $t$;\nit marks the physical boundary reached by information\nfrom the perturbation in space-time.",
    },
    "generate_swe_elm_figure.py": {
        "1. Upwind Explícito: Limite de 1 Célula (CFL) e Difusão Artificial": "1. Explicit Upwind: One-Cell CFL Limit and Artificial Diffusion",
        r"Estêncil fixo olha apenas para $i-1$ $\;\Longrightarrow\;$ exige $\Delta t \leq \left(\dfrac{|u|}{\Delta x} + \dfrac{|v|}{\Delta y}\right)^{-1}$": r"The fixed stencil looks only at $i-1$ $\;\Longrightarrow\;$ it requires $\Delta t \leq \left(\dfrac{|u|}{\Delta x} + \dfrac{|v|}{\Delta y}\right)^{-1}$",
        r"Nó $(i, j)$\nem $t_{k+1}$": r"Node $(i, j)$\nat $t_{k+1}$",
        "Estêncil Upwind\n(olha só $i-1$)": "Upwind stencil\n(looks only at $i-1$)",
        r"Rastreamento ($t_{k+1} \rightarrow t_k$):": r"Backward tracking ($t_{k+1} \rightarrow t_k$):",
        r"Sub-passos ($\tau = \Delta t / N$):": r"Substeps ($\tau = \Delta t / N$):",
        "Origem real em $t_k$\n(2+ células atrás!)": "Actual origin at $t_k$\n(2+ cells upstream!)",
        r"Trajetória real da partícula em $\Delta t$": r"Actual particle trajectory over $\Delta t$",
        r"Fora do estêncil ($\mathrm{CFL} > 1$) $\;\Longrightarrow\;$ instabilidade!": r"Outside the stencil ($\mathrm{CFL} > 1$) $\;\Longrightarrow\;$ instability!",
        r"Efeito da 1ª Ordem ($\mathrm{CFL} \leq 1$): Difusão Numérica Artificial (Viscosidade Falsa)": r"First-order effect ($\mathrm{CFL} \leq 1$): artificial numerical diffusion (false viscosity)",
        "Frente física real\n(nitidez melhor preservada pelo ELM)": "Actual physical front\n(sharpness better preserved by ELM)",
        "Upwind Explícito\n(\"borra\" e amortece a onda)": "Explicit upwind\n(blurs and damps the wave)",
        r"Erro de 1ª ordem introduz viscosidade artificial $\;\propto |u|\,\Delta x\,\dfrac{\partial^2 u}{\partial x^2}\;$ que achata picos e frentes": r"First-order error introduces artificial viscosity $\;\propto |u|\,\Delta x\,\dfrac{\partial^2 u}{\partial x^2}\;$ that flattens peaks and fronts",
        "2. Método Euleriano-Lagrangiano (ELM): Rastreamento e Interpolação": "2. Eulerian–Lagrangian Method (ELM): Tracking and Interpolation",
        r"Invariante $\dfrac{\mathrm{d}w}{\mathrm{d}t} = 0$ ao longo de $\dfrac{\mathrm{d}x}{\mathrm{d}t} = u,\; \dfrac{\mathrm{d}y}{\mathrm{d}t} = v$ $\;\Longrightarrow\;$ incondicionalmente estável ($|f| \leq 1, \;\forall \Delta t$)": r"Invariant $\dfrac{\mathrm{d}w}{\mathrm{d}t} = 0$ along $\dfrac{\mathrm{d}x}{\mathrm{d}t} = u,\; \dfrac{\mathrm{d}y}{\mathrm{d}t} = v$ $\;\Longrightarrow\;$ unconditionally stable ($|f| \leq 1, \;\forall \Delta t$)",
        "1. Nó de chegada $(i, j)$ em $t_{k+1}$\n(início do rastreamento)": "1. Arrival node $(i, j)$ at $t_{k+1}$\n(start of the backward tracking)",
        r"2. Rastreamento ($\Delta t = N\tau$)\npara trás em $N$ sub-passos:\n$\dfrac{\mathrm{d}x}{\mathrm{d}t}=u,\; \dfrac{\mathrm{d}y}{\mathrm{d}t}=v$": r"2. Tracking ($\Delta t = N\tau$)\nbackward over $N$ substeps:\n$\dfrac{\mathrm{d}x}{\mathrm{d}t}=u,\; \dfrac{\mathrm{d}y}{\mathrm{d}t}=v$",
        r"Pé da característica\n$(i - a,\, j - b)$ em $t_k$": r"Characteristic foot\n$(i - a,\, j - b)$ at $t_k$",
        r"3. Interpolação Bilinear nos 4 nós vizinhos\n(média ponderada convexa $\;\Longrightarrow\;$ sem oscilações espúrias)": r"3. Bilinear interpolation at the 4 neighboring nodes\n(convex weighted average $\;\Longrightarrow\;$ no spurious oscillations)",
        "Parte do nó fixo $(i, j)$ e descobre\nde onde veio a partícula fluida,\npodendo cruzar várias células.": "Starting from the fixed node $(i, j)$, it finds\nwhere the fluid particle came from,\neven if it crossed several cells.",
        r"Divide $\Delta t$ em $N$ trechos para\nacompanhar a curvatura real\ndas linhas de corrente.": r"Divide $\Delta t$ into $N$ substeps to\nfollow the actual curvature\nof the streamlines.",
        "Interpolação nos 4 nós:": "Interpolation at the 4 nodes:",
        r"No pé $(i-a, j-b)$, pondera os\n4 cantos da célula em $t_k$.\nPor von Neumann: $|f| \leq 1$.": r"At the foot $(i-a, j-b)$, it weights the\n4 cell corners at $t_k$.\nVon Neumann stability: $|f| \leq 1$.",
    },
    "generate_swe_pipeline_figure.py": {
        r"Ciclo Completo da Simulação e Fluxo de 1 Passo de Tempo ($t_k \rightarrow t_{k+1}$) no Método Semi-Implícito de Casulli ($N = m \cdot n$ células)": r"Full Simulation Cycle and Single Time-Step Flow ($t_k \rightarrow t_{k+1}$) in Casulli's Semi-Implicit Method ($N = m \cdot n$ cells)",
        r"Princípio Geral: Sistemas lineares (matrizes) são resolvidos SOMENTE para a elevação $z$  —  Velocidades $u$ e $v$ são atualizadas por substituição direta ($0$ matrizes)": r"General principle: Linear systems are solved ONLY for elevation $z$ — velocities $u$ and $v$ are updated by direct substitution (no additional matrices)",
        "1. Cenário Fixo": "1. Fixed Scenario",
        "ENTRADAS": "INPUTS",
        "ETAPA 1 — ELM": "STAGE 1 — ELM",
        r"Pilar B ($0$ Matrizes)": r"Pillar B (no matrices)",
        r"$N\text{ passos }\tau$": r"$N\text{ steps }\tau$",
        "Termos advectados:": "Advected terms:",
        r"ESTADO EM $t_k$": r"STATE AT $t_k$",
        r"Malha $m \times n$": r"Grid $m \times n$",
        r"• Centro: $z_{i,j}^k$": r"• Center: $z_{i,j}^k$",
        r"Coeficientes em $t_k$:": r"Coefficients at $t_k$:",
        r"$(i, j)$ em $t_{k+1}$": r"$(i, j)$ at $t_{k+1}$",
        r"Pé $(i-a, j-b)$: 4 nós": r"Foot $(i-a, j-b)$: 4 nodes",
        r"(entram em $\mathbf{b}$)": r"(enter $\mathbf{b}$)",
        "FORÇANTES\nEM $t_k$:": "FORCING\nAT $t_k$:",
        r"Maré $M_2$ ($z_{\mathrm{borda}}$)": r"Tide $M_2$ ($z_{\mathrm{boundary}}$)",
        r"entra em $\mathbf{b}$ (Caminho 1 ou 2)": r"enters $\mathbf{b}$ (Path 1 or 2)",
        "CAMINHO 1 — Esquema Pentadiagonal 2D (Pilar A Puro)": "PATH 1 — 2D Pentadiagonal Scheme (Pillar A Only)",
        r"1 Matriz $N \times N$ ($A\,\mathbf{z}^{k+1} = \mathbf{b}$)": r"1 Matrix $N \times N$ ($A\,\mathbf{z}^{k+1} = \mathbf{b}$)",
        r"• 5 diagonais (PCG / SOR)\n• Calcula $z_{i,j}^{k+1}$ global": r"• 5 diagonals (PCG / SOR)\n• Computes global $z_{i,j}^{k+1}$",
        r"Etapa 3: Velocidades ($0$ Matrizes — Conta Direta)": r"Stage 3: Velocities (no matrices — direct update)",
        r"CAMINHO 2 — Variante ADI (Pilar C, substitui o Pilar A): $m + n$ Tridiagonais via Thomas $\mathcal{O}(N)$": r"PATH 2 — ADI Variant (Pillar C, replaces Pillar A): $m + n$ tridiagonal systems via Thomas in $\mathcal{O}(N)$",
        r"Conta direta ($0$ matrizes): $\mathbf{u^{k+1/2}}$": r"Direct update (no matrices): $\mathbf{u^{k+1/2}}$",
        r"Conta direta ($0$ matrizes): $\mathbf{v^{k+1}}$": r"Direct update (no matrices): $\mathbf{v^{k+1}}$",
        r"NOVO ESTADO $t_{k+1}$": r"NEW STATE $t_{k+1}$",
        r"Loop Temporal ($k \leftarrow k + 1$): Atualiza coeficientes $H^k = h + z^k$ e $\gamma^k$ (esparsidade fixa)": r"Time loop ($k \leftarrow k + 1$): update coefficients $H^k = h + z^k$ and $\gamma^k$ (fixed sparsity)",
        r"Etapa 2: Elevação $z^{k+1}$": r"Stage 2: Elevation $z^{k+1}$",
        r"1º Meio-Passo ($t_k \rightarrow t_{k+1/2}$): Varredura $x$": r"1st half-step ($t_k \rightarrow t_{k+1/2}$): $x$ sweep",
        r"2º Meio-Passo ($t_{k+1/2} \rightarrow t_{k+1}$): Varredura $y$": r"2nd half-step ($t_{k+1/2} \rightarrow t_{k+1}$): $y$ sweep",
        r"2ª varredura fecha o estado completo $(z^{k+1},\, u^{k+1},\, v^{k+1})$ em $t_{k+1}$": r"The 2nd sweep completes the full state $(z^{k+1},\, u^{k+1},\, v^{k+1})$ at $t_{k+1}$",
        r"• Elevação $z_{i,j}^{k+1}$": r"• Elevation $z_{i,j}^{k+1}$",
        "Não": "No",
        r"Elevação $z(x, y, t)$": r"Elevation $z(x, y, t)$",
        r"Marégrafo $z(t)$": r"Tide gauge $z(t)$",
    },
    "generate_swe_discrete_operators_figure.py": {
        r"1. Significado Físico na Coluna d'Água: Inclinação nas Faces e Balanço de Volume": r"1. Physical Meaning in the Water Column: Face Slopes and Volume Balance",
        r"O gradiente $\nabla_h\eta$ impulsiona o escoamento nas faces; a divergência $\nabla_h\cdot\mathbf{q}$ governa a variação de $\eta$ no centro": r"The gradient $\nabla_h\eta$ drives flow at the faces; the divergence $\nabla_h\cdot\mathbf{q}$ governs changes in center elevation $\eta$",
        r"a) Corte Físico: Degrau Batimétrico ($h = 0{,}5\,\mathrm{m} \rightarrow 5{,}0\,\mathrm{m}$), Rampa $\nabla_h\eta$ e Fluxo $q_x = H_u u$": r"a) Physical cross-section: bathymetric step ($h = 0{,}5\,\mathrm{m} \rightarrow 5{,}0\,\mathrm{m}$), slope $\nabla_h\eta$, and flux $q_x = H_u u$",
        r"Nível médio ($\eta = 0$)": r"Mean level ($\eta = 0$)",
        r"$\eta_{i,j}$ (mais alto)": r"$\eta_{i,j}$ (higher)",
        r"$\eta_{i+1,j}$ (mais baixo)": r"$\eta_{i+1,j}$ (lower)",
        r"Desnível $\Delta\eta = \eta_{i+1,j} - \eta_{i,j} < 0$": r"Elevation difference $\Delta\eta = \eta_{i+1,j} - \eta_{i,j} < 0$",
        r"Empuxo $-g(G_x\eta)_{i+1/2,j}$ na face $u$": r"Pressure force $-g(G_x\eta)_{i+1/2,j}$ at the $u$ face",
        r"Face rasa: $q_x = H_u u$ pequeno": r"Shallow face: small $q_x = H_u u$",
        r"Planície rasa\n$h = 0{,}5\,\mathrm{m}$": r"Shallow shelf\n$h = 0{,}5\,\mathrm{m}$",
        r"Canal profundo ($h = 5{,}0\,\mathrm{m}$): $H_u$ multiplica $u$ para medir volume ($\sim\!10\times$ maior que na planície)": r"Deep channel ($h = 5{,}0\,\mathrm{m}$): $H_u$ multiplies $u$ to measure volume (about $10\times$ the shelf value)",
        r"b) Caixa de Controle 3D ($\Delta x \times \Delta y$, altura $H = h + \eta$): Saldo de Fluxos Governa $\partial\eta/\partial t$": r"b) 3D control volume ($\Delta x \times \Delta y$, height $H = h + \eta$): flux balance governs $\partial\eta/\partial t$",
        r"$\eta_{i,j}$ sobe ($\uparrow$) ou desce ($\downarrow$)": r"$\eta_{i,j}$ rises ($\uparrow$) or falls ($\downarrow$)",
        "Balanço Volumétrico Local": "Local Volume Balance",
        r"Acúmulo líquido de água na\ncélula $\Rightarrow$ nível $\eta_{i,j}$ sobe ($\uparrow$).": r"Net water accumulation in the\ncell $\Rightarrow$ level $\eta_{i,j}$ rises ($\uparrow$).",
        r"Déficit de água no volume\n$\Delta x\Delta y \Rightarrow$ nível $\eta_{i,j}$ desce ($\downarrow$).": r"Water deficit in the volume\n$\Delta x\Delta y \Rightarrow$ level $\eta_{i,j}$ falls ($\downarrow$).",
        r"Fluxos por unidade de largura:\n$q_x = H_u u$, $\;q_y = H_v v\;\;(\mathrm{m^2/s})$": r"Fluxes per unit width:\n$q_x = H_u u$, $\;q_y = H_v v\;\;(\mathrm{m^2/s})$",
        r"Fluxos nas Faces ($q_x, q_y$):": r"Fluxes at the Faces ($q_x, q_y$):",
        r"$q_{x,\mathrm{sai}}$": r"$q_{x,\mathrm{out}}$",
        r"$q_{y,\mathrm{sai}}$": r"$q_{y,\mathrm{out}}$",
        r"$\bullet\;$ Entra $>$ Sai ($D\mathbf{q} < 0$):": r"$\bullet\;$ Inflow $>$ outflow ($D\mathbf{q} < 0$):",
        r"$\bullet\;$ Sai $>$ Entra ($D\mathbf{q} > 0$):": r"$\bullet\;$ Outflow $>$ inflow ($D\mathbf{q} > 0$):",
        r"2. Célula Unitária na Malha Escalonada e Conservação por Cancelamento Telescópico": r"2. Unit Cell on the Staggered Grid and Conservation by Telescoping Cancellation",
        r"Indexação NumPy $[j, i]$: $\eta \in \mathbf{R}^{N_y \times N_x}$ (centros), $u/q_x \in \mathbf{R}^{N_y \times (N_x+1)}$ (faces vert.) e $v/q_y \in \mathbf{R}^{(N_y+1) \times N_x}$ (faces horiz.)": r"NumPy indexing $[j, i]$: $\eta \in \mathbf{R}^{N_y \times N_x}$ (centers), $u/q_x \in \mathbf{R}^{N_y \times (N_x+1)}$ (vertical faces), and $v/q_y \in \mathbf{R}^{(N_y+1) \times N_x}$ (horizontal faces)",
        r"a) Célula $(i, j)$ e Vizinhos Imediatos: Diferenças de $(G_x\eta)$, $(G_y\eta)$ nas Faces e $(D\mathbf{q})$ no Centro": r"a) Cell $(i, j)$ and Its Immediate Neighbors: $(G_x\eta)$ and $(G_y\eta)$ Differences at Faces and $(D\mathbf{q})$ at the Center",
        r"Centro Escalar — $(N_y, N_x)$:": r"Scalar center — $(N_y, N_x)$:",
        r"Elevação $\eta_{i,j}$, batimetria $h_{i,j}$ e $(D\mathbf{q})_{i,j}$.": r"Elevation $\eta_{i,j}$, bathymetry $h_{i,j}$, and $(D\mathbf{q})_{i,j}$.",
        r"Gradiente Discreto ($G_h\eta$, faces internas):": r"Discrete gradient ($G_h\eta$, interior faces):",
        r"$q_x$: $(N_y, N_x\!+\!1)$ $\cdot\;$ $q_y$: $(N_y\!+\!1, N_x)$\ncom $\eta_{i+1/2,j}^u = \frac{1}{2}(\eta_{i,j} + \eta_{i+1,j})$.": r"$q_x$: $(N_y, N_x\!+\!1)$ $\cdot\;$ $q_y$: $(N_y\!+\!1, N_x)$\nwith $\eta_{i+1/2,j}^u = \frac{1}{2}(\eta_{i,j} + \eta_{i+1,j})$.",
        r"Divergência Discreta ($D\mathbf{q} \rightarrow$ centro):": r"Discrete divergence ($D\mathbf{q} \rightarrow$ center):",
        r"b) Conservação Discreta por Cancelamento Telescópico: Duas Células Adjacentes na Face Interna $x_{i+1/2}$": r"b) Discrete Conservation by Telescoping Cancellation: Two Adjacent Cells at the Interior Face $x_{i+1/2}$",
        r"Célula $(i, j)$": r"Cell $(i, j)$",
        r"Célula $(i+1, j)$": r"Cell $(i+1, j)$",
        r"sai de $i$: $+q_{x,i+1/2,j}$": r"leaves $i$: $+q_{x,i+1/2,j}$",
        r"entra em $i\!+\!1$: $-q_{x,i+1/2,j}$": r"enters $i\!+\!1$: $-q_{x,i+1/2,j}$",
        r"Face interna compartilhada: $\;(+q_{x,i+1/2,j}) + (-q_{x,i+1/2,j}) = 0\;$ (anulação exata)": r"Shared interior face: $\;(+q_{x,i+1/2,j}) + (-q_{x,i+1/2,j}) = 0\;$ (exact cancellation)",
        r"Soma Global no Domínio $\Omega$:": r"Global Sum over Domain $\Omega$:",
        "Todos os fluxos internos cancelam-se;\nresta apenas o fluxo líquido pelas\nfronteiras externas $\\partial\\Omega$ (erro $\\sim 10^{-16}$).": "All interior fluxes cancel;\nonly the net flux through the\nexternal boundary $\\partial\\Omega$ remains (error $\\sim 10^{-16}$).",
    },
    "generate_swe_linear_system_derivation_figure.py": {
        "COMO TRANSFORMAMOS AS EQUAÇÕES DA ÁGUA EM UM SISTEMA LINEAR?": "HOW DO WE TURN THE SHALLOW-WATER EQUATIONS INTO A LINEAR SYSTEM?",
        "A estratégia de Casulli — do sistema acoplado à solução da elevação da superfície livre.": "Casulli's strategy — from the coupled system to the free-surface solution.",
        "O PROBLEMA FÍSICO": "THE PHYSICAL PROBLEM",
        "ETAPA 1": "STAGE 1",
        "ETAPA 2": "STAGE 2",
        "INSTANTE CONHECIDO": "KNOWN TIME LEVEL",
        "ETAPA 3": "STAGE 3",
        "PARTE AZUL: Termos conhecidos": "BLUE: Known terms",
        "ETAPA 4": "STAGE 4",
        "ETAPA 5": "STAGE 5",
        "O SISTEMA LINEAR": "THE LINEAR SYSTEM",
        r"nível ref. ($z=0$)": r"reference level ($z=0$)",
        r"Fundo — batimetria ($h$)": r"Bed — bathymetry ($h$)",
        r"Superfície livre ($z$)": r"Free surface ($z$)",
        r"Movimento em $x$:": r"Motion in $x$:",
        r"$\dfrac{\partial u}{\partial t} + \;$advecção$\; = -g\dfrac{\partial z}{\partial x} - \gamma u + \tau_x$": r"$\dfrac{\partial u}{\partial t} + \;$advection$\; = -g\dfrac{\partial z}{\partial x} - \gamma u + \tau_x$",
        r"Movimento em $y$:": r"Motion in $y$:",
        r"$\dfrac{\partial v}{\partial t} + \;$advecção$\; = -g\dfrac{\partial z}{\partial y} - \gamma v + \tau_y$": r"$\dfrac{\partial v}{\partial t} + \;$advection$\; = -g\dfrac{\partial z}{\partial y} - \gamma v + \tau_y$",
        "Três equações acopladas: as velocidades dependem da superfície,\ne a superfície depende das velocidades.": "Three coupled equations: velocities depend on the surface,\nand the surface depends on the velocities.",
        "A SEPARAÇÃO TEMPORAL": "TIME-LEVEL SEPARATION",
        r"• Estado e advecção: $z^k,\; F_u^k,\; F_v^k$\n• Atrito e vento: $\gamma_u^k,\; \gamma_v^k,\; \tau_x,\; \tau_y$": r"• State and advection: $z^k,\; F_u^k,\; F_v^k$\n• Friction and wind: $\gamma_u^k,\; \gamma_v^k,\; \tau_x,\; \tau_y$",
        "Profundidade total conhecida:": "Known total depth:",
        "Permanecem implícitos:": "Remain implicit:",
        r"• Gradiente: $G_x z^{k+1},\; G_y z^{k+1}$\n• Velocidades: $u^{k+1},\; v^{k+1}$\n• Superfície futura: $z^{k+1}$": r"• Gradient: $G_x z^{k+1},\; G_y z^{k+1}$\n• Velocities: $u^{k+1},\; v^{k+1}$\n• Future surface: $z^{k+1}$",
        "Os termos convectivos e os coeficientes são avaliados no instante conhecido.\nO gradiente da superfície e as velocidades permanecem implícitos.": "Convective terms and coefficients are evaluated at the known time level.\nThe surface gradient and velocities remain implicit.",
        "Transformamos os termos conhecidos em dados disponíveis\npara o próximo cálculo.": "We move known terms into the right-hand side\nfor the next calculation.",
        r"Isolando $u^{k+1}$ e $v^{k+1}$ com $\alpha_u^k = (1 + \gamma_u^k\Delta t)^{-1}$ e $\alpha_v^k = (1 + \gamma_v^k\Delta t)^{-1}$:": r"Isolating $u^{k+1}$ and $v^{k+1}$ with $\alpha_u^k = (1 + \gamma_u^k\Delta t)^{-1}$ and $\alpha_v^k = (1 + \gamma_v^k\Delta t)^{-1}$:",
        "PARTE TERRACOTA: Superfície futura": "TERRACOTTA: Future surface",
        r"$G_x, G_y$: operadores discretos de gradiente da superfície livre nas faces": r"$G_x, G_y$: discrete free-surface gradient operators at faces",
        "Matriz esparsa $A$\n(5 diagonais)": "Sparse matrix $A$\n(5 diagonals)",
        "Estrutura discreta:": "Discrete structure:",
        r"$\Downarrow\;$ Enviadas para a Equação da Continuidade (Etapa 4)": r"$\Downarrow\;$ Passed to the continuity equation (Stage 4)",
        "Agora sabemos escrever as velocidades futuras\nem função da superfície futura.": "We can now express future velocities\nin terms of the future surface.",
        r"$\longleftarrow\;$ Substituição na Continuidade: $u^{k+1}$ e $v^{k+1}$ entram na conservação discreta de massa $\;\longleftarrow$": r"$\longleftarrow\;$ Substitute into continuity: $u^{k+1}$ and $v^{k+1}$ enter the discrete mass balance $\;\longleftarrow$",
        "O PASSO FUNDAMENTAL: SUBSTITUIÇÃO": "THE KEY STEP: SUBSTITUTION",
        r"$D_x, D_y$: divergência discreta dos fluxos  |  Coeficientes conhecidos: $K_u^k = H_u^k\alpha_u^k,\;\; K_v^k = H_v^k\alpha_v^k$": r"$D_x, D_y$: discrete flux divergence  |  Known coefficients: $K_u^k = H_u^k\alpha_u^k,\;\; K_v^k = H_v^k\alpha_v^k$",
        r"Dependem de $z^{k+1}$ $\rightarrow$ permanecem no lado esquerdo:": r"Depend on $z^{k+1}$ $\rightarrow$ remain on the left-hand side:",
        r"Termos conhecidos em $t_k$ $\rightarrow$ vão para o lado direito ($b^k$):": r"Known terms at $t_k$ $\rightarrow$ move to the right-hand side ($b^k$):",
        "Eliminamos as velocidades como incógnitas.\nAgora precisamos descobrir apenas a superfície futura.": "We eliminate the velocities as unknowns.\nOnly the future surface remains to be found.",
        r"$z^{k+1}$\n(incóg.)": r"$z^{k+1}$\n(unknown)",
        r"• $N = N_x N_y$ células acopladas\n• Estêncil de 5 pontos ($i\pm 1,\; j\pm 1$)\n• Contornos compatíveis ($D = -G^\top$):\n  $A = I + g\Delta t^2(G_x^\top K_u^k G_x + G_y^\top K_v^k G_y)$": r"• $N = N_x N_y$ coupled cells\n• Five-point stencil ($i\pm 1,\; j\pm 1$)\n• Compatible boundaries ($D = -G^\top$):\n  $A = I + g\Delta t^2(G_x^\top K_u^k G_x + G_y^\top K_v^k G_y)$",
        "GRADIENTE CONJUGADO (CG)": "CONJUGATE GRADIENT (CG)",
        "Pode ser utilizado quando o operador discretizado satisfaz\nas propriedades de simetria e definição positiva.": "It can be used when the discrete operator is\nsymmetric and positive definite.",
        "SUPERFÍCIE ATUAL": "CURRENT SURFACE",
        "MONTAGEM DO SISTEMA LINEAR": "ASSEMBLE THE LINEAR SYSTEM",
        r"RESOLUÇÃO DE  $A z = b$": r"SOLVE  $A z = b$",
        "NOVA SUPERFÍCIE": "NEW SURFACE",
        "RECUPERAÇÃO DAS VELOCIDADES": "RECOVER THE VELOCITIES",
        "PRÓXIMO INSTANTE DE TEMPO": "NEXT TIME LEVEL",
        "Não resolvemos simultaneamente as três incógnitas. Eliminamos as velocidades,\nresolvemos primeiro a superfície livre e depois recuperamos as velocidades.": "We do not solve for all three unknowns simultaneously. We eliminate the velocities,\nsolve for the free surface first, and then recover the velocities.",
    },
    "generate_swe_five_point_stencil_figure.py": {
        "DO ESTÊNCIL DE CINCO PONTOS À MATRIZ ESPARSA PENTADIAGONAL": "FROM THE FIVE-POINT STENCIL TO THE SPARSE PENTADIAGONAL MATRIX",
        r"Formação de $a_P$ pelo termo identidade e pelas quatro vizinhas — produzindo uma matriz esparsa com no máximo cinco não nulos por linha.": r"Formation of $a_P$ from the identity term and four neighbors — producing a sparse matrix with at most five nonzeros per row.",
        "INTERAÇÃO LOCAL: ESTÊNCIL DE 5 PONTOS": "LOCAL INTERACTION: FIVE-POINT STENCIL",
        r"Células com $0$: sem face comum com $(i,j)$": r"Cells with $0$: no shared face with $(i,j)$",
        r"Ação do operador linear sobre a célula $(i,j)$: soma ponderada de apenas 5 nós": r"Action of the linear operator on cell $(i,j)$: weighted sum of only 5 nodes",
        r"Como $K_u, K_v \geq 0$, todos os pesos vizinhos são não positivos ($a_E, a_W, a_N, a_S \leq 0$)\ne medem o acoplamento difusivo-gravitacional através das 4 faces da célula.": r"Because $K_u, K_v \geq 0$, all neighbor weights are nonpositive ($a_E, a_W, a_N, a_S \leq 0$)\nand measure diffusive-gravitational coupling across the cell's 4 faces.",
        r"Como $a_E, a_W, a_N, a_S \leq 0$:$\quad a_P = 1 + |a_E| + |a_W| + |a_N| + |a_S| \geq 1$": r"Since $a_E, a_W, a_N, a_S \leq 0$:$\quad a_P = 1 + |a_E| + |a_W| + |a_N| + |a_S| \geq 1$",
        "FORMAÇÃO DO COEFICIENTE CENTRAL $a_P$": "FORMATION OF THE CENTRAL COEFFICIENT $a_P$",
        r"Composição geométrica de $a_P$ e dominância diagonal estrita:": r"Geometric composition of $a_P$ and strict diagonal dominance:",
        r"Diagonal principal $a_P$ (célula central):": r"Main diagonal $a_P$ (central cell):",
        r"Soma dos módulos das 4 vizinhas ($|a_E|+|a_W|+|a_N|+|a_S|$):": r"Sum of the magnitudes of the 4 neighbors ($|a_E|+|a_W|+|a_N|+|a_S|$):",
        r"Estrita dominância diagonal: $|a_P| - (|a_E|+|a_W|+|a_N|+|a_S|) = 1 > 0$\nSoma algébrica da linha em célula interna: $a_P + a_E + a_W + a_N + a_S = 1$": r"Strict diagonal dominance: $|a_P| - (|a_E|+|a_W|+|a_N|+|a_S|) = 1 > 0$\nAlgebraic row sum for an interior cell: $a_P + a_E + a_W + a_N + a_S = 1$",
        "Por que cada linha possui NO MÁXIMO 5 não nulos?": "WHY DOES EACH ROW HAVE AT MOST 5 NONZEROS?",
        "O número exato de coeficientes não nulos na linha depende da posição da célula:": "The exact number of nonzero coefficients in a row depends on the cell's position:",
        "Célula Interna": "Interior Cell",
        r"Vizinhas Leste e Oeste (faces $x$)": r"East and West neighbors (faces $x$)",
        r"Vizinhas Norte e Sul (faces $y$)": r"North and South neighbors (faces $y$)",
        "5 não nulos": "5 nonzeros",
        "4 não nulos": "4 nonzeros",
        "Canto Fechado": "Closed Corner",
        "Borda Fechada": "Closed Boundary",
        r"Linha $p$": r"Row $p$",
        "vizinhas O / L": "W / E neighbors",
        "vizinhas S / N": "S / N neighbors",
        "3 não nulos": "3 nonzeros",
        r"Mesmo quando uma face vizinha se anula na fronteira ($K = 0$), a fórmula\n$a_P = 1 - a_E - a_W - a_N - a_S$ ajusta automaticamente o peso central.": r"Even when a neighboring face vanishes at the boundary ($K = 0$), the formula\n$a_P = 1 - a_E - a_W - a_N - a_S$ automatically adjusts the central weight.",
        "MATRIZ ESPARSA: MÁX. 5 NÃO NULOS / LINHA": "SPARSE MATRIX: MAX. 5 NONZEROS / ROW",
        r"Matriz global $A \in \mathrm{I\!R}^{N\times N}$ (ilustração $4\times 4 \Rightarrow N=16$)": r"Global matrix $A \in \mathrm{I\!R}^{N\times N}$ (illustration $4\times 4 \Rightarrow N=16$)",
        "As 5 Diagonais\nNão Nulas de $A$:": "The 5 Nonzero\nDiagonals of $A$:",
        r"centro $(i,j)$": r"center $(i,j)$",
        "sem interação": "no interaction",
        r"Ampliação da Linha $p$ — Célula interna $(i,j)$: exatamente 5 coeficientes não nulos e $N - 5$ zeros": r"Expanded row $p$ — interior cell $(i,j)$: exactly 5 nonzero coefficients and $N - 5$ zeros",
        "Consequência computacional nas malhas de referência de Casulli:": "Computational consequence on Casulli's reference grids:",
        r"Malha Grossa ($40 \times 20 \Rightarrow N = 800$):": r"Coarse Grid ($40 \times 20 \Rightarrow N = 800$):",
        r"$\leq 5$ não nulos / $800$ colunas  $\longrightarrow$  $\mathbf{99{,}38\%}$ de zeros ($< 4\,000$ vs. $640\,000$ entradas)": r"$\leq 5$ nonzeros / $800$ columns  $\longrightarrow$  $\mathbf{99{,}38\%}$ zeros ($< 4\,000$ vs. $640\,000$ entries)",
        r"Malha Fina ($120 \times 60 \Rightarrow N = 7\,200$):": r"Fine Grid ($120 \times 60 \Rightarrow N = 7\,200$):",
        r"$\leq 5$ não nulos / $7\,200$ colunas  $\longrightarrow$  $\mathbf{99{,}93\%}$ de zeros ($< 36\,000$ vs. $51{,}84\times 10^6$ entradas)": r"$\leq 5$ nonzeros / $7\,200$ columns  $\longrightarrow$  $\mathbf{99{,}93\%}$ zeros ($< 36\,000$ vs. $51{,}84\times 10^6$ entries)",
        r"Armazenar apenas as 5 diagonais (DIA/CSR) ou avaliar o estêncil Matrix-Free\nreduz o custo por iteração de $\mathcal{O}(N^2)$ para $\mathcal{O}(N)$.": r"Storing only the 5 diagonals (DIA/CSR) or applying the matrix-free stencil\nreduces the cost per iteration from $\mathcal{O}(N^2)$ to $\mathcal{O}(N)$.",
        "RESULTADO ESTRUTURAL": "STRUCTURAL RESULT",
        r"O termo identidade e os quatro pesos vizinhos determinam $a_P = 1 - a_E - a_W - a_N - a_S$; como cada célula\ninterage apenas com suas quatro vizinhas imediatas, cada linha de $A$ possui, no máximo, cinco coeficientes não nulos.": r"The identity term and four neighbor weights determine $a_P = 1 - a_E - a_W - a_N - a_S$; because each cell\ninteracts only with its four immediate neighbors, each row of $A$ has at most five nonzero coefficients.",
    },
    "generate_swe_conjugate_gradient_flow_figure.py": {
        "Validação Isolada do Gradiente Conjugado e Roteiro de Investigação Espectral": "Isolated Conjugate Gradient Validation and Spectral-Analysis Roadmap",
        "Solução Conhecida": "Known Solution",
        r"$\mathbf{x}_{\mathrm{exata}}$": r"$\mathbf{x}_{\mathrm{exact}}$",
        r"$\mathbf{b} = A\mathbf{x}_{\mathrm{exata}}$": r"$\mathbf{b} = A\mathbf{x}_{\mathrm{exact}}$",
        "lado direito exato": "exact right-hand side",
        "(fora do passo de tempo)": "(outside the time step)",
        "CG puro ($M = I$):\n1 só frente a depurar": "Unpreconditioned CG ($M = I$):\nonly one process to debug",
        r"Direções de busca $A$-conjugadas: $\;(\mathbf{p}^{(i)})^\top A\,\mathbf{p}^{(j)} = 0$": r"$A$-conjugate search directions: $\;(\mathbf{p}^{(i)})^\top A\,\mathbf{p}^{(j)} = 0$",
        "zigue-zague (sem conjugação)": "zigzag (without conjugacy)",
        r"Recuperação exata: $\;\|\mathbf{x}_{\mathrm{CG}} - \mathbf{x}_{\mathrm{exata}}\|_\infty < \mathrm{tol}\quad\text{e}\quad\|\mathbf{b} - A\mathbf{x}_{\mathrm{CG}}\|_2 / \|\mathbf{b}\|_2 < \mathrm{tol}$": r"Exact recovery: $\;\|\mathbf{x}_{\mathrm{CG}} - \mathbf{x}_{\mathrm{exata}}\|_\infty < \mathrm{tol}\quad\text{and}\quad\|\mathbf{b} - A\mathbf{x}_{\mathrm{CG}}\|_2 / \|\mathbf{b}\|_2 < \mathrm{tol}$",
        "   Sequência Metodológica da Investigação   ": "   Investigation Workflow   ",
        "CG sem Precondicionamento": "Unpreconditioned CG",
        r"Por que diferem? ($\kappa = \lambda_{\max}/\lambda_{\min}$)": r"Why do they differ? ($\kappa = \lambda_{\max}/\lambda_{\min}$)",
        "Referência inicial (Etapa 3.3.4)": "Initial reference (Stage 3.3.4)",
        "Comparação controlada (Etapa 4)": "Controlled comparison (Stage 4)",
        r"resíduo $\|\mathbf{r}^{(k)}\|_2$": r"residual $\|\mathbf{r}^{(k)}\|_2$",
        r"Aceleração via $M^{-1}A$ (iterações $k$)": r"Acceleration via $M^{-1}A$ (iterations $k$)",
        r"$\sigma(A)$ espalhado ($\kappa$ grande)": r"spread-out $\sigma(A)$ (large $\kappa$)",
    },
}


def _route_output_path(filename):
    path = Path(filename)
    parts = list(path.parts)
    figure_positions = [i for i, part in enumerate(parts) if part.lower() == "figures"]
    if figure_positions:
        relative_parts = parts[figure_positions[-1] + 1 :]
        if relative_parts and relative_parts[0].lower() in {"en", "pt-br"}:
            relative_parts = relative_parts[1:]
        relative = Path(*relative_parts) if relative_parts else Path(path.name)
    else:
        relative = Path(path.name)
    destination = EN_FIGURES_DIR / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def _has_portuguese(text):
    accented = {chr(codepoint) for codepoint in (
        0x00E1, 0x00E9, 0x00ED, 0x00F3, 0x00FA, 0x00E3, 0x00F5, 0x00E7,
        0x00C1, 0x00C9, 0x00CD, 0x00D3, 0x00DA, 0x00C3, 0x00D5, 0x00C7,
    )}
    if any(character in accented for character in text):
        return True
    words = (
        "malha|etapa|pilar|celulas?|velocidade|pressao|nivel|fluxo|saida|"
        "estavel|estabilidade|gradiente|profundidade|direcao|rasa|chuva|"
        "esquerda|direita|sobe|desce|adjacente|conjugado|residuo|solucao|"
        "vizinhas|vizinhos|estencil|incognita|matriz|raio|termo|eixo|varredura|"
        "conhecido|futuro|atual|unico|primeiro|segunda|terceira|ultimo|proximo|"
        "aberto|aberta|fechado|fechada|algebrica|vazao|peso|tabela|criterios|"
        "sequencia|transversal|longitudinal|deslocamento|inclinacao|funcao|"
        "calculo|propriedade|regiao|substituicao|discreto|discreta|maximo|minimo|"
        "alcancada|alcancado|circulos|informacao|trajetoria|particula|fluida|"
        "rastreamento|interpolacao|atras|pequeno|pequena|media|acumulo|"
        "forca|aplicacao|atualizacao|recuperacao|permanecem|dependem|canto|"
        "batimetria|posicao|compartilhada|cancelamento|telescopico|"
        "esparsa|armazenar|reduz|custo|resultante|consequencia|coluna|"
        "vizinhanca|imediata|principal|propria|estrita|sintese|balanco|"
        "volumetrico|divergencia|expansao|matematico|comparacao|metodologica|"
        "investigacao|diferem|zigue-zague|depurar|projecao|perturbacao|"
        "caracteristico|espacial|temporal|freio|acelera|amortece|borra|"
        "espalhamento|origem|chegada|inicio|curvatura|caminho|forcantes|"
        "mare|cenario|estado|sistema|resolucao|resolvidos|resolvida|vetores|"
        "recuperar|fluxos|corte|rampa|canal|planicie|raso|profundo|medio|"
        "saldo|altura|direcoes|indexacao|diferencas|adjacentes|anulacao|"
        "resta|ampliacao|grossa|fina|esparsidade|dominancia|modulos|"
        "quantidade|coeficientes|sai|entra|pesquisa|busca|fora|nao|como|que|"
        "quando|onde|sao|foi|sera|pode|este|esta|esses|essas|entre|sobre|"
        "pela|pelo|dos|das|uma|um|na|nos|nas"
    )
    return bool(re.search(rf"\b(?:{words})\b", text, re.IGNORECASE))


def render_all():
    untranslated = []
    active_filename = [""]
    original_set_text = Text.set_text
    original_savefig = Figure.savefig
    normalized_translations = {
        filename: {
            normalize_artist_text(source): normalize_artist_text(target)
            for source, target in translations.items()
        }
        for filename, translations in TRANSLATIONS.items()
    }

    def set_translated_text(artist, value):
        if isinstance(value, str):
            value = normalize_artist_text(value)
            value = normalized_translations.get(active_filename[0], {}).get(value, value)
            if _has_portuguese(value):
                untranslated.append((active_filename[0], value))
        return original_set_text(artist, value)

    def save_english_figure(figure, filename, *args, **kwargs):
        return original_savefig(figure, _route_output_path(filename), *args, **kwargs)

    Text.set_text = set_translated_text
    Figure.savefig = save_english_figure
    import matplotlib.pyplot as plt

    plt.show = lambda *args, **kwargs: None
    cases = (
        ("generate_swe_figure.py", "build_figure"),
        ("generate_swe_momentum_figure.py", "build_figure"),
        ("generate_swe_continuity_figure.py", "build_figure"),
        ("generate_swe_characteristic_cone_figure.py", "build_figure"),
        ("generate_swe_elm_figure.py", "build_figure"),
        ("generate_swe_pipeline_figure.py", "build_figure"),
        ("generate_swe_discrete_operators_figure.py", "plot_discrete_operators_synthesis"),
        ("generate_swe_linear_system_derivation_figure.py", "build_figure"),
        ("generate_swe_five_point_stencil_figure.py", "build_figure"),
        ("generate_swe_conjugate_gradient_flow_figure.py", "build_figure"),
    )

    try:
        for filename, function_name in cases:
            active_filename[0] = filename
            module_path = SCRIPTS_DIR / filename
            module_name = f"english_{module_path.stem}"
            spec = importlib.util.spec_from_file_location(module_name, module_path)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Cannot import figure generator: {module_path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            getattr(module, function_name)()
    finally:
        Text.set_text = original_set_text
        Figure.savefig = original_savefig

    if untranslated:
        lines = "\n".join(f"{name}: {text!r}" for name, text in dict.fromkeys(untranslated))
        raise RuntimeError(f"Untranslated Portuguese figure labels remain:\n{lines}")

    print(f"Rendered localized English PNG, PDF, and SVG assets in {EN_FIGURES_DIR}")


def normalize_artist_text(text):
    """Normalize escaped line breaks and TeX commands in source translation keys."""
    text = text.replace("\\\\", "\\")
    return re.sub(r"\\n(?!abla|eq|ot|ewcommand)", "\n", text)


if __name__ == "__main__":
    render_all()
