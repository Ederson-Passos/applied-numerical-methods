"""
Diagrama científico vetorial em fluxo contínuo aberto (estilo Edward Tufte /
monografia de Matemática Aplicada dos anos 80 e 90, SEM caixas e SEM colunas)
para a Seção 3.3.4 ("Gradiente Conjugado").

Dimensionado especificamente para leitura imediata em tela de notebook
(`figsize = (12.8, 8.0)`, fontes grandes de 9.6 pt a 13.4 pt, zero parágrafos
longos — "falar muito com pouco texto"):

  - Fluxo Superior (Ciclo Fechado de Validação Isolada):
      Solução conhecida x_exata -> aplicação Matrix-Free A -> b = A x_exata
      -> resolução A x = b sem precondicionador (M = I, 1 só frente de depuração,
         fora do loop temporal) por direções A-conjugadas p^(0), p^(1) na bacia
         quadrática -> arco de retorno validando ||x_CG - x_exata|| < tol.
  - Fluxo Inferior (Progressão Metodológica 1 -> 2 -> 3):
      (1) CG sem precondicionamento (referência inicial, Etapa 3.3.4)
       -> (2) CG + Jacobi / SSOR (comparação controlada, Etapa 4)
       -> (3) Condicionamento kappa e espectro (explicação do desempenho).

Salva/sobrescreve automaticamente em `../figures/`:
  - swe_conjugate_gradient_flow.svg
  - swe_conjugate_gradient_flow.pdf
  - swe_conjugate_gradient_flow.png
"""

import glob
import logging
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Circle, Ellipse, Polygon, FancyArrowPatch
import matplotlib.patheffects as pe

logging.getLogger("fontTools").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# 1. Tipografia LaTeX (Latin Modern Roman + Computer Modern Math)
# ---------------------------------------------------------------------------
for _fp in glob.glob(r"C:\Program Files\MiKTeX*\fonts\opentype\public\lm\lmroman*.otf"):
    fm.fontManager.addfont(_fp)
_HAS_LM = any(f.name == "Latin Modern Roman" for f in fm.fontManager.ttflist)

plt.rcParams.update({
    "font.family": "Latin Modern Roman" if _HAS_LM else "serif",
    "mathtext.fontset": "cm",
    "svg.fonttype": "path",
    "pdf.fonttype": "none" if False else 42,
    "axes.unicode_minus": True,
})

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"

# ---------------------------------------------------------------------------
# 2. Paleta Editorial Sóbria sobre Papel Marfim Aberto (Zero Caixas)
# ---------------------------------------------------------------------------
PALETTE = {
    "bg_canvas": "#FCFBF7",       # Papel marfim muito claro (idêntico às Figuras 1–14)
    "ink_primary": "#11161C",     # Nanquim profundo
    "ink_secondary": "#242E3A",   # Carvão nítido
    "ink_muted": "#5E6B78",       # Cinza-ardósia para cotas e eixos Tufte
    "navy_deep": "#0D3149",       # Azul-marinho estrutural
    "rule_dark": "#1E3246",       # Filetes horizontais booktabs
    "rule_light": "#D4CBBF",      # Fio horizontal sutil
    "petrol": "#145374",          # Azul-petróleo (operador A, elipses e marco 1)
    "teal_deep": "#17575A",       # Verde-petróleo (validação e marco 2)
    "terracotta": "#8E321E",      # Terracota veneziano (direções conjugadas e marco 3)
    "amber_acc": "#9C5E14",       # Âmbar seco (destaque de isolamento M = I)
    "water_1": "#F1F7FC",
    "water_2": "#E1EEF8",
    "water_3": "#CEE3F2",
    "water_4": "#B6D4EB",
    "water_5": "#9DC3E2",
}


def crisp_text(
    ax, x, y, s, color="#11161C", stroke_w=0.18, mask_bg=False,
    mask_col=None, pad=0.05, **kwargs
):
    """Renderiza tipografia LaTeX grande e nítida diretamente sobre o papel."""
    if mask_bg or mask_col is not None:
        kwargs["bbox"] = dict(
            boxstyle=f"square,pad={pad}",
            facecolor=PALETTE["bg_canvas"] if mask_col is None else mask_col,
            edgecolor="none",
            alpha=0.93,
        )
    t = ax.text(x, y, s, color=color, **kwargs)
    if stroke_w > 0:
        t.set_path_effects([pe.withStroke(linewidth=stroke_w, foreground=color)])
    return t


def draw_flow_arrow(
    ax, p0, p1, color="#0D3149", lw=2.0, mutation_scale=14.0,
    arrowstyle="-|>", zorder=20, ls="-", alpha=1.0, connectionstyle="arc3,rad=0.0"
):
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle=arrowstyle,
        mutation_scale=mutation_scale,
        color=color,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        connectionstyle=connectionstyle,
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_exact_solution_medallion(ax, cx, cy, r=0.92, zorder=12):
    """Medalhão circular grande representando o campo prescrito x_exata."""
    ax.add_patch(Circle(
        (cx, cy), r,
        facecolor=PALETTE["water_2"], edgecolor=PALETTE["petrol"],
        linewidth=1.8, zorder=zorder
    ))
    th = np.linspace(0, 2 * np.pi, 140)
    for k_idx, (rad_f, col_f, dx_c, dy_c) in enumerate([
        (0.73, PALETTE["water_3"], -0.08, 0.06),
        (0.49, PALETTE["water_4"], -0.12, 0.10),
        (0.25, PALETTE["water_5"], -0.14, 0.12),
    ]):
        wobble = 1.0 + 0.09 * np.cos(2 * th + 0.6 * k_idx)
        xs = cx + dx_c * r + rad_f * r * wobble * np.cos(th)
        ys = cy + dy_c * r + 0.84 * rad_f * r * wobble * np.sin(th)
        ax.add_patch(Polygon(
            list(zip(xs, ys)), closed=True,
            facecolor=col_f, edgecolor=PALETTE["petrol"],
            linewidth=0.75, alpha=0.92, zorder=zorder + 1 + k_idx
        ))

    ax.plot(
        cx - 0.14 * r, cy + 0.25 * r,
        marker="o", markersize=5.2, color=PALETTE["navy_deep"], zorder=zorder + 6
    )
    crisp_text(
        ax, cx + 0.02, cy - 0.16 * r,
        r"$\mathbf{x}_{\mathrm{exata}}$",
        color=PALETTE["navy_deep"], stroke_w=0.24,
        mask_col=PALETTE["water_3"], pad=0.04,
        fontsize=13.2, fontweight="bold", ha="center", va="center", zorder=zorder + 7
    )


def draw_large_cg_bowl(ax, cx, cy, zorder=10):
    """Bacia quadrática grande e super legível com direções A-conjugadas p^(0), p^(1)."""
    ang_deg = 20.0
    ang_rad = np.deg2rad(ang_deg)
    R_rot = np.array([
        [np.cos(ang_rad), -np.sin(ang_rad)],
        [np.sin(ang_rad),  np.cos(ang_rad)],
    ])

    a_max, b_max = 2.65, 1.32
    D_inv = np.diag([1.0 / (a_max ** 2), 1.0 / (b_max ** 2)])
    Q_spd = R_rot @ D_inv @ R_rot.T

    levels = [
        (1.00, PALETTE["water_1"], 1.00),
        (0.76, PALETTE["water_2"], 0.90),
        (0.53, PALETTE["water_3"], 0.85),
        (0.32, PALETTE["water_4"], 0.80),
        (0.15, PALETTE["water_5"], 0.75),
    ]
    for scale_lv, fc_lv, lw_lv in levels:
        ax.add_patch(Ellipse(
            (cx, cy), width=2.0 * a_max * scale_lv, height=2.0 * b_max * scale_lv,
            angle=ang_deg, facecolor=fc_lv, edgecolor=PALETTE["petrol"],
            linewidth=lw_lv, alpha=0.95, zorder=zorder
        ))
        zorder += 1

    psi0 = np.deg2rad(-154.0)
    dx0_loc = np.array([a_max * np.cos(psi0), b_max * np.sin(psi0)])
    e0 = R_rot @ dx0_loc
    x_star = np.array([cx, cy])
    x0 = x_star + e0

    # Trilha pontilhada de zigue-zague (sem conjugação)
    gd_pts = [x0.copy()]
    xk_gd = x0.copy()
    for _ in range(5):
        rk = -Q_spd @ (xk_gd - x_star)
        ak = float((rk @ rk) / (rk @ (Q_spd @ rk)))
        xk_gd = xk_gd + ak * rk
        gd_pts.append(xk_gd.copy())
    gd_arr = np.array(gd_pts)
    ax.plot(
        gd_arr[:, 0], gd_arr[:, 1],
        color=PALETTE["ink_muted"], lw=1.25, ls=":", zorder=zorder + 2
    )

    # Direções A-conjugadas exatas p^(0) e p^(1)
    p0_vis = R_rot @ np.array([1.62, -0.38])
    t_opt = float(((-e0) @ (Q_spd @ p0_vis)) / (p0_vis @ (Q_spd @ p0_vis)))
    x1_cg = x0 + t_opt * p0_vis

    draw_flow_arrow(
        ax, tuple(x0), tuple(x1_cg),
        color=PALETTE["terracotta"], lw=2.35, mutation_scale=13.5, zorder=zorder + 5
    )
    draw_flow_arrow(
        ax, tuple(x1_cg), tuple(x_star),
        color=PALETTE["terracotta"], lw=2.35, mutation_scale=13.5, zorder=zorder + 5
    )

    ax.plot(
        x0[0], x0[1], marker="o", markersize=6.8,
        markerfacecolor=PALETTE["navy_deep"], markeredgecolor="white",
        markeredgewidth=0.9, zorder=zorder + 7
    )
    ax.plot(
        x1_cg[0], x1_cg[1], marker="o", markersize=6.2,
        markerfacecolor=PALETTE["terracotta"], markeredgecolor="white",
        markeredgewidth=0.8, zorder=zorder + 7
    )
    ax.plot(
        x_star[0], x_star[1], marker="*", markersize=12.5,
        markerfacecolor=PALETTE["amber_acc"], markeredgecolor=PALETTE["navy_deep"],
        markeredgewidth=0.85, zorder=zorder + 8
    )

    crisp_text(
        ax, x0[0] - 0.14, x0[1] - 0.10,
        r"$\mathbf{x}^{(0)}$",
        color=PALETTE["navy_deep"], stroke_w=0.20,
        fontsize=11.0, fontweight="bold", ha="right", va="top", zorder=zorder + 9
    )
    mid_p0 = 0.48 * (x0 + x1_cg)
    crisp_text(
        ax, mid_p0[0] - 0.06, mid_p0[1] + 0.16,
        r"$\mathbf{p}^{(0)}$",
        color=PALETTE["terracotta"], stroke_w=0.21, mask_col=PALETTE["water_1"], pad=0.02,
        fontsize=11.0, fontweight="bold", ha="center", va="bottom", zorder=zorder + 9
    )
    crisp_text(
        ax, x1_cg[0] + 0.18, x1_cg[1] + 0.04,
        r"$\mathbf{x}^{(1)}$",
        color=PALETTE["terracotta"], stroke_w=0.20, mask_col=PALETTE["water_1"], pad=0.02,
        fontsize=10.6, fontweight="bold", ha="left", va="center", zorder=zorder + 9
    )
    mid_p1 = 0.48 * (x1_cg + x_star)
    crisp_text(
        ax, mid_p1[0] + 0.18, mid_p1[1] - 0.04,
        r"$\mathbf{p}^{(1)}$",
        color=PALETTE["terracotta"], stroke_w=0.21, mask_col=PALETTE["water_3"], pad=0.02,
        fontsize=11.2, fontweight="bold", ha="left", va="center", zorder=zorder + 9
    )
    crisp_text(
        ax, x_star[0] - 0.08, x_star[1] + 0.20,
        r"$\mathbf{x}_{\mathrm{CG}}$",
        color=PALETTE["navy_deep"], stroke_w=0.22, mask_col=PALETTE["water_4"], pad=0.02,
        fontsize=11.4, fontweight="bold", ha="right", va="bottom", zorder=zorder + 9
    )

    # Chamada limpa para o zigue-zague fora da elipse
    p_zag = gd_arr[1]
    p_lbl = np.array([cx - 2.05, cy + 1.34])
    ax.plot(p_zag[0], p_zag[1], marker="o", markersize=3.2, color=PALETTE["ink_muted"], zorder=zorder + 8)
    ax.plot([p_lbl[0] + 0.06, p_zag[0]], [p_lbl[1] - 0.05, p_zag[1]],
            color=PALETTE["ink_muted"], lw=0.85, zorder=zorder + 8)
    crisp_text(
        ax, p_lbl[0], p_lbl[1],
        "zigue-zague (sem conjugação)",
        color=PALETTE["ink_muted"], stroke_w=0.12,
        fontsize=9.2, fontstyle="italic", ha="center", va="bottom", zorder=zorder + 9
    )

    return x_star


# ---------------------------------------------------------------------------
# 3. Construção Principal (12.8 x 8.0 pol — Alta Legibilidade no Notebook!)
# ---------------------------------------------------------------------------
def build_figure(show=False, return_paths=False):
    fig, ax = plt.subplots(figsize=(12.8, 8.0), dpi=300)
    fig.patch.set_facecolor(PALETTE["bg_canvas"])
    ax.set_facecolor(PALETTE["bg_canvas"])

    X_MIN, X_MAX = -8.00, 8.00
    Y_MIN, Y_MAX = -5.00, 5.00
    X_L, X_R = -7.72, 7.72

    # =======================================================================
    # CABEÇALHO EDITORIAL ABERTO (Apenas filetes horizontais booktabs)
    # =======================================================================
    ax.plot([X_L, X_R], [4.80, 4.80], color=PALETTE["rule_dark"], lw=1.55, zorder=15)
    ax.plot([X_L, X_R], [4.71, 4.71], color=PALETTE["rule_dark"], lw=0.60, zorder=15)

    crisp_text(
        ax, 0.0, 4.35,
        "Validação Isolada do Gradiente Conjugado e Roteiro de Investigação Espectral",
        color=PALETTE["navy_deep"], stroke_w=0.23,
        fontsize=13.2, fontweight="bold", ha="center", va="center", zorder=25
    )

    ax.plot([X_L, X_R], [4.00, 4.00], color=PALETTE["rule_light"], lw=0.90, zorder=15)

    # =======================================================================
    # FLUXO SUPERIOR: CICLO MANUFATURADO FECHADO (x_exata -> b -> CG -> Check)
    # =======================================================================
    cx_ex, cy_ex = -6.32, 1.88
    draw_exact_solution_medallion(ax, cx_ex, cy_ex, r=0.95, zorder=12)

    crisp_text(
        ax, cx_ex, 3.38,
        "Solução Conhecida",
        color=PALETTE["navy_deep"], stroke_w=0.19,
        fontsize=10.8, fontweight="bold", ha="center", va="center", zorder=20
    )
    crisp_text(
        ax, cx_ex, 3.04,
        "(fora do passo de tempo)",
        color=PALETTE["ink_muted"], stroke_w=0.12,
        fontsize=9.4, fontstyle="italic", ha="center", va="center", zorder=20
    )

    # Arco superior x_exata -> b = A x_exata
    cx_b, cy_b = -2.28, 1.88
    r_b = 0.88

    draw_flow_arrow(
        ax, (cx_ex + 0.72, cy_ex + 0.68), (cx_b - 0.68, cy_b + 0.64),
        color=PALETTE["petrol"], lw=2.3, mutation_scale=14.5,
        connectionstyle="arc3,rad=-0.42", zorder=18
    )

    cx_op, cy_op = -4.30, 3.16
    ax.add_patch(Circle(
        (cx_op, cy_op), 0.36,
        facecolor=PALETTE["bg_canvas"], edgecolor=PALETTE["petrol"],
        linewidth=1.7, zorder=22
    ))
    crisp_text(
        ax, cx_op, cy_op, r"$A$",
        color=PALETTE["petrol"], stroke_w=0.22,
        fontsize=12.4, fontweight="bold", ha="center", va="center", zorder=23
    )
    crisp_text(
        ax, cx_op, cy_op + 0.50,
        "Operador Matrix-Free",
        color=PALETTE["ink_secondary"], stroke_w=0.15,
        fontsize=9.6, fontweight="bold", ha="center", va="center", zorder=23
    )

    # Medalhão b = A x_exata
    ax.add_patch(Circle(
        (cx_b, cy_b), r_b,
        facecolor=PALETTE["water_2"], edgecolor=PALETTE["navy_deep"],
        linewidth=1.7, zorder=14
    ))
    crisp_text(
        ax, cx_b, cy_b + 0.08,
        r"$\mathbf{b} = A\mathbf{x}_{\mathrm{exata}}$",
        color=PALETTE["navy_deep"], stroke_w=0.21,
        fontsize=11.4, fontweight="bold", ha="center", va="center", zorder=18
    )
    crisp_text(
        ax, cx_b, cy_b - 0.34,
        "lado direito exato",
        color=PALETTE["ink_muted"], stroke_w=0.12,
        fontsize=9.0, fontstyle="italic", ha="center", va="center", zorder=18
    )

    # Seta de entrada no solver CG puro (M = I)
    cx_bowl, cy_bowl = 4.25, 1.92
    draw_flow_arrow(
        ax, (cx_b + r_b + 0.08, cy_b), (cx_bowl - 2.75, cy_bowl),
        color=PALETTE["navy_deep"], lw=2.3, mutation_scale=14.5, zorder=20
    )
    x_mid_in = 0.5 * (cx_b + r_b + cx_bowl - 2.75)
    crisp_text(
        ax, x_mid_in, cy_b + 0.30,
        r"Resolve $A\mathbf{x} = \mathbf{b}$",
        color=PALETTE["navy_deep"], stroke_w=0.19,
        fontsize=10.6, fontweight="bold", ha="center", va="bottom", zorder=22
    )
    crisp_text(
        ax, x_mid_in, cy_b - 0.26,
        "CG puro ($M = I$):\n1 só frente a depurar",
        color=PALETTE["amber_acc"], stroke_w=0.15,
        fontsize=9.2, fontweight="bold", ha="center", va="top",
        linespacing=1.18, zorder=22
    )

    # Bacia quadrática grande à direita-centro
    crisp_text(
        ax, cx_bowl + 0.35, 3.62,
        r"Direções de busca $A$-conjugadas: $\;(\mathbf{p}^{(i)})^\top A\,\mathbf{p}^{(j)} = 0$",
        color=PALETTE["navy_deep"], stroke_w=0.19,
        fontsize=10.8, fontweight="bold", ha="center", va="center", zorder=22
    )
    x_star_pt = draw_large_cg_bowl(ax, cx_bowl, cy_bowl, zorder=10)

    # Grande Arco de Retorno e Verificação (com ampla folga abaixo da elipse!)
    cx_ver, cy_ver = -1.15, -0.10
    p_v0 = np.array([cx_bowl - 0.12, cy_bowl - 1.52])
    p_v1 = np.array([cx_ex + 0.22, cy_ex - 0.98])
    p_ctrl = 2.0 * np.array([cx_ver, cy_ver]) - 0.5 * (p_v0 + p_v1)
    ts_v = np.linspace(0.0, 0.97, 90)
    arc_pts = (
        ((1.0 - ts_v) ** 2)[:, None] * p_v0
        + (2.0 * (1.0 - ts_v) * ts_v)[:, None] * p_ctrl
        + (ts_v ** 2)[:, None] * p_v1
    )
    ax.plot(arc_pts[:, 0], arc_pts[:, 1], color=PALETTE["teal_deep"], lw=2.35, zorder=21)
    draw_flow_arrow(
        ax, tuple(arc_pts[-3]), tuple(p_v1),
        color=PALETTE["teal_deep"], lw=2.35, mutation_scale=15.0, zorder=21
    )
    ax.plot(
        [x_star_pt[0], p_v0[0]], [x_star_pt[1] - 0.14, p_v0[1]],
        color=PALETTE["teal_deep"], lw=1.30, ls="--", zorder=20
    )

    ax.add_patch(Circle(
        (cx_ver, cy_ver), 0.30,
        facecolor=PALETTE["teal_deep"], edgecolor=PALETTE["bg_canvas"],
        linewidth=1.6, zorder=24
    ))
    crisp_text(
        ax, cx_ver, cy_ver, r"$\checkmark$",
        color=PALETTE["bg_canvas"], stroke_w=0.24,
        fontsize=12.0, fontweight="bold", ha="center", va="center", zorder=25
    )
    crisp_text(
        ax, cx_ver + 0.55, cy_ver - 0.46,
        r"Recuperação exata: $\;\|\mathbf{x}_{\mathrm{CG}} - \mathbf{x}_{\mathrm{exata}}\|_\infty < \mathrm{tol}"
        r"\quad\text{e}\quad"
        r"\|\mathbf{b} - A\mathbf{x}_{\mathrm{CG}}\|_2 / \|\mathbf{b}\|_2 < \mathrm{tol}$",
        color=PALETTE["teal_deep"], stroke_w=0.18, mask_bg=True, pad=0.03,
        fontsize=10.4, fontweight="bold", ha="center", va="center", zorder=25
    )

    # =======================================================================
    # FLUXO INFERIOR: SEQUÊNCIA EVOLUTIVA HORIZONTAL (1 ---> 2 ---> 3)
    # =======================================================================
    ax.plot([X_L, X_R], [-1.00, -1.00], color=PALETTE["rule_light"], lw=0.85, ls="--", zorder=10)
    crisp_text(
        ax, 0.0, -1.00,
        "   Sequência Metodológica da Investigação   ",
        color=PALETTE["navy_deep"], stroke_w=0.19, mask_bg=True, pad=0.05,
        fontsize=10.8, fontweight="bold", ha="center", va="center", zorder=18
    )

    # Coordenadas dos 3 marcos horizontais amplos
    xm1, xm2, xm3 = -5.25, 0.00, 5.25
    ym_hdr = -1.62
    r_m = 0.34

    # Setas de fluxo encadeando 1 -> 2 e 2 -> 3
    draw_flow_arrow(
        ax, (-3.15, -2.55), (-2.15, -2.55),
        color=PALETTE["navy_deep"], lw=2.35, mutation_scale=15.0,
        connectionstyle="arc3,rad=0.14", zorder=22
    )
    draw_flow_arrow(
        ax, (2.15, -2.55), (3.15, -2.55),
        color=PALETTE["navy_deep"], lw=2.35, mutation_scale=15.0,
        connectionstyle="arc3,rad=0.14", zorder=22
    )

    stages_spec = [
        (xm1, "1", PALETTE["petrol"],    "CG sem Precondicionamento", "Referência inicial (Etapa 3.3.4)"),
        (xm2, "2", PALETTE["teal_deep"], "CG + Jacobi, SSOR e Outros", "Comparação controlada (Etapa 4)"),
        (xm3, "3", PALETTE["terracotta"], "Condicionamento e Espectro", r"Por que diferem? ($\kappa = \lambda_{\max}/\lambda_{\min}$)"),
    ]
    for xm, ns, col_s, t_main, t_sub in stages_spec:
        bx_m = xm - 2.10
        ax.add_patch(Circle(
            (bx_m, ym_hdr), r_m,
            facecolor=col_s, edgecolor=PALETTE["bg_canvas"], linewidth=1.3, zorder=22
        ))
        ax.add_patch(Circle(
            (bx_m, ym_hdr), r_m + 0.06,
            facecolor="none", edgecolor=col_s, linewidth=0.85, alpha=0.65, zorder=21
        ))
        crisp_text(
            ax, bx_m, ym_hdr, ns,
            color=PALETTE["bg_canvas"], stroke_w=0.22,
            fontsize=11.5, fontweight="bold", ha="center", va="center", zorder=24
        )
        crisp_text(
            ax, bx_m + 0.48, ym_hdr + 0.14, t_main,
            color=col_s, stroke_w=0.19,
            fontsize=10.5, fontweight="bold", ha="left", va="center", zorder=22
        )
        crisp_text(
            ax, bx_m + 0.48, ym_hdr - 0.22, t_sub,
            color=PALETTE["ink_secondary"], stroke_w=0.14,
            fontsize=9.5, fontstyle="italic", ha="left", va="center", zorder=22
        )

    # --- Gráfico aberto do Marco 1 (Curva de referência do resíduo) ---
    x_g1, y_g1, w_g, h_g = xm1 - 1.85, -3.98, 3.60, 1.48
    ax.plot([x_g1, x_g1], [y_g1, y_g1 + h_g], color=PALETTE["ink_primary"], lw=1.15, zorder=16)
    ax.plot([x_g1, x_g1 + w_g], [y_g1, y_g1], color=PALETTE["ink_primary"], lw=1.15, zorder=16)
    ks1 = np.linspace(0.0, 0.96, 60)
    ys1 = y_g1 + h_g * (0.86 * np.exp(-2.3 * ks1) + 0.08 * (1.0 - ks1))
    ax.plot([x_g1, x_g1 + w_g], [y_g1 + 0.18 * h_g, y_g1 + 0.18 * h_g],
            color=PALETTE["ink_muted"], lw=0.85, ls=":", zorder=15)
    ax.plot(x_g1 + ks1 * w_g, ys1, color=PALETTE["petrol"], lw=2.2, zorder=18)
    crisp_text(
        ax, x_g1 + 0.42, y_g1 + h_g + 0.02, r"resíduo $\|\mathbf{r}^{(k)}\|_2$",
        color=PALETTE["petrol"], stroke_w=0.15, fontsize=9.6, fontweight="bold", ha="left", va="bottom", zorder=19
    )
    crisp_text(
        ax, x_g1 + w_g - 0.05, y_g1 + 0.22 * h_g, r"$\mathrm{tol}$",
        color=PALETTE["ink_muted"], stroke_w=0.13, fontsize=9.2, ha="right", va="bottom", zorder=19
    )
    crisp_text(
        ax, x_g1 + 0.5 * w_g, y_g1 - 0.28, "Mede o comportamento base puro",
        color=PALETTE["ink_secondary"], stroke_w=0.14, fontsize=9.4, ha="center", va="center", zorder=19
    )

    # --- Gráfico aberto do Marco 2 (Comparação CG vs Jacobi vs SSOR) ---
    x_g2, y_g2 = xm2 - 1.85, -3.98
    ax.plot([x_g2, x_g2], [y_g2, y_g2 + h_g], color=PALETTE["ink_primary"], lw=1.15, zorder=16)
    ax.plot([x_g2, x_g2 + w_g], [y_g2, y_g2], color=PALETTE["ink_primary"], lw=1.15, zorder=16)
    ks_b = np.linspace(0.0, 0.96, 60)
    yb2 = y_g2 + h_g * (0.88 * np.exp(-1.25 * ks_b) + 0.10)
    ks_j = np.linspace(0.0, 0.65, 45)
    yj2 = y_g2 + h_g * (0.88 * np.exp(-3.4 * ks_j) + 0.05 * (1.0 - ks_j / 0.65))
    ks_s = np.linspace(0.0, 0.25, 35)
    ys2 = y_g2 + h_g * (0.88 * np.exp(-9.5 * ks_s) + 0.04 * (1.0 - ks_s / 0.25))

    ax.plot(x_g2 + ks_b * w_g, yb2, color=PALETTE["petrol"], lw=1.55, ls="--", zorder=17)
    ax.plot(x_g2 + ks_j * w_g, yj2, color=PALETTE["teal_deep"], lw=2.15, zorder=18)
    ax.plot(x_g2 + ks_s * w_g, ys2, color=PALETTE["terracotta"], lw=2.25, zorder=19)

    crisp_text(
        ax, x_g2 + 0.96 * w_g, yb2[-1] + 0.12, "CG base",
        color=PALETTE["petrol"], stroke_w=0.15, fontsize=9.3, fontweight="bold", ha="right", va="bottom", zorder=20
    )
    crisp_text(
        ax, x_g2 + 0.67 * w_g, yj2[-1] + 0.05, "Jacobi",
        color=PALETTE["teal_deep"], stroke_w=0.15, fontsize=9.3, fontweight="bold", ha="left", va="bottom", zorder=20
    )
    crisp_text(
        ax, x_g2 + 0.26 * w_g, ys2[-1] + 0.04, "SSOR",
        color=PALETTE["terracotta"], stroke_w=0.15, fontsize=9.3, fontweight="bold", ha="left", va="bottom", zorder=20
    )
    crisp_text(
        ax, x_g2 + 0.5 * w_g, y_g2 - 0.28, r"Aceleração via $M^{-1}A$ (iterações $k$)",
        color=PALETTE["ink_secondary"], stroke_w=0.14, fontsize=9.4, ha="center", va="center", zorder=19
    )

    # --- Diagrama espectral aberto do Marco 3 (Autovalores espalhados vs agrupados) ---
    x_g3 = xm3 - 1.85
    y_ax_hi = -2.72
    y_ax_lo = -3.68
    for ya in (y_ax_hi, y_ax_lo):
        draw_flow_arrow(
            ax, (x_g3, ya), (x_g3 + w_g + 0.12, ya),
            color=PALETTE["ink_muted"], lw=1.10, mutation_scale=10.0, zorder=16
        )

    for ev in [0.08, 0.18, 0.31, 0.46, 0.63, 0.79, 0.92]:
        ax.plot(
            x_g3 + ev * w_g, y_ax_hi, marker="|", markersize=10.0,
            markeredgewidth=1.8, color=PALETTE["petrol"], zorder=18
        )
    crisp_text(
        ax, x_g3, y_ax_hi + 0.22, r"$\sigma(A)$ espalhado ($\kappa$ grande)",
        color=PALETTE["petrol"], stroke_w=0.15, fontsize=9.5, fontweight="bold", ha="left", va="bottom", zorder=19
    )

    for ev in [0.43, 0.47, 0.50, 0.53, 0.56, 0.59, 0.63]:
        ax.plot(
            x_g3 + ev * w_g, y_ax_lo, marker="|", markersize=10.0,
            markeredgewidth=1.9, color=PALETTE["terracotta"], zorder=18
        )
    crisp_text(
        ax, x_g3, y_ax_lo + 0.22, r"$\sigma(M^{-1/2}AM^{-1/2})$ agrupado ($\kappa \to 1$)",
        color=PALETTE["terracotta"], stroke_w=0.15, fontsize=9.4, fontweight="bold", ha="left", va="bottom", zorder=19
    )
    crisp_text(
        ax, x_g3 + 0.5 * w_g, -4.26,
        r"Taxa ligada a $(\sqrt{\kappa}-1)/(\sqrt{\kappa}+1)$",
        color=PALETTE["ink_secondary"], stroke_w=0.14, fontsize=9.4, ha="center", va="center", zorder=19
    )

    # Fechamento inferior booktabs
    ax.plot([X_L, X_R], [-4.68, -4.68], color=PALETTE["rule_dark"], lw=0.60, zorder=15)
    ax.plot([X_L, X_R], [-4.77, -4.77], color=PALETTE["rule_dark"], lw=1.55, zorder=15)

    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_aspect("equal")
    ax.axis("off")

    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = FIGURES_DIR / "swe_conjugate_gradient_flow.svg"
    pdf_path = FIGURES_DIR / "swe_conjugate_gradient_flow.pdf"
    png_path = FIGURES_DIR / "swe_conjugate_gradient_flow.png"

    fig.savefig(svg_path, format="svg", facecolor=fig.get_facecolor())
    fig.savefig(pdf_path, format="pdf", facecolor=fig.get_facecolor())
    fig.savefig(png_path, format="png", dpi=300, facecolor=fig.get_facecolor())

    if show:
        plt.show()
    plt.close(fig)

    paths = {"svg": svg_path, "pdf": pdf_path, "png": png_path}
    if return_paths:
        return paths
    for fmt, p in paths.items():
        print(f"Saved ({fmt}): {p}")


if __name__ == "__main__":
    build_figure()
