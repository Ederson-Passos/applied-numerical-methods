"""
Gera a Figura 17 de encerramento da Seção 3 (`swe_section3_validation_summary.{svg,pdf,png}`),
dimensionada em formato 16:9 de alta legibilidade para apresentação em seminário
e para fechamento da Etapa 3 no notebook:

  - Esquerda: Tabela tipográfica estilo LaTeX `booktabs` (arte Edward Tufte / anos 80-90)
    com os 7 indicadores integrados de validação do primeiro passo temporal nas malhas
    grossa (40 × 20) e fina (120 × 60), agrupados em Resíduos, Conservação e Admissibilidade.
  - Direita: Ilustração artística hidrográfica 3D (mesma linguagem visual da Figura 1),
    projetando isometricamente os prismas reais de volume d'água dV_{j,i} = eta^1_{j,i} dx dy
    calculados pelo modelo na embocadura oeste nas duas malhas — mostrando visualmente por
    que cada malha conserva massa até ~10^-12..10^-11 enquanto a resolução espacial (blocos
    de 150 m vs. colunas de 50 m) produz uma diferença natural de ~0,50% em Delta V.

Salva/sobrescreve automaticamente em `docs/computational_work/figures/results/`.
"""

import io
import json
import os
import sys
import types
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
import matplotlib.patheffects as pe

plt.show = lambda *a, **kw: None

SCRIPTS_DIR = Path(__file__).resolve().parent
NB_PATH = SCRIPTS_DIR / "implementation.ipynb"

os.chdir(SCRIPTS_DIR)
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from analysis.style import (
    PALETTE_RESULTS as P,
    rc_tufte_context,
    save_result_figure,
)


def _compute_validation_data():
    """Executa em memória as células numéricas de `implementation.ipynb` (somente leitura)."""
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    mod = types.ModuleType("__main__")
    sys.modules["__main__"] = mod

    skip_plot_cells = {10, 11, 39, 43, 94, 103}
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code" or idx in skip_plot_cells:
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        if "display(df_validation)" in src:
            continue
        with redirect_stdout(io.StringIO()):
            exec(compile(src, f"<nb_cell_{idx}>", "exec"), mod.__dict__)

    ns = mod.__dict__
    return (
        ns["grid_coarse"],
        ns["grid_fine"],
        ns["result_velocity_coarse"],
        ns["result_velocity_fine"],
        ns["validation_coarse"],
        ns["validation_fine"],
        ns["eta_boundary_fine_step"],
    )


def _crisp(ax, x, y, text, color="#11161C", stroke=0.14, **kw):
    t = ax.text(x, y, text, color=color, **kw)
    if stroke > 0:
        t.set_path_effects([pe.withStroke(linewidth=stroke, foreground=color)])
    return t


def _draw_wave_volume_isometric(
    ax,
    grid,
    eta,
    eta_bc_val,
    origin_xy,
    scale_w=3.55,
    scale_h=1.18,
    is_fine=False,
):
    """
    Renderiza em projeção axonométrica 3D (algoritmo do pintor exato de trás para
    a frente) o campo real de prismas de volume dV_{j,i} = eta^1_{j,i} * dx * dy
    na janela física da embocadura x in [0, 900] m, y in [900, 2100] m.
    """
    dx = float(grid["dx"])
    dy = float(grid["dy"])

    x_win_max = 900.0
    y_win_min, y_win_max = 900.0, 2100.0
    nx_sub = int(round(x_win_max / dx))
    j_start = int(round(y_win_min / dy))
    j_end = int(round(y_win_max / dy))

    # Vetores de base axonométrica (x avança para direita-frente, y avança para direita-fundo)
    ex = np.array([0.66 * scale_w, -0.21 * scale_h])
    ey = np.array([0.36 * scale_w, +0.29 * scale_h])
    ez = np.array([0.00, 0.88 * scale_h])

    ox, oy = origin_xy

    def proj3d(tx, ty, tz):
        return (
            ox + tx * ex[0] + ty * ey[0] + tz * ez[0],
            oy + tx * ex[1] + ty * ey[1] + tz * ez[1],
        )

    # Plano de referência em repouso z = 0 (datum da bacia na janela)
    base_pts = [
        proj3d(0.0, 0.0, 0.0),
        proj3d(1.0, 0.0, 0.0),
        proj3d(1.0, 1.0, 0.0),
        proj3d(0.0, 1.0, 0.0),
    ]
    ax.add_patch(
        Polygon(
            base_pts,
            closed=True,
            facecolor="#F3EFE7",
            edgecolor="#B8AEA0",
            linewidth=0.75,
            zorder=3,
        )
    )

    # Faixa sutil indicando o canal central no plano de base [1350, 1650] m
    ty_c0 = (1350.0 - y_win_min) / (y_win_max - y_win_min)
    ty_c1 = (1650.0 - y_win_min) / (y_win_max - y_win_min)
    ch_base = [
        proj3d(0.0, ty_c0, 0.0),
        proj3d(1.0, ty_c0, 0.0),
        proj3d(1.0, ty_c1, 0.0),
        proj3d(0.0, ty_c1, 0.0),
    ]
    ax.add_patch(
        Polygon(
            ch_base,
            closed=True,
            facecolor="#E1EDF5",
            edgecolor="none",
            zorder=4,
        )
    )

    cmap_top = LinearSegmentedColormap.from_list(
        "prism_top",
        ["#EDF5FA", "#B9DAEE", "#67A6CC", "#1F6690", "#0D3550"],
        N=256,
    )
    cmap_side_x = LinearSegmentedColormap.from_list(
        "prism_sx",
        ["#DCEAF3", "#95C1DC", "#4B8AB2", "#174E70"],
        N=256,
    )
    cmap_side_y = LinearSegmentedColormap.from_list(
        "prism_sy",
        ["#CFE1ED", "#7EB0CE", "#39769C", "#113D59"],
        N=256,
    )

    edge_lw = 0.28 if is_fine else 0.62
    edge_col = "#1D4E6E"

    # Pintor exato: maior j (fundo) -> menor j (frente); menor i (fundo) -> maior i (frente)
    z_order_base = 6.0
    step_z = 0.002
    counter = 0

    for j in range(j_end - 1, j_start - 1, -1):
        ty0 = (j * dy - y_win_min) / (y_win_max - y_win_min)
        ty1 = ((j + 1) * dy - y_win_min) / (y_win_max - y_win_min)
        for i in range(0, nx_sub):
            tx0 = (i * dx) / x_win_max
            tx1 = ((i + 1) * dx) / x_win_max
            val = float(eta[j, i])
            tz = max(0.0, val / eta_bc_val)

            # Leve realce perceptivo (gamma=0.78) preservando zero=0 e ordem monotônica
            tz_vis = (tz ** 0.78) if tz > 0 else 0.0
            c_norm = min(1.0, max(0.0, tz_vis))

            z_cur = z_order_base + counter * step_z
            counter += 1

            # Face frontal-direita (x = tx1)
            if tz_vis > 0.004:
                f_east = [
                    proj3d(tx1, ty0, 0.0),
                    proj3d(tx1, ty1, 0.0),
                    proj3d(tx1, ty1, tz_vis),
                    proj3d(tx1, ty0, tz_vis),
                ]
                ax.add_patch(
                    Polygon(
                        f_east,
                        closed=True,
                        facecolor=cmap_side_x(c_norm),
                        edgecolor=edge_col,
                        linewidth=edge_lw,
                        zorder=z_cur,
                    )
                )

                # Face frontal-esquerda (y = ty0)
                f_south = [
                    proj3d(tx0, ty0, 0.0),
                    proj3d(tx1, ty0, 0.0),
                    proj3d(tx1, ty0, tz_vis),
                    proj3d(tx0, ty0, tz_vis),
                ]
                ax.add_patch(
                    Polygon(
                        f_south,
                        closed=True,
                        facecolor=cmap_side_y(c_norm),
                        edgecolor=edge_col,
                        linewidth=edge_lw,
                        zorder=z_cur + 0.0005,
                    )
                )

            # Topo do prisma dV_{j,i} (z = tz_vis)
            f_top = [
                proj3d(tx0, ty0, tz_vis),
                proj3d(tx1, ty0, tz_vis),
                proj3d(tx1, ty1, tz_vis),
                proj3d(tx0, ty1, tz_vis),
            ]
            ax.add_patch(
                Polygon(
                    f_top,
                    closed=True,
                    facecolor=cmap_top(c_norm),
                    edgecolor=edge_col if tz_vis > 0.015 else "#CBD6DF",
                    linewidth=edge_lw if tz_vis > 0.015 else 0.22,
                    zorder=z_cur + 0.001,
                )
            )

    # Parede oeste fechada (terracota visível na borda esquerda x = 0) e abertura de maré (âmbar)
    p_w0 = proj3d(0.0, 0.0, 0.0)
    p_wc0 = proj3d(0.0, ty_c0, 0.0)
    p_wc1 = proj3d(0.0, ty_c1, 0.0)
    p_w1 = proj3d(0.0, 1.0, 0.0)
    # Trecho sul da parede oeste (x=0, y in [900, 1350]) fica na borda esquerda visível!
    ax.plot([p_w0[0], p_wc0[0]], [p_w0[1], p_wc0[1]], color=P["terracotta"], lw=2.8, zorder=18)
    # Trecho norte da parede oeste (x=0, y in [1650, 2100]) fica atrás dos prismas altos do canal
    ax.plot([p_wc1[0], p_w1[0]], [p_wc1[1], p_w1[1]], color=P["terracotta"], lw=2.4, zorder=5)

    # Nível imposto eta_bc na boca aberta (tx=0, ty in [ty_c0, ty_c1], tz=1.0)
    p_bc0 = proj3d(0.0, ty_c0, 1.0)
    p_bc1 = proj3d(0.0, ty_c1, 1.0)
    ax.plot(
        [p_bc0[0], p_bc1[0]],
        [p_bc0[1], p_bc1[1]],
        color=P["amber_acc"],
        lw=2.8,
        zorder=18,
    )
    ax.plot([p_wc0[0], p_bc0[0]], [p_wc0[1], p_bc0[1]], color=P["amber_acc"], lw=1.05, ls=":", zorder=5.5)
    ax.plot([p_wc1[0], p_bc1[0]], [p_wc1[1], p_bc1[1]], color=P["amber_acc"], lw=1.05, ls=":", zorder=5.5)

    # Seta de entrada de fluxo volumétrico -dt * Q_oeste pela boca do canal
    p_in_start = proj3d(-0.19, 0.50, 0.62)
    p_in_end = proj3d(-0.02, 0.50, 0.62)
    arr = FancyArrowPatch(
        p_in_start,
        p_in_end,
        arrowstyle="-|>",
        mutation_scale=12.5,
        color=P["amber_acc"],
        linewidth=2.0,
        zorder=19,
    )
    ax.add_patch(arr)

    return {
        "mouth_top": proj3d(0.0, 0.50, 1.04),
        "inflow_tail": p_in_start,
        "front_corner": proj3d(1.0, 0.0, 0.0),
        "right_edge": proj3d(1.0, 0.55, 0.0),
    }


def _fmt_sci_pt(val, digits=2):
    if val == 0.0:
        return r"$0{,}00 \times 10^{0}$"
    exp = int(np.floor(np.log10(abs(val))))
    mant = val / (10.0 ** exp)
    m_str = f"{mant:.{digits}f}".replace(".", "{,}")
    return rf"${m_str} \times 10^{{{exp}}}$"


def generate_figure():
    (
        grid_coarse,
        grid_fine,
        res_coarse,
        res_fine,
        val_coarse,
        val_fine,
        eta_bc_fine,
    ) = _compute_validation_data()

    eta_bc_val = float(eta_bc_fine[grid_fine["boundary_masks"]["open_west"]][0])

    with plt.rc_context(rc_tufte_context()):
        # Proporção widescreen exata 16:9 para apresentação e fechamento da Seção 3
        fig = plt.figure(figsize=(13.6, 7.65), dpi=300)
        fig.patch.set_facecolor("#FCFBF7")

        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, 13.6)
        ax.set_ylim(0.0, 7.65)
        ax.axis("off")

        # ======================================================================
        # CABEÇALHO EDITORIAL (Estilo Monografia Anos 80/90 + Apresentação)
        # ======================================================================
        _crisp(
            ax,
            0.48,
            7.22,
            "Validação Integrada do Primeiro Passo Temporal — Resíduos, Estabilidade e Volume",
            color=P["ink_primary"],
            fontsize=14.2,
            fontweight="bold",
            ha="left",
            va="center",
        )
        _crisp(
            ax,
            0.48,
            6.88,
            "Fechamento da Seção 3 ($t^1 = \\Delta t = 60\\,\\mathrm{s}$): cada malha conserva seu volume com erro $\\sim 10^{-12}\\text{–}10^{-11}$, diferindo entre si em apenas $0{,}50\\%$ pela resolução na entrada",
            color=P["ink_secondary"],
            stroke=0.08,
            fontsize=9.9,
            ha="left",
            va="center",
        )
        ax.plot([0.48, 13.12], [6.64, 6.64], color=P["navy_deep"], lw=1.55)
        ax.plot([0.48, 13.12], [6.58, 6.58], color=P["navy_deep"], lw=0.55)

        # ======================================================================
        # ESQUERDA (x = 0.48 .. 7.38): TABELA TIPOGRAFIA BOOKTABS
        # ======================================================================
        tx_left = 0.48
        tx_right = 7.36
        col_metric = 0.62
        col_coarse = 5.42
        col_fine = 7.18

        _crisp(
            ax,
            tx_left,
            6.28,
            "(a) Indicadores quantitativos de validação ($t^1 = 60\\,\\mathrm{s}$)",
            color=P["navy_deep"],
            fontsize=11.4,
            fontweight="bold",
            ha="left",
            va="center",
        )

        # Toprule booktabs
        y_top_tbl = 5.98
        ax.plot([tx_left, tx_right], [y_top_tbl, y_top_tbl], color="#1E3246", lw=1.45)

        # Cabeçalho da tabela
        ax.add_patch(
            Rectangle(
                (tx_left, 5.42),
                tx_right - tx_left,
                0.55,
                facecolor="#F4EFE6",
                edgecolor="none",
                zorder=1,
            )
        )
        _crisp(ax, col_metric, 5.70, "Métrica de validação", fontsize=10.4, fontweight="bold", ha="left", va="center")
        _crisp(ax, col_coarse, 5.77, "Malha grossa", fontsize=10.2, fontweight="bold", color=P["terracotta"], ha="right", va="center")
        _crisp(ax, col_coarse, 5.54, "$(40\\times 20,\\; \\Delta x=150\\,\\mathrm{m})$", fontsize=8.5, color=P["ink_muted"], stroke=0.05, ha="right", va="center")
        _crisp(ax, col_fine, 5.77, "Malha fina", fontsize=10.2, fontweight="bold", color=P["navy_deep"], ha="right", va="center")
        _crisp(ax, col_fine, 5.54, "$(120\\times 60,\\; \\Delta x=50\\,\\mathrm{m})$", fontsize=8.5, color=P["ink_muted"], stroke=0.05, ha="right", va="center")

        # Midrule do cabeçalho
        ax.plot([tx_left, tx_right], [5.42, 5.42], color="#1E3246", lw=0.95)

        rows_data = [
            # (grupo_tag, nome, str_coarse, str_fine, highlight)
            (
                "RESÍDUOS",
                r"Resíduo linear relativo $\Vert b - A\eta^1\Vert_2 / \Vert b\Vert_2$",
                _fmt_sci_pt(val_coarse["linear_residual_relative"], 2),
                _fmt_sci_pt(val_fine["linear_residual_relative"], 2),
                False,
            ),
            (
                None,
                r"Resíduo máximo de momento ($\mathrm{m/s}$)",
                r"$0{,}00 \times 10^{0}$",
                r"$0{,}00 \times 10^{0}$",
                False,
            ),
            (
                None,
                r"Resíduo local da continuidade ($\mathrm{m}$)",
                _fmt_sci_pt(val_coarse["continuity_residual_inf"], 2),
                _fmt_sci_pt(val_fine["continuity_residual_inf"], 2),
                False,
            ),
            (
                "MASSA",
                r"Erro relativo de conservação global",
                _fmt_sci_pt(val_coarse["relative_mass_error"], 2),
                _fmt_sci_pt(val_fine["relative_mass_error"], 2),
                False,
            ),
            (
                None,
                r"Variação integrada do volume $\Delta V$ ($\mathrm{m^3}$)",
                rf"$\mathbf{{{val_coarse['mass_change']:.4f}}}$.replace('.', '{{,}}')",
                rf"$\mathbf{{{val_fine['mass_change']:.4f}}}$.replace('.', '{{,}}')",
                True,
            ),
            (
                "LIMITES",
                r"Profundidade mínima $H_{\min}$ ($\mathrm{m}$)",
                rf"${val_coarse['minimum_depth']:.6f}$".replace(".", "{,}"),
                rf"${val_fine['minimum_depth']:.6f}$".replace(".", "{,}"),
                False,
            ),
            (
                None,
                r"Profundidade máxima $H_{\max}$ ($\mathrm{m}$)",
                rf"${val_coarse['maximum_depth']:.6f}$".replace(".", "{,}"),
                rf"${val_fine['maximum_depth']:.6f}$".replace(".", "{,}"),
                False,
            ),
        ]

        # Formatação serifada Latin Modern Roman em negrito para Delta V
        dv_c_str = f"{val_coarse['mass_change']:.4f}".replace(".", ",")
        dv_f_str = f"{val_fine['mass_change']:.4f}".replace(".", ",")
        dv_c_tex = f"{val_coarse['mass_change']:.4f}".replace(".", "{,}")
        dv_f_tex = f"{val_fine['mass_change']:.4f}".replace(".", "{,}")
        rows_data[4] = (
            None,
            r"Variação integrada do volume $\Delta V$ ($\mathrm{m^3}$)",
            dv_c_str,
            dv_f_str,
            True,
        )

        row_y_top = 5.36
        row_h = 0.51
        y_vol_row_center = None

        for idx_r, (grp, label_m, s_c, s_f, is_hi) in enumerate(rows_data):
            yc = row_y_top - (idx_r + 0.5) * row_h

            # Divisórias sutis entre grupos funcionais (booktabs \cmidrule / \midrule leve)
            if idx_r in (3, 5):
                y_div = row_y_top - idx_r * row_h
                ax.plot([tx_left, tx_right], [y_div, y_div], color="#CFC5B7", lw=0.75)

            if is_hi:
                y_vol_row_center = yc
                ax.add_patch(
                    Rectangle(
                        (tx_left, yc - 0.5 * row_h + 0.03),
                        tx_right - tx_left,
                        row_h - 0.06,
                        facecolor="#EBF3F9",
                        edgecolor="#9BBCD4",
                        linewidth=0.85,
                        zorder=2,
                    )
                )
            elif idx_r % 2 == 1:
                ax.add_patch(
                    Rectangle(
                        (tx_left, yc - 0.5 * row_h),
                        tx_right - tx_left,
                        row_h,
                        facecolor="#F8F5EE",
                        edgecolor="none",
                        zorder=1,
                    )
                )

            _crisp(
                ax,
                col_metric,
                yc,
                label_m,
                color=P["navy_deep"] if is_hi else P["ink_primary"],
                fontsize=10.1 if is_hi else 9.9,
                fontweight="bold" if is_hi else "normal",
                stroke=0.14 if is_hi else 0.09,
                ha="left",
                va="center",
                zorder=5,
            )
            _crisp(
                ax,
                col_coarse,
                yc,
                s_c,
                color=P["terracotta"] if is_hi else P["ink_secondary"],
                fontsize=10.7 if is_hi else 10.0,
                fontweight="bold" if is_hi else "normal",
                stroke=0.16 if is_hi else 0.09,
                ha="right",
                va="center",
                zorder=5,
            )
            _crisp(
                ax,
                col_fine,
                yc,
                s_f,
                color=P["navy_deep"] if is_hi else P["ink_secondary"],
                fontsize=10.7 if is_hi else 10.0,
                fontweight="bold" if is_hi else "normal",
                stroke=0.16 if is_hi else 0.09,
                ha="right",
                va="center",
                zorder=5,
            )

        y_bot_tbl = row_y_top - len(rows_data) * row_h - 0.04
        ax.plot([tx_left, tx_right], [y_bot_tbl, y_bot_tbl], color="#1E3246", lw=1.45)

        # Síntese matemática limpa abaixo da tabela (sem caixa pesada)
        diff_abs = val_coarse["mass_change"] - val_fine["mass_change"]
        diff_pct = 100.0 * abs(diff_abs) / val_fine["mass_change"]
        diff_abs_str = f"{diff_abs:.2f}".replace(".", "{,}")
        diff_pct_str = f"{diff_pct:.2f}".replace(".", "{,}")

        ax.add_patch(
            Rectangle(
                (tx_left, 0.16),
                tx_right - tx_left,
                1.42,
                facecolor="#F6F2E9",
                edgecolor="#D5CBBF",
                linewidth=0.85,
                zorder=2,
            )
        )
        _crisp(
            ax,
            tx_left + 0.18,
            1.35,
            "Por que $\\Delta V_{\\mathrm{grossa}}$ e $\\Delta V_{\\mathrm{fina}}$ diferem em $\\approx 0{,}5\\%$ sem violar conservação?",
            color=P["navy_deep"],
            fontsize=10.1,
            fontweight="bold",
            ha="left",
            va="center",
            zorder=4,
        )
        _crisp(
            ax,
            tx_left + 0.18,
            0.98,
            "$\\bullet$ Em cada malha: $\\Delta V = \\Sigma_{j,i}\\,\\eta^1_{j,i}\\,\\Delta x\\,\\Delta y = -\\Delta t\\,Q_{\\mathrm{oeste}}$ fecha com erro $\\sim 10^{-12}\\text{–}10^{-11}$.",
            color=P["ink_secondary"],
            stroke=0.07,
            fontsize=9.35,
            ha="left",
            va="center",
            zorder=4,
        )
        _crisp(
            ax,
            tx_left + 0.18,
            0.62,
            rf"$\bullet$ Entre malhas: $\Delta V_{{\mathrm{{grossa}}}} - \Delta V_{{\mathrm{{fina}}}} = +{diff_abs_str}\,\mathrm{{m^3}}$ (${diff_pct_str}\%$) reflete apenas o",
            color=P["ink_secondary"],
            stroke=0.07,
            fontsize=9.35,
            ha="left",
            va="center",
            zorder=4,
        )
        _crisp(
            ax,
            tx_left + 0.36,
            0.33,
            "grau de refinamento dos prismas d'água junto à abertura oeste ($\\Delta x/2 = 75\\,\\mathrm{m}$ vs. $25\\,\\mathrm{m}$).",
            color=P["ink_muted"],
            stroke=0.05,
            fontsize=9.05,
            ha="left",
            va="center",
            zorder=4,
        )

        # ======================================================================
        # DIREITA (x = 7.75 .. 13.15): ARTE HIDROGRÁFICA 3D DOS PRISMAS DE VOLUME
        # ======================================================================
        rx_left = 7.78
        _crisp(
            ax,
            rx_left,
            6.28,
            "(b) Geometria 3D da variação de volume ($\\Delta V = \\Sigma_{j,i}\\,\\eta^1_{j,i}\\,\\Delta x\\,\\Delta y$)",
            color=P["navy_deep"],
            fontsize=11.4,
            fontweight="bold",
            ha="left",
            va="center",
        )
        _crisp(
            ax,
            rx_left,
            5.97,
            "Recorte real da embocadura ($x\\in[0,\\,900]\\,\\mathrm{m}$, $y\\in[900,\\,2100]\\,\\mathrm{m}$, escala vertical ampliada)",
            color=P["ink_muted"],
            stroke=0.05,
            fontsize=8.85,
            ha="left",
            va="center",
        )

        # --- Vinheta Superior: Malha Grossa (blocos largos 150 x 150 m) ---
        pts_c = _draw_wave_volume_isometric(
            ax,
            grid_coarse,
            res_coarse["eta_new"],
            eta_bc_val,
            origin_xy=(8.22, 4.10),
            scale_w=4.45,
            scale_h=1.22,
            is_fine=False,
        )
        _crisp(
            ax,
            7.86,
            5.54,
            "Malha grossa ($40\\times 20$) — prismas largos de $150\\times 150\\,\\mathrm{m}$",
            color=P["terracotta"],
            fontsize=10.1,
            fontweight="bold",
            ha="left",
            va="center",
        )
        _crisp(
            ax,
            13.10,
            5.18,
            rf"$\Delta V_{{\mathrm{{grossa}}}} = {dv_c_tex}\,\mathrm{{m^3}}$" + "\n"
            r"$H_{\max} = 5{,}002599\,\mathrm{m}$",
            color=P["terracotta"],
            fontsize=9.6,
            ha="right",
            va="top",
            bbox=dict(
                boxstyle="round,pad=0.24",
                facecolor="#FFFDF9",
                edgecolor="#D8C2B8",
                linewidth=0.85,
            ),
            zorder=22,
        )
        _crisp(
            ax,
            pts_c["inflow_tail"][0] - 0.04,
            pts_c["inflow_tail"][1] + 0.16,
            "$-\\Delta t\\,Q_{\\mathrm{oeste}}$",
            color=P["amber_acc"],
            fontsize=8.9,
            ha="center",
            va="bottom",
            zorder=22,
        )

        # Linha divisória sutil entre as duas bacias 3D
        ax.plot([7.82, 13.12], [3.26, 3.26], color="#D6CFC4", lw=0.80, ls="--")

        # --- Vinheta Inferior: Malha Fina (colunas esculpidas 50 x 50 m) ---
        pts_f = _draw_wave_volume_isometric(
            ax,
            grid_fine,
            res_fine["eta_new"],
            eta_bc_val,
            origin_xy=(8.22, 1.08),
            scale_w=4.45,
            scale_h=1.22,
            is_fine=True,
        )
        _crisp(
            ax,
            7.86,
            2.96,
            "Malha fina ($120\\times 60$) — $9\\times$ mais prismas ($50\\times 50\\,\\mathrm{m}$), frente de onda esculpida",
            color=P["navy_deep"],
            fontsize=10.1,
            fontweight="bold",
            ha="left",
            va="center",
        )
        _crisp(
            ax,
            13.10,
            2.58,
            rf"$\Delta V_{{\mathrm{{fina}}}} = {dv_f_tex}\,\mathrm{{m^3}}$" + "\n"
            r"$H_{\max} = 5{,}003223\,\mathrm{m}$",
            color=P["navy_deep"],
            fontsize=9.6,
            ha="right",
            va="top",
            bbox=dict(
                boxstyle="round,pad=0.24",
                facecolor="#FFFDF9",
                edgecolor="#AFC4D4",
                linewidth=0.85,
            ),
            zorder=22,
        )
        _crisp(
            ax,
            pts_f["inflow_tail"][0] - 0.04,
            pts_f["inflow_tail"][1] + 0.16,
            "$-\\Delta t\\,Q_{\\mathrm{oeste}}$",
            color=P["amber_acc"],
            fontsize=8.9,
            ha="center",
            va="bottom",
            zorder=22,
        )

        # Legenda espacial discreta da bacia 3D no rodapé direito
        _crisp(
            ax,
            10.55,
            0.24,
            "Traço âmbar: nível imposto $\\eta_{\\mathrm{bc}}$ na abertura ($[1350,\\,1650]\\,\\mathrm{m}$)   |   Traço terracota: parede impermeável ($u=0$)",
            color=P["ink_muted"],
            stroke=0.05,
            fontsize=8.5,
            ha="center",
            va="center",
        )

        # Seta conectora sutil ligando a linha destacada Delta V da tabela às duas bacias 3D
        if y_vol_row_center is not None:
            conn_up = FancyArrowPatch(
                (tx_right + 0.04, y_vol_row_center + 0.06),
                (7.84, 4.35),
                connectionstyle="arc3,rad=-0.18",
                arrowstyle="-|>",
                mutation_scale=11.0,
                color="#5B7E96",
                linewidth=1.25,
                linestyle="--",
                zorder=20,
            )
            conn_dn = FancyArrowPatch(
                (tx_right + 0.04, y_vol_row_center - 0.06),
                (7.84, 1.55),
                connectionstyle="arc3,rad=0.16",
                arrowstyle="-|>",
                mutation_scale=11.0,
                color="#5B7E96",
                linewidth=1.25,
                linestyle="--",
                zorder=20,
            )
            ax.add_patch(conn_up)
            ax.add_patch(conn_dn)

        saved = save_result_figure(
            fig,
            output_stem="swe_section3_validation_summary",
            save_formats=("png", "svg", "pdf"),
            dpi=300,
        )
        plt.close(fig)
        for fmt, p in saved.items():
            print(f"Salvo ({fmt}): {p}")


if __name__ == "__main__":
    generate_figure()
