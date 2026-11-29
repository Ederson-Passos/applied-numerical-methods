"""
Gera a Figura 16 do notebook (`swe_shallow_shelf_velocity_concentration.{svg,pdf,png}`):
Síntese visual (1 × 2, eixo vertical físico y compartilhado) explicando de forma
didática por que a velocidade máxima na malha fina (120 × 60) ocorre na planície
rasa (h = 0,5 m) junto às extremidades da abertura oeste (0, 1350) e (0, 1650) m,
e por que a malha grossa (40 × 20) subestima esse movimento transversal.

Salva automaticamente em `docs/computational_work/figures/results/`.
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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, Rectangle

plt.show = lambda *a, **kw: None

SCRIPTS_DIR = Path(__file__).resolve().parent
NB_PATH = SCRIPTS_DIR / "implementation.ipynb"

os.chdir(SCRIPTS_DIR)
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from analysis.style import (
    PALETTE_RESULTS as P,
    RESULTS_FIGURES_DIR,
    rc_tufte_context,
    save_result_figure,
    set_crisp_title,
    style_tufte_axes,
)


def _compute_notebook_first_step():
    """Executa em memória apenas as células numéricas de `implementation.ipynb`."""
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
        with redirect_stdout(io.StringIO()):
            exec(compile(src, f"<nb_cell_{idx}>", "exec"), mod.__dict__)

    ns = mod.__dict__
    return (
        ns["grid_coarse"],
        ns["grid_fine"],
        ns["result_velocity_coarse"],
        ns["result_velocity_fine"],
        ns["surface_gradient"],
    )


def generate_figure():
    (
        grid_coarse,
        grid_fine,
        res_coarse,
        res_fine,
        surface_gradient,
    ) = _compute_notebook_first_step()

    # Gradiente transversal grad_y na malha fina em malha dual centrada nas faces horizontais
    eta_f = res_fine["eta_new"]
    _, gy_int_f = surface_gradient(grid_fine, eta_f)
    Ny_f, Nx_f = grid_fine["Ny"], grid_fine["Nx"]
    dx_f, dy_f = grid_fine["dx"], grid_fine["dy"]

    gy_full_f = np.zeros((Ny_f + 1, Nx_f), dtype=np.float64)
    gy_full_f[1:-1, :] = gy_int_f

    x_edges_gy = np.arange(Nx_f + 1, dtype=np.float64) * dx_f
    y_edges_gy = np.empty(Ny_f + 2, dtype=np.float64)
    y_edges_gy[0] = 0.0
    y_edges_gy[1:-1] = (np.arange(Ny_f) + 0.5) * dy_f
    y_edges_gy[-1] = Ny_f * dy_f

    # Velocidades centradas nas células das duas malhas
    uc_c = 0.5 * (res_coarse["u_new"][:, :-1] + res_coarse["u_new"][:, 1:])
    vc_c = 0.5 * (res_coarse["v_new"][:-1, :] + res_coarse["v_new"][1:, :])
    sp_c = np.hypot(uc_c, vc_c)

    uc_f = 0.5 * (res_fine["u_new"][:, :-1] + res_fine["u_new"][:, 1:])
    vc_f = 0.5 * (res_fine["v_new"][:-1, :] + res_fine["v_new"][1:, :])
    sp_f = np.hypot(uc_f, vc_f)

    yc_c = grid_coarse["Yc"][:, 0]
    yc_f = grid_fine["Yc"][:, 0]

    cmap_div = LinearSegmentedColormap.from_list(
        "tufte_gy_div",
        [
            "#7E2817",
            "#C46D53",
            "#EDD9CF",
            "#FCFBF7",
            "#CEE2EE",
            "#4884A6",
            "#0D3149",
        ],
        N=256,
    )

    # Janela física compartilhada em y: [950, 2050] m (amplitude 1100 m)
    # Janela em x do mapa: [-55, 945] m (amplitude 1000 m -> razão Lx/Ly = 10/11 exata)
    y_min, y_max = 950.0, 2050.0
    x_min, x_max = -55.0, 945.0

    fig_w, fig_h = 13.5, 6.45
    plot_h_in = 4.62
    plot_w_map_in = plot_h_in * ((x_max - x_min) / (y_max - y_min))  # 4.20 in exatos para aspect=1

    bottom_frac = 0.125
    height_frac = plot_h_in / fig_h
    left_map = 0.068
    width_map = plot_w_map_in / fig_w
    left_prof = left_map + width_map + 0.036
    width_prof = 0.972 - left_prof

    with plt.rc_context(rc_tufte_context()):
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)

        fig.suptitle(
            "Mecanismo da aceleração na planície rasa junto às junções da abertura oeste ($t = \\Delta t = 60$ s)",
            x=left_map,
            y=0.958,
            ha="left",
            fontsize=12.7,
            fontweight="bold",
            color=P["ink_primary"],
        )
        fig.text(
            left_map,
            0.912,
            "Eixo vertical físico $y$ alinhado entre os painéis: o transbordamento lateral nas quinas $(0,\\,1350)$ e $(0,\\,1650)$ m acelera $|v|$ quando $h_v$ cai de $2{,}75$ m para $0{,}50$ m",
            ha="left",
            fontsize=9.2,
            color=P["ink_secondary"],
        )

        ax_map = fig.add_axes([left_map, bottom_frac, width_map, height_frac])
        ax_prof = fig.add_axes([left_prof, bottom_frac, width_prof, height_frac])

        # ======================================================================
        # PAINEL (a): Mapa 2D de d_y eta^1 e geometria da junção na malha fina
        # ======================================================================
        style_tufte_axes(ax_map, grid=False)
        gy_lim = 2.15
        pcm = ax_map.pcolormesh(
            x_edges_gy,
            y_edges_gy,
            gy_full_f * 1e5,
            cmap=cmap_div,
            norm=TwoSlopeNorm(vmin=-gy_lim, vcenter=0.0, vmax=gy_lim),
            shading="flat",
            zorder=2,
        )

        # Grade sutil de células 50 x 50 m da malha fina
        for xf_l in np.arange(0.0, x_max + 1.0, dx_f):
            ax_map.plot([xf_l, xf_l], [y_min, y_max], color="#8AA6BA", lw=0.30, alpha=0.35, zorder=3)
        for yf_l in np.arange(y_min, y_max + 1.0, dy_f):
            ax_map.plot([0.0, x_max], [yf_l, yf_l], color="#8AA6BA", lw=0.30, alpha=0.35, zorder=3)

        # Paredes costeiras impermeáveis hachuradas em x <= 0 fora da abertura [1350, 1650]
        wt = 55.0
        ax_map.add_patch(Rectangle((-wt, y_min), wt, 1350.0 - y_min, facecolor=P["bed_fill"], edgecolor="none", zorder=5))
        ax_map.add_patch(Rectangle((-wt, 1650.0), wt, y_max - 1650.0, facecolor=P["bed_fill"], edgecolor="none", zorder=5))
        ax_map.plot([0.0, 0.0], [y_min, 1350.0], color=P["terracotta"], lw=2.5, zorder=7)
        ax_map.plot([0.0, 0.0], [1650.0, y_max], color=P["terracotta"], lw=2.5, zorder=7)
        for yh in [1010.0, 1110.0, 1210.0, 1310.0, 1710.0, 1810.0, 1910.0, 2010.0]:
            ax_map.plot([0.0, -wt * 0.72], [yh, yh - 34.0], color=P["bed_hatch"], lw=0.65, zorder=6)

        # Abertura oeste de Dirichlet [1350, 1650] m
        ax_map.plot([0.0, 0.0], [1350.0, 1650.0], color=P["amber_acc"], lw=3.6, solid_capstyle="butt", zorder=7)
        arr_tide = FancyArrowPatch(
            (-52.0, 1500.0),
            (-2.0, 1500.0),
            arrowstyle="-|>",
            mutation_scale=11.5,
            color=P["amber_acc"],
            linewidth=1.9,
            zorder=9,
        )
        ax_map.add_patch(arr_tide)

        # Setas curvas didáticas mostrando o giro do fluxo contornando P_+ e P_-
        turn_up = FancyArrowPatch(
            (45.0, 1585.0),
            (38.0, 1740.0),
            connectionstyle="arc3,rad=-0.22",
            arrowstyle="-|>",
            mutation_scale=10.5,
            color="#FFFDF8",
            linewidth=1.45,
            zorder=9,
        )
        turn_dn = FancyArrowPatch(
            (45.0, 1415.0),
            (38.0, 1260.0),
            connectionstyle="arc3,rad=0.22",
            arrowstyle="-|>",
            mutation_scale=10.5,
            color="#FFFDF8",
            linewidth=1.45,
            zorder=9,
        )
        ax_map.add_patch(turn_up)
        ax_map.add_patch(turn_dn)

        # Interfaces batimétricas y = 1350 e y = 1650 m
        for y_if in (1350.0, 1650.0):
            ax_map.plot(
                [0.0, x_max],
                [y_if, y_if],
                color=P["ink_primary"],
                linestyle="--",
                linewidth=1.05,
                alpha=0.82,
                zorder=6,
            )

        # Pontos das duas quinas singulares P_- e P_+ + estrelas nos picos centrados
        ax_map.scatter(
            [0.0, 0.0],
            [1350.0, 1650.0],
            s=54,
            facecolor=P["bg_canvas"],
            edgecolor=P["ink_primary"],
            linewidth=1.45,
            zorder=10,
        )
        ax_map.scatter(
            [25.0, 25.0],
            [1275.0, 1725.0],
            marker="*",
            s=135,
            facecolor="#FDE74C",
            edgecolor=P["ink_primary"],
            linewidth=0.95,
            zorder=11,
        )

        # Rótulos limpos na região calma à direita do mapa (x ~ 350..920 m)
        box_clean = dict(
            boxstyle="round,pad=0.22",
            facecolor=P["panel_bg"],
            edgecolor=P["grid_line"],
            linewidth=0.65,
            alpha=0.92,
        )
        ax_map.text(
            915.0,
            1500.0,
            "Canal profundo ($h = 5{,}0$ m)\nAbertura: $\\eta = \\eta_{\\mathrm{bc}}$ (Dirichlet)",
            ha="right",
            va="center",
            fontsize=8.35,
            color=P["navy_deep"],
            bbox=box_clean,
            zorder=9,
        )
        ax_map.text(
            915.0,
            1955.0,
            "Planície rasa ($h = 0{,}5$ m)\nParede oeste: $\\partial_x\\eta = 0$ (Neumann)",
            ha="right",
            va="center",
            fontsize=8.25,
            color=P["terracotta"],
            bbox=box_clean,
            zorder=9,
        )
        ax_map.annotate(
            "Quina $P_+ = (0,\\,1650)$ m\n($\\lambda_0 \\approx 0{,}805 \\Rightarrow |\\nabla\\eta|\\propto r^{-0{,}195}$)",
            xy=(4.0, 1650.0),
            xytext=(245.0, 1815.0),
            fontsize=8.1,
            color=P["ink_primary"],
            bbox=box_clean,
            arrowprops=dict(arrowstyle="->", color=P["ink_primary"], lw=0.85, connectionstyle="arc3,rad=0.12"),
            zorder=10,
        )

        # Fundo limpo e barra de cores horizontal discreta no canto inferior direito do mapa
        ax_map.add_patch(
            Rectangle(
                (305.0, 962.0),
                622.0,
                138.0,
                facecolor=P["panel_bg"],
                edgecolor=P["grid_line"],
                linewidth=0.65,
                alpha=0.94,
                zorder=8,
            )
        )
        cax = ax_map.inset_axes([0.395, 0.088, 0.545, 0.030], zorder=9)
        cbar = fig.colorbar(pcm, cax=cax, orientation="horizontal")
        cbar.set_ticks([-2.0, -1.0, 0.0, 1.0, 2.0])
        cbar.ax.tick_params(labelsize=7.7, colors=P["ink_secondary"], length=2.4, pad=1.8)
        cbar.set_label(
            "Gradiente $\\partial_y \\eta^{1}$ ($\\times 10^{-5}$)",
            fontsize=8.1,
            color=P["ink_primary"],
            labelpad=2,
        )
        cbar.outline.set_edgecolor(P["ink_secondary"])
        cbar.outline.set_linewidth(0.75)

        ax_map.set_xlim(x_min, x_max)
        ax_map.set_ylim(y_min, y_max)
        ax_map.set_xticks([0, 200, 400, 600, 800])
        ax_map.set_yticks([1000, 1200, 1350, 1500, 1650, 1800, 2000])
        ax_map.set_xlabel("Coordenada longitudinal $x$ (m)", fontsize=9.8, color=P["ink_primary"])
        ax_map.set_ylabel("Coordenada transversal $y$ (m)", fontsize=9.8, color=P["ink_primary"])
        set_crisp_title(ax_map, "(a) Concentração de $\\partial_y \\eta^{1}$ na malha fina ($\\Delta x = 50$ m)", fontsize=10.2)

        # ======================================================================
        # PAINEL (b): Perfil vertical alinhado em y de |u^c| e |v^c| (fina vs. grossa)
        # ======================================================================
        style_tufte_axes(ax_prof, grid=True)

        # Faixa horizontal do canal alinhada exatamente com o painel (a)
        ax_prof.axhspan(1350.0, 1650.0, color=P["water_fill"], alpha=0.28, zorder=0)
        for y_if in (1350.0, 1650.0):
            ax_prof.axhline(
                y_if,
                color=P["ink_primary"],
                linestyle="--",
                linewidth=1.05,
                alpha=0.82,
                zorder=2,
            )

        # Curvas em função de y (velocidade no eixo horizontal, y no eixo vertical)
        ax_prof.plot(
            sp_f[:, 0] * 1e3,
            yc_f,
            "-",
            color=P["navy_deep"],
            linewidth=2.15,
            marker=".",
            markersize=4.5,
            label="Malha fina ($\\Delta x = 50$ m) — $|\\mathbf{u}^c|$ na 1.ª col. ($x = 25$ m)",
            zorder=6,
        )
        ax_prof.plot(
            np.abs(vc_f[:, 0]) * 1e3,
            yc_f,
            ":",
            color="#1E6B96",
            linewidth=1.65,
            label="Malha fina ($\\Delta x = 50$ m) — $|v^c|$ na 1.ª col. ($x = 25$ m)",
            zorder=5,
        )
        ax_prof.plot(
            sp_f[:, 1] * 1e3,
            yc_f,
            "--",
            color=P["teal_mid"],
            linewidth=1.65,
            label="Malha fina ($\\Delta x = 50$ m) — $|\\mathbf{u}^c|$ na 2.ª col. ($x = 75$ m)",
            zorder=4,
        )
        ax_prof.plot(
            sp_c[:, 0] * 1e3,
            yc_c,
            "-s",
            color=P["terracotta"],
            markerfacecolor=P["bg_canvas"],
            markeredgewidth=1.35,
            markersize=5.4,
            linewidth=1.65,
            label="Malha grossa ($\\Delta x = 150$ m) — $|\\mathbf{u}^c|$ na 1.ª col. ($x = 75$ m)",
            zorder=7,
        )

        # Estrelas nos picos gêmeos 9,91 x 10^-3 m/s (y = 1275 e 1725 m)
        ax_prof.scatter(
            [sp_f[25, 0] * 1e3, sp_f[34, 0] * 1e3],
            [1275.0, 1725.0],
            marker="*",
            s=140,
            facecolor="#FDE74C",
            edgecolor=P["ink_primary"],
            linewidth=0.95,
            zorder=9,
        )

        # Anotações didáticas diretas em áreas completamente livres de curvas
        ax_prof.annotate(
            "Picos gêmeos na planície: $9{,}91\\times 10^{-3}$ m/s\n"
            "($y = 1275$ e $1725$ m; $|v^c| = 9{,}87\\times 10^{-3}$ m/s)\n"
            "Queda $h_v: 2{,}75\\to 0{,}50$ m acelera $v = q_v / H_v$",
            xy=(sp_f[34, 0] * 1e3 - 0.08, 1718.0),
            xytext=(6.72, 1500.0),
            ha="left",
            va="center",
            fontsize=8.15,
            color=P["navy_deep"],
            bbox=box_clean,
            arrowprops=dict(arrowstyle="->", color=P["navy_deep"], lw=0.95, connectionstyle="arc3,rad=-0.12"),
            zorder=8,
        )
        ax_prof.annotate(
            "",
            xy=(sp_f[25, 0] * 1e3 - 0.08, 1282.0),
            xytext=(8.95, 1432.0),
            arrowprops=dict(arrowstyle="->", color=P["navy_deep"], lw=0.95, connectionstyle="arc3,rad=0.12"),
            zorder=8,
        )

        ax_prof.annotate(
            "Mesma posição física $x = 75$ m ($y = 1275$ m):\n"
            "grossa ($\\Delta y = 150\\text{ m} > \\ell_{\\mathrm{plan}} \\approx 133$ m) subestima\n"
            "o pico raso em $50\\%$ ($4{,}19$ vs. $8{,}35\\times 10^{-3}$ m/s)",
            xy=(sp_c[8, 0] * 1e3 + 0.06, 1270.0),
            xytext=(5.35, 1065.0),
            fontsize=8.1,
            color=P["terracotta"],
            bbox=box_clean,
            arrowprops=dict(arrowstyle="->", color=P["terracotta"], lw=0.95, connectionstyle="arc3,rad=-0.10"),
            zorder=8,
        )

        ax_prof.text(
            2.92,
            1500.0,
            "Canal central ($h = 5{,}0$ m)\nInterfaces tracejadas ($1350$ e $1650$ m): $h_v = 2{,}75$ m",
            ha="center",
            va="center",
            fontsize=8.05,
            color=P["navy_deep"],
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor=P["panel_bg"],
                edgecolor=P["grid_line"],
                linewidth=0.6,
                alpha=0.82,
            ),
            zorder=4,
        )

        ax_prof.set_xlim(0.0, 11.4)
        ax_prof.set_ylim(y_min, y_max)
        ax_prof.set_yticks([1000, 1200, 1350, 1500, 1650, 1800, 2000])
        ax_prof.set_yticklabels([])
        ax_prof.set_xlabel("Velocidade centrada nas células ($\\times 10^{-3}$ m/s)", fontsize=9.8, color=P["ink_primary"])
        set_crisp_title(
            ax_prof,
            "(b) Disparo transversal na planície rasa e comparação em $x = 75$ m",
            fontsize=10.2,
        )

        ax_prof.legend(
            loc="upper right",
            bbox_to_anchor=(0.99, 0.99),
            frameon=True,
            facecolor=P["legend_bg"],
            edgecolor=P["grid_line"],
            fontsize=8.15,
        )

        saved = save_result_figure(
            fig,
            output_stem="swe_shallow_shelf_velocity_concentration",
            save_formats=("png", "svg", "pdf"),
            dpi=300,
        )
        plt.close(fig)
        for fmt, p in saved.items():
            print(f"Salvo ({fmt}): {p}")


if __name__ == "__main__":
    generate_figure()
