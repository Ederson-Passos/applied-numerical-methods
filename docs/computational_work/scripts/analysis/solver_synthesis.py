"""
Visualizações científicas estilo Edward Tufte (monografias dos anos 80 e 90)
para as seções 4.5 a 4.9 da Etapa 4:
  - 4.5.1: Sensibilidade espectral ao número de Courant e à batimetria.
  - 4.6:   Convergência do CG versus PCG-Jacobi nas malhas grossa e fina.
  - 4.7:   Comparação iterativa entre CG, PCG-Jacobi e PCG-SSOR.
  - 4.7.1: Sensibilidade do precondicionador SSOR ao fator de relaxação omega.
  - 4.9:   Tríade de síntese didática final dos solvers lineares:
             (A) Painel comparativo direto (iterações vs. tempo mediano e speedup).
             (B) Plano de eficiência com curvas de iso-tempo e escalonamento 9x.
             (C) Dualidade da convergência: resíduo por iteração vs. tempo real.

Todas as figuras são salvas automaticamente em `docs/computational_work/figures/results/`
nos formatos `.png` (300 DPI), `.svg` e `.pdf`.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.ticker import FuncFormatter, LogLocator, FixedLocator
import matplotlib.patheffects as pe

from .style import (
    PALETTE_RESULTS as P,
    rc_tufte_context,
    save_result_figure,
    set_crisp_title,
    style_tufte_axes,
)


# Paleta semântica unificada dos quatro solvers lineares (seções 4.6, 4.7 e 4.9)
SOLVER_STYLES = {
    "CG": {
        "color": "#4E5D6C",          # Ardósia clássico (referência sem precondicionador)
        "ls": "--",
        "lw": 1.85,
        "marker": "o",
        "mfc": P["panel_bg"],
        "mec": "#4E5D6C",
        "ms": 5.2,
        "label": "CG (sem precondicionador)",
        "short": "CG",
    },
    "PCG-Jacobi": {
        "color": P["navy_deep"],     # Azul-prussiano (campeão em tempo real)
        "ls": "-",
        "lw": 2.15,
        "marker": "o",
        "mfc": P["navy_deep"],
        "mec": P["panel_bg"],
        "ms": 5.6,
        "label": "PCG-Jacobi (diagonal Matrix-Free)",
        "short": "PCG-Jacobi",
    },
    "ADI": {
        "color": P["teal_mid"],      # Verde-petróleo (decomposição direcional + Thomas)
        "ls": "-.",
        "lw": 2.00,
        "marker": "^",
        "mfc": P["teal_mid"],
        "mec": P["panel_bg"],
        "ms": 6.0,
        "label": "ADI (Thomas vetorizado em lote)",
        "short": "ADI",
    },
    "PCG-SSOR": {
        "color": P["terracotta"],    # Terracota veneziano (varredura triangular simétrica)
        "ls": "-",
        "lw": 2.10,
        "marker": "s",
        "mfc": P["terracotta"],
        "mec": P["panel_bg"],
        "ms": 5.4,
        "label": "PCG-SSOR (substituição triangular)",
        "short": "PCG-SSOR",
    },
}


def _fmt_pt(val, decimals=2):
    return f"{float(val):.{decimals}f}".replace(".", ",")


def _fmt_pt_tex(val, decimals=2):
    return f"{float(val):.{decimals}f}".replace(".", "{,}")


def _fmt_int_pt(val):
    return f"{int(round(float(val))):,}".replace(",", ".")


def _crisp_text(ax, x, y, s, color="#11161C", stroke=0.12, **kwargs):
    t = ax.text(x, y, s, color=color, **kwargs)
    if stroke > 0:
        t.set_path_effects([pe.withStroke(linewidth=stroke, foreground=color)])
    return t


def _add_figure_header(fig, title, subtitle, y_title=0.965, y_sub=0.930):
    t_main = fig.text(
        0.055,
        y_title,
        title,
        fontsize=12.4,
        fontweight="bold",
        color=P["ink_primary"],
        ha="left",
        va="top",
    )
    t_main.set_path_effects([pe.withStroke(linewidth=0.16, foreground=P["ink_primary"])])
    fig.text(
        0.055,
        y_sub,
        subtitle,
        fontsize=9.2,
        color=P["ink_muted"],
        ha="left",
        va="top",
    )


# ==============================================================================
# 1. SEÇÃO 4.5.1 — SENSIBILIDADE ESPECTRAL (COURANT E BATIMETRIA)
# ==============================================================================
def plot_spectral_sensitivity_courant_bathymetry(
    df_sensitivity,
    output_stem="swe_spectral_sensitivity_courant_bathymetry",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Plota a sensibilidade de kappa_2(A) e lambda_max(A) ao número de Courant
    C_r in {2, 8, 20} para três configurações batimétricas na malha 40 x 20.
    """
    df = pd.DataFrame(df_sensitivity).copy()

    bath_styles = [
        (
            "Canal heterogêneo",
            dict(
                color=P["navy_deep"],
                ls="-",
                lw=2.15,
                marker="o",
                mfc=P["navy_deep"],
                mec=P["panel_bg"],
                ms=6.6,
                zorder=5,
                display="Canal heterogêneo (0,5 m / 5,0 m)",
            ),
        ),
        (
            "Uniforme (5,0 m)",
            dict(
                color=P["teal_mid"],
                ls="--",
                lw=1.95,
                marker="s",
                mfc=P["panel_bg"],
                mec=P["teal_mid"],
                mew=1.6,
                ms=6.0,
                zorder=4,
                display="Profundidade uniforme (5,0 m)",
            ),
        ),
        (
            "Uniforme (0,5 m)",
            dict(
                color=P["amber_acc"],
                ls="-.",
                lw=1.95,
                marker="^",
                mfc=P["amber_acc"],
                mec=P["panel_bg"],
                ms=6.6,
                zorder=3,
                display="Profundidade uniforme (0,5 m)",
            ),
        ),
    ]

    with plt.rc_context(rc_tufte_context()):
        fig, (ax_k, ax_l) = plt.subplots(
            1, 2, figsize=(12.6, 5.45), gridspec_kw={"wspace": 0.21}
        )
        fig.subplots_adjust(left=0.068, right=0.982, bottom=0.145, top=0.815)

        _add_figure_header(
            fig,
            r"Sensibilidade Espectral ao Número de Courant ($C_r$) e à Batimetria (Malha $40 \times 20$)",
            r"Escala logarítmica vertical evidenciando o crescimento quadrático $\mathcal{O}(C_r^2)$ dos coeficientes elípticos e o efeito da heterogeneidade batimétrica",
        )

        for ax in (ax_k, ax_l):
            style_tufte_axes(ax, grid=True)
            ax.set_yscale("log")
            ax.set_xlim(0.5, 22.8)
            ax.set_xticks([2, 8, 20])
            ax.set_xticklabels(["2", "8", "20"])
            ax.set_ylim(2.2, 6800.0)
            ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
            ax.set_xlabel(
                r"Número de Courant gravitacional de referência ($C_r = \Delta t \sqrt{g H_{\mathrm{ref}}} / \Delta x$)",
                fontsize=9.3,
                color=P["ink_secondary"],
                labelpad=7,
            )
            for cr_v in (2, 8, 20):
                ax.axvline(
                    cr_v,
                    color=P["grid_line"],
                    ls=":",
                    lw=0.75,
                    alpha=0.65,
                    zorder=1,
                )

        set_crisp_title(
            ax_k,
            r"(a) Condicionamento espectral $\kappa_2(A) = \lambda_{\max}/\lambda_{\min}$",
            fontsize=10.2,
        )
        set_crisp_title(
            ax_l,
            r"(b) Extremo espectral superior $\lambda_{\max}(A)$",
            fontsize=10.2,
        )

        ax_k.set_ylabel(r"Número de condição $\kappa_2(A)$", fontsize=9.6, color=P["ink_secondary"])
        ax_l.set_ylabel(r"Maior autovalor $\lambda_{\max}(A)$", fontsize=9.6, color=P["ink_secondary"])

        for key, st in bath_styles:
            sub = df[df["Batimetria"] == key].sort_values("Cr")
            if sub.empty:
                continue
            cr = sub["Cr"].to_numpy(dtype=float)
            kap = sub["kappa"].to_numpy(dtype=float)
            lmax = sub["lambda_max"].to_numpy(dtype=float)

            plot_kw = dict(
                color=st["color"],
                linestyle=st["ls"],
                linewidth=st["lw"],
                marker=st["marker"],
                markerfacecolor=st["mfc"],
                markeredgecolor=st["mec"],
                markeredgewidth=st.get("mew", 0.9),
                markersize=st["ms"],
                label=st["display"],
                zorder=st["zorder"],
            )
            ax_k.plot(cr, kap, **plot_kw)
            ax_l.plot(cr, lmax, **plot_kw)

        sub_het = df[df["Batimetria"] == "Canal heterogêneo"].sort_values("Cr")
        sub_u50 = df[df["Batimetria"] == "Uniforme (5,0 m)"].sort_values("Cr")
        sub_u05 = df[df["Batimetria"] == "Uniforme (0,5 m)"].sort_values("Cr")

        if not sub_het.empty and not sub_u50.empty and not sub_u05.empty:
            pill_bg = dict(boxstyle="square,pad=0.12", facecolor=P["panel_bg"], edgecolor="none", alpha=0.88)

            # Painel (a): C_r = 2 em áreas limpas sem cruzar traços
            _crisp_text(
                ax_k, 1.95, float(sub_u50["kappa"].iloc[0]) * 1.72,
                f"5,0 m: {_fmt_pt(sub_u50['kappa'].iloc[0], 1)}",
                color=P["teal_mid"], fontsize=8.0, ha="center", va="bottom", bbox=pill_bg,
            )
            _crisp_text(
                ax_k, 2.55, float(sub_het["kappa"].iloc[0]) * 0.72,
                f"Heterog.: {_fmt_pt(sub_het['kappa'].iloc[0], 1)}",
                color=P["navy_deep"], fontsize=8.0, ha="left", va="top", bbox=pill_bg,
            )
            _crisp_text(
                ax_k, 2.55, float(sub_u05["kappa"].iloc[0]) * 0.85,
                f"0,5 m: {_fmt_pt(sub_u05['kappa'].iloc[0], 2)}",
                color=P["amber_acc"], fontsize=8.0, ha="left", va="top", bbox=pill_bg,
            )

            # Painel (a): Inversão em C_r = 20
            k20_het = float(sub_het["kappa"].iloc[-1])
            k20_u50 = float(sub_u50["kappa"].iloc[-1])
            k20_u05 = float(sub_u05["kappa"].iloc[-1])

            ax_k.annotate(
                "Inversão em $C_r = 20$\n"
                rf"Heterog.: $\kappa_2 = {_fmt_int_pt(k20_het)}$" + "\n"
                rf"Unif. 5,0 m: $\kappa_2 = {_fmt_int_pt(k20_u50)}$",
                xy=(20.0, k20_het),
                xytext=(9.5, 2700.0),
                fontsize=8.0,
                color=P["navy_deep"],
                ha="left",
                va="center",
                bbox=dict(
                    boxstyle="round,pad=0.32",
                    facecolor=P["legend_bg"],
                    edgecolor=P["navy_deep"],
                    linewidth=0.75,
                ),
                arrowprops=dict(
                    arrowstyle="->",
                    color=P["navy_deep"],
                    lw=0.85,
                    connectionstyle="arc3,rad=-0.12",
                ),
                zorder=7,
            )

            # Abaixo do marcador em C_r = 20 (sem tocar na curva âmbar)
            _crisp_text(
                ax_k, 20.3, k20_u05 * 0.62,
                rf"0,5 m: $\kappa_2 = {_fmt_pt_tex(k20_u05, 1)}$",
                color=P["amber_acc"], fontsize=8.1, ha="right", va="top", bbox=pill_bg,
            )

            ax_k.text(
                0.965,
                0.060,
                "Planície rasa (90% do domínio) mantém\n"
                r"$\lambda_{\min} \approx 1{,}10$ no canal heterogêneo," + "\n"
                r"enquanto no fundo uniforme 5,0 m $\lambda_{\min}$ sobe a $1{,}34$.",
                transform=ax_k.transAxes,
                fontsize=7.75,
                color=P["ink_secondary"],
                ha="right",
                va="bottom",
                bbox=dict(
                    boxstyle="square,pad=0.34",
                    facecolor=P["legend_bg"],
                    edgecolor=P["grid_line"],
                    linewidth=0.75,
                ),
            )

            # Painel (b): Cota em C_r = 20 sem sobrepor nenhuma curva
            l20_u50 = float(sub_u50["lambda_max"].iloc[-1])
            l20_het = float(sub_het["lambda_max"].iloc[-1])
            l20_u05 = float(sub_u05["lambda_max"].iloc[-1])

            _crisp_text(
                ax_l, 20.1, l20_u50 * 1.25,
                rf"5,0 m: $\lambda_{{\max}} = {_fmt_int_pt(l20_u50)}$",
                color=P["teal_mid"], fontsize=8.1, ha="right", va="bottom",
            )
            ax_l.annotate(
                rf"Heterog.: $\lambda_{{\max}} = {_fmt_int_pt(l20_het)}$",
                xy=(20.0, l20_het),
                xytext=(12.2, 560.0),
                fontsize=8.1,
                color=P["navy_deep"],
                bbox=dict(
                    boxstyle="round,pad=0.26",
                    facecolor=P["legend_bg"],
                    edgecolor=P["navy_deep"],
                    linewidth=0.72,
                ),
                arrowprops=dict(
                    arrowstyle="->",
                    color=P["navy_deep"],
                    lw=0.82,
                    connectionstyle="arc3,rad=-0.16",
                ),
                zorder=7,
            )
            _crisp_text(
                ax_l, 20.3, l20_u05 * 0.62,
                rf"0,5 m: $\lambda_{{\max}} = {_fmt_pt_tex(l20_u05, 1)}$",
                color=P["amber_acc"], fontsize=8.1, ha="right", va="top", bbox=pill_bg,
            )

            ax_l.text(
                0.965,
                0.060,
                r"Escala quadrática ($\lambda_{\max} - 1 \propto g h\,\Delta t^2 / \Delta x^2 \propto C_r^2$):" + "\n"
                r"multiplicar $C_r$ por $10\times$ ($2 \to 20$) amplifica" + "\n"
                r"$\lambda_{\max} - 1$ em exatamente $100\times$ nas três batimetrias.",
                transform=ax_l.transAxes,
                fontsize=7.75,
                color=P["ink_secondary"],
                ha="right",
                va="bottom",
                bbox=dict(
                    boxstyle="square,pad=0.34",
                    facecolor=P["legend_bg"],
                    edgecolor=P["grid_line"],
                    linewidth=0.75,
                ),
            )

        leg = ax_l.legend(
            loc="upper left",
            frameon=True,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            framealpha=0.96,
            fontsize=8.3,
            handlelength=2.6,
        )
        leg.get_frame().set_linewidth(0.75)

        saved = save_result_figure(fig, output_stem=output_stem, save_formats=save_formats, dpi=300)
        if show:
            plt.show()
        plt.close(fig)
        return saved


# ==============================================================================
# 2. SEÇÃO 4.6 — CONVERGÊNCIA CG VERSUS PCG-JACOBI
# ==============================================================================
def plot_cg_vs_pcg_jacobi_convergence(
    comparison_coarse,
    comparison_fine,
    tol=1e-10,
    output_stem="swe_cg_vs_pcg_jacobi_convergence",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Plota as trajetórias de resíduo relativo normalizado ||r_k||_2 / ||r_0||_2
    comparando CG convencional e PCG-Jacobi nas malhas grossa e fina.
    """
    df_c = pd.DataFrame(comparison_coarse)
    df_f = pd.DataFrame(comparison_fine)

    with plt.rc_context(rc_tufte_context()):
        fig, (ax_c, ax_f) = plt.subplots(
            1, 2, figsize=(12.6, 5.35), sharey=True, gridspec_kw={"wspace": 0.10}
        )
        fig.subplots_adjust(left=0.072, right=0.982, bottom=0.145, top=0.810)

        _add_figure_header(
            fig,
            r"Aceleração da Convergência por Escalonamento Diagonal: CG versus PCG-Jacobi",
            r"Trajetórias do resíduo relativo normalizado $\|r_k\|_2 / \|r_0\|_2$ (três sementes aleatórias; tolerância $10^{-10}$, $M_J = \mathrm{diag}(A)$)",
        )

        panels = [
            (ax_c, df_c, "(a) Malha grossa ($40 \\times 20$, $N = 800$)", 88),
            (ax_f, df_f, "(b) Malha fina ($120 \\times 60$, $N = 7.200$)", 272),
        ]

        for ax, df_m, title, xmax in panels:
            style_tufte_axes(ax, grid=True)
            set_crisp_title(ax, title, fontsize=10.2)
            ax.set_yscale("log")
            ax.set_xlim(0, xmax)
            ax.set_ylim(1.6e-11, 2.8)
            ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
            ax.set_xlabel("Iteração ($k$)", fontsize=9.4, color=P["ink_secondary"], labelpad=6)

            ax.axhline(tol, color=P["amber_acc"], ls=":", lw=1.1, zorder=2)
            _crisp_text(
                ax, xmax * 0.025, tol * 1.55,
                r"Tolerância ($10^{-10}$)",
                color=P["amber_acc"], fontsize=7.9, ha="left", va="bottom",
            )

            stats_method = {}
            for method in ("CG", "PCG-Jacobi"):
                st = SOLVER_STYLES[method]
                sub = df_m[df_m["Método"] == method].reset_index(drop=True)
                stats_method[method] = {
                    "mean_it": float(sub["Iterações"].mean()),
                    "std_it": float(sub["Iterações"].std(ddof=1)) if len(sub) > 1 else 0.0,
                    "mean_t_ms": float(sub["Tempo (s)"].mean()) * 1000.0,
                }

                for idx_row in range(len(sub)):
                    hist = np.asarray(sub.loc[idx_row, "Histórico"], dtype=float)
                    rel_h = np.maximum(hist / hist[0], 1e-16)
                    k_arr = np.arange(len(rel_h))
                    if idx_row == 0:
                        ax.plot(
                            k_arr,
                            rel_h,
                            color=st["color"],
                            linestyle=st["ls"],
                            linewidth=st["lw"],
                            label=st["label"],
                            zorder=4 if method == "CG" else 5,
                        )
                        ax.plot(
                            k_arr[-1],
                            rel_h[-1],
                            marker=st["marker"],
                            markersize=st["ms"] + 0.6,
                            markerfacecolor=st["mfc"],
                            markeredgecolor=st["mec"],
                            markeredgewidth=1.2,
                            zorder=6,
                        )
                        stats_method[method]["k0"] = int(k_arr[-1])
                        stats_method[method]["r_end"] = float(rel_h[-1])
                    else:
                        ax.plot(
                            k_arr,
                            rel_h,
                            color=st["color"],
                            linestyle="-",
                            linewidth=0.75,
                            alpha=0.22,
                            zorder=3,
                        )

            k_cg = stats_method["CG"]["k0"]
            k_jac = stats_method["PCG-Jacobi"]["k0"]
            red_pct = 100.0 * (1.0 - stats_method["PCG-Jacobi"]["mean_it"] / stats_method["CG"]["mean_it"])

            # Seta horizontal posicionada em y = 2.6e-10 com rótulo deslocado à esquerda da curva CG
            y_span = 2.6e-10
            ax.annotate(
                "",
                xy=(k_jac, y_span),
                xytext=(k_cg - xmax * 0.012, y_span),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=P["navy_deep"],
                    lw=1.15,
                    shrinkA=2,
                    shrinkB=2,
                ),
                zorder=6,
            )
            _crisp_text(
                ax,
                k_jac + 0.36 * (k_cg - k_jac),
                y_span * 1.48,
                f"−{_fmt_pt(red_pct, 1)}%",
                color=P["navy_deep"],
                fontsize=8.25,
                fontweight="bold",
                ha="center",
                va="bottom",
            )

            _crisp_text(
                ax,
                k_jac,
                stats_method["PCG-Jacobi"]["r_end"] * 0.45,
                f"PCG-Jacobi: k = {k_jac}",
                color=P["navy_deep"],
                fontsize=8.05,
                fontweight="bold",
                ha="center",
                va="top",
            )
            _crisp_text(
                ax,
                k_cg + xmax * 0.012,
                stats_method["CG"]["r_end"] * 1.75,
                f"CG: k = {k_cg}",
                color=SOLVER_STYLES["CG"]["color"],
                fontsize=8.05,
                ha="left",
                va="bottom",
            )

            summary_txt = (
                "Média (3 sementes):\n"
                f"• CG: {_fmt_pt(stats_method['CG']['mean_it'], 1)} ± {_fmt_pt(stats_method['CG']['std_it'], 1)} iter "
                f"({_fmt_pt(stats_method['CG']['mean_t_ms'], 1)} ms)\n"
                f"• PCG-Jacobi: {_fmt_pt(stats_method['PCG-Jacobi']['mean_it'], 1)} ± {_fmt_pt(stats_method['PCG-Jacobi']['std_it'], 1)} iter "
                f"({_fmt_pt(stats_method['PCG-Jacobi']['mean_t_ms'], 1)} ms)"
            )
            ax.text(
                0.038,
                0.165,
                summary_txt,
                transform=ax.transAxes,
                fontsize=7.85,
                color=P["ink_secondary"],
                ha="left",
                va="bottom",
                bbox=dict(
                    boxstyle="square,pad=0.35",
                    facecolor=P["legend_bg"],
                    edgecolor=P["grid_line"],
                    linewidth=0.75,
                ),
            )

        ax_c.set_ylabel(
            r"Resíduo relativo normalizado ($\|r_k\|_2 / \|r_0\|_2$)",
            fontsize=9.6,
            color=P["ink_secondary"],
        )

        leg = ax_f.legend(
            loc="upper right",
            frameon=True,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            framealpha=0.96,
            fontsize=8.4,
            handlelength=2.7,
        )
        leg.get_frame().set_linewidth(0.75)

        saved = save_result_figure(fig, output_stem=output_stem, save_formats=save_formats, dpi=300)
        if show:
            plt.show()
        plt.close(fig)
        return saved


# ==============================================================================
# 3. SEÇÃO 4.7 — COMPARAÇÃO ITERATIVA: CG vs. PCG-JACOBI vs. PCG-SSOR
# ==============================================================================
def plot_cg_jacobi_ssor_convergence(
    comparison_jacobi_coarse,
    comparison_jacobi_fine,
    comparison_ssor_coarse,
    comparison_ssor_fine,
    tol=1e-10,
    output_stem="swe_cg_jacobi_ssor_convergence",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Compara a convergência algébrica por iteração entre CG, PCG-Jacobi e
    PCG-SSOR (omega = 1,0) nas malhas grossa e fina.
    """
    df_jc = pd.DataFrame(comparison_jacobi_coarse)
    df_jf = pd.DataFrame(comparison_jacobi_fine)
    df_sc = pd.DataFrame(comparison_ssor_coarse)
    df_sf = pd.DataFrame(comparison_ssor_fine)

    with plt.rc_context(rc_tufte_context()):
        fig, (ax_c, ax_f) = plt.subplots(
            1, 2, figsize=(12.6, 5.45), sharey=True, gridspec_kw={"wspace": 0.10}
        )
        fig.subplots_adjust(left=0.072, right=0.982, bottom=0.145, top=0.810)

        _add_figure_header(
            fig,
            r"Hierarquia de Precondicionamento em Subespaços de Krylov: CG, PCG-Jacobi e PCG-SSOR ($\omega = 1{,}0$)",
            r"Acoplamento triangular de vizinhos no SSOR comprime as iterações em $>70\%$, mas introduz varreduras sequenciais em Python",
        )

        panels = [
            (ax_c, df_jc, df_sc, "(a) Malha grossa ($40 \\times 20$, $N = 800$)", 88),
            (ax_f, df_jf, df_sf, "(b) Malha fina ($120 \\times 60$, $N = 7.200$)", 272),
        ]

        for ax, df_j, df_s, title, xmax in panels:
            style_tufte_axes(ax, grid=True)
            set_crisp_title(ax, title, fontsize=10.2)
            ax.set_yscale("log")
            ax.set_xlim(0, xmax)
            ax.set_ylim(1.4e-11, 2.8)
            ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
            ax.set_xlabel("Iteração ($k$)", fontsize=9.4, color=P["ink_secondary"], labelpad=6)

            ax.axhline(tol, color=P["amber_acc"], ls=":", lw=1.05, zorder=2)

            series_list = [
                ("CG", df_j[df_j["Método"] == "CG"].reset_index(drop=True)),
                ("PCG-Jacobi", df_j[df_j["Método"] == "PCG-Jacobi"].reset_index(drop=True)),
                ("PCG-SSOR", df_s.reset_index(drop=True)),
            ]

            info = {}
            for m_key, sub in series_list:
                st = SOLVER_STYLES[m_key]
                lbl = r"PCG-SSOR ($\omega = 1{,}0$)" if m_key == "PCG-SSOR" else st["label"]
                for idx_r in range(len(sub)):
                    h = np.asarray(sub.loc[idx_r, "Histórico"], dtype=float)
                    rh = np.maximum(h / h[0], 1e-16)
                    ka = np.arange(len(rh))
                    if idx_r == 0:
                        ax.plot(
                            ka, rh,
                            color=st["color"],
                            linestyle=st["ls"],
                            linewidth=st["lw"],
                            label=lbl,
                            zorder=6 if m_key == "PCG-SSOR" else (5 if m_key == "PCG-Jacobi" else 4),
                        )
                        ax.plot(
                            ka[-1], rh[-1],
                            marker=st["marker"],
                            markersize=st["ms"] + 0.6,
                            markerfacecolor=st["mfc"],
                            markeredgecolor=st["mec"],
                            markeredgewidth=1.15,
                            zorder=7,
                        )
                        info[m_key] = {
                            "k0": int(ka[-1]),
                            "rend": float(rh[-1]),
                            "mean_it": float(sub["Iterações"].mean()),
                            "mean_ms": float(sub["Tempo (s)"].mean()) * 1000.0,
                        }
                    else:
                        ax.plot(ka, rh, color=st["color"], lw=0.7, alpha=0.20, zorder=3)

            red_ssor = 100.0 * (1.0 - info["PCG-SSOR"]["mean_it"] / info["CG"]["mean_it"])
            red_jac = 100.0 * (1.0 - info["PCG-Jacobi"]["mean_it"] / info["CG"]["mean_it"])

            # Cotas terminais sem tocar nenhuma curva
            _crisp_text(
                ax,
                info["PCG-SSOR"]["k0"] + xmax * 0.016,
                info["PCG-SSOR"]["rend"] * 2.0,
                f"SSOR: k = {info['PCG-SSOR']['k0']} (−{_fmt_pt(red_ssor, 1)}%)",
                color=P["terracotta"],
                fontsize=8.05,
                fontweight="bold",
                ha="left",
                va="bottom",
            )
            _crisp_text(
                ax,
                info["PCG-Jacobi"]["k0"],
                info["PCG-Jacobi"]["rend"] * 0.44,
                f"Jacobi: k = {info['PCG-Jacobi']['k0']} (−{_fmt_pt(red_jac, 1)}%)",
                color=P["navy_deep"],
                fontsize=8.0,
                fontweight="bold",
                ha="center",
                va="top",
            )
            # Posicionado à direita do marcador terminal do CG (espaço 100% limpo)
            _crisp_text(
                ax,
                info["CG"]["k0"] + xmax * 0.012,
                info["CG"]["rend"] * 1.75,
                f"CG: k = {info['CG']['k0']}",
                color=SOLVER_STYLES["CG"]["color"],
                fontsize=8.0,
                ha="left",
                va="bottom",
            )

            box_txt = (
                "Média de 3 sementes (iterações | tempo):\n"
                f"• CG: {_fmt_pt(info['CG']['mean_it'], 1)} iter | {_fmt_pt(info['CG']['mean_ms'], 1)} ms\n"
                f"• PCG-Jacobi: {_fmt_pt(info['PCG-Jacobi']['mean_it'], 1)} iter | {_fmt_pt(info['PCG-Jacobi']['mean_ms'], 1)} ms\n"
                f"• PCG-SSOR: {_fmt_pt(info['PCG-SSOR']['mean_it'], 1)} iter | {_fmt_pt(info['PCG-SSOR']['mean_ms'], 1)} ms"
            )
            ax.text(
                0.965,
                0.60,
                box_txt,
                transform=ax.transAxes,
                fontsize=7.8,
                color=P["ink_secondary"],
                ha="right",
                va="top",
                bbox=dict(
                    boxstyle="square,pad=0.35",
                    facecolor=P["legend_bg"],
                    edgecolor=P["grid_line"],
                    linewidth=0.75,
                ),
            )

        ax_c.set_ylabel(
            r"Resíduo relativo normalizado ($\|r_k\|_2 / \|r_0\|_2$)",
            fontsize=9.6,
            color=P["ink_secondary"],
        )

        leg = ax_f.legend(
            loc="upper right",
            frameon=True,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            framealpha=0.96,
            fontsize=8.25,
            handlelength=2.6,
        )
        leg.get_frame().set_linewidth(0.75)

        saved = save_result_figure(fig, output_stem=output_stem, save_formats=save_formats, dpi=300)
        if show:
            plt.show()
        plt.close(fig)
        return saved


# ==============================================================================
# 4. SEÇÃO 4.7.1 — SENSIBILIDADE DO SSOR AO PARÂMETRO DE RELAXAÇÃO OMEGA
# ==============================================================================
def plot_ssor_omega_sensitivity(
    df_omega_summary,
    output_stem="swe_ssor_omega_sensitivity",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Avalia a influência do fator de sobre-relaxação omega in {0,5; 0,8; 1,0; 1,2; 1,5}
    sobre o número médio de iterações e o tempo médio de execução do PCG-SSOR.
    """
    df = pd.DataFrame(df_omega_summary).copy()

    mesh_cfg = [
        (
            "Grossa",
            dict(
                color=P["navy_deep"],
                marker="o",
                mfc=P["navy_deep"],
                label="Malha grossa ($40 \\times 20$)",
            ),
        ),
        (
            "Fina",
            dict(
                color=P["terracotta"],
                marker="s",
                mfc=P["terracotta"],
                label="Malha fina ($120 \\times 60$)",
            ),
        ),
    ]

    with plt.rc_context(rc_tufte_context()):
        fig, (ax_it, ax_tm) = plt.subplots(
            1, 2, figsize=(12.6, 5.40), gridspec_kw={"wspace": 0.22}
        )
        fig.subplots_adjust(left=0.068, right=0.982, bottom=0.145, top=0.810)

        _add_figure_header(
            fig,
            r"Sensibilidade do Precondicionador PCG-SSOR ao Fator de Relaxação ($\omega \in [0{,}5;\ 1{,}5]$)",
            r"Média $\pm 1\ \mathrm{DP}$ (3 sementes): sobre-relaxação ($\omega > 1$) comprime monotonicamente as iterações na faixa inicial",
        )

        omega_ticks = sorted(df["Omega"].unique())

        for ax in (ax_it, ax_tm):
            style_tufte_axes(ax, grid=True)
            ax.set_xlim(0.40, 1.62)
            ax.set_xticks(omega_ticks)
            ax.set_xticklabels([_fmt_pt(w, 1) for w in omega_ticks])
            ax.set_xlabel(
                r"Fator de relaxação $\omega$ de $M_{\mathrm{SSOR}}(\omega)$",
                fontsize=9.4,
                color=P["ink_secondary"],
                labelpad=6,
            )
            ax.axvline(1.0, color=P["ink_muted"], ls="--", lw=0.85, alpha=0.55, zorder=1)

        set_crisp_title(ax_it, r"(a) Esforço iterativo médio ($\pm 1\ \mathrm{DP}$)", fontsize=10.2)
        set_crisp_title(ax_tm, r"(b) Tempo médio de execução ($\pm 1\ \mathrm{DP}$, escala log)", fontsize=10.2)

        ax_it.set_ylabel("Iterações médias até convergência", fontsize=9.5, color=P["ink_secondary"])
        ax_it.set_ylim(5, 108)

        ax_tm.set_yscale("log")
        ax_tm.set_ylim(0.018, 2.15)
        tm_ticks = [0.02, 0.03, 0.05, 0.10, 0.25, 0.50, 1.00, 1.50]
        ax_tm.yaxis.set_major_locator(FixedLocator(tm_ticks))
        ax_tm.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _fmt_pt(v, 2)))
        ax_tm.yaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
        ax_tm.set_ylabel("Tempo médio de execução (s)", fontsize=9.5, color=P["ink_secondary"])

        _crisp_text(
            ax_it, 1.015, 101.5,
            r"$\omega = 1{,}0$ (Gauss-Seidel simétrico)",
            color=P["ink_muted"], fontsize=7.8, ha="left", va="top",
        )

        for m_name, cfg in mesh_cfg:
            sub = df[df["Malha"] == m_name].sort_values("Omega").reset_index(drop=True)
            if sub.empty:
                continue
            w = sub["Omega"].to_numpy(dtype=float)
            it_m = sub["Iterações_médias"].to_numpy(dtype=float)
            it_sd = sub["Iterações_DP"].fillna(0.0).to_numpy(dtype=float)
            tm_m = sub["Tempo_médio"].to_numpy(dtype=float)
            tm_sd = sub["Tempo_DP"].fillna(0.0).to_numpy(dtype=float)

            ax_it.errorbar(
                w, it_m, yerr=it_sd,
                color=cfg["color"], ls="-", lw=2.05,
                marker=cfg["marker"], markersize=6.0,
                markerfacecolor=cfg["mfc"], markeredgecolor=P["panel_bg"], markeredgewidth=1.0,
                capsize=3.0, elinewidth=1.0, label=cfg["label"], zorder=4,
            )

            ax_tm.errorbar(
                w, tm_m, yerr=tm_sd,
                color=cfg["color"], ls="-", lw=2.05,
                marker=cfg["marker"], markersize=6.0,
                markerfacecolor=cfg["mfc"], markeredgecolor=P["panel_bg"], markeredgewidth=1.0,
                capsize=3.0, elinewidth=1.0, label=cfg["label"], zorder=4,
            )

            idx_min_it = int(np.argmin(it_m))
            idx_min_tm = int(np.argmin(tm_m))

            if m_name == "Fina":
                _crisp_text(
                    ax_it, w[0], it_m[0] + 3.8,
                    f"{_fmt_pt(it_m[0], 0)} iter",
                    color=cfg["color"], fontsize=8.0, ha="center", va="bottom",
                )
                ax_it.annotate(
                    f"Mínimo fina: {_fmt_pt(it_m[idx_min_it], 1)} iter\n"
                    rf"(−{_fmt_pt(100*(1 - it_m[idx_min_it]/it_m[0]), 1)}% vs. $\omega = {_fmt_pt_tex(w[0], 1)}$)",
                    xy=(w[idx_min_it], it_m[idx_min_it]),
                    xytext=(1.06, 66.0),
                    fontsize=8.0,
                    color=cfg["color"],
                    bbox=dict(boxstyle="round,pad=0.28", facecolor=P["legend_bg"], edgecolor=cfg["color"], lw=0.75),
                    arrowprops=dict(arrowstyle="->", color=cfg["color"], lw=0.85, connectionstyle="arc3,rad=0.14"),
                )
                ax_tm.annotate(
                    rf"Menor tempo fina ($\omega = {_fmt_pt_tex(w[idx_min_tm], 1)}$):" + "\n"
                    f"{_fmt_pt(tm_m[idx_min_tm], 3)} s ({_fmt_pt(tm_m[idx_min_tm]*1000, 0)} ms)",
                    xy=(w[idx_min_tm], tm_m[idx_min_tm]),
                    xytext=(0.84, 0.235),
                    fontsize=8.0,
                    color=cfg["color"],
                    bbox=dict(boxstyle="round,pad=0.28", facecolor=P["legend_bg"], edgecolor=cfg["color"], lw=0.75),
                    arrowprops=dict(arrowstyle="->", color=cfg["color"], lw=0.85, connectionstyle="arc3,rad=-0.14"),
                )
            else:
                _crisp_text(
                    ax_it, w[0], it_m[0] + 3.2,
                    f"{_fmt_pt(it_m[0], 1)} iter",
                    color=cfg["color"], fontsize=8.0, ha="center", va="bottom",
                )
                ax_it.annotate(
                    rf"Mínimo grossa ($\omega = {_fmt_pt_tex(w[idx_min_it], 1)}$): {_fmt_pt(it_m[idx_min_it], 2)} iter",
                    xy=(w[idx_min_it], it_m[idx_min_it]),
                    xytext=(0.64, 9.2),
                    fontsize=8.0,
                    color=cfg["color"],
                    bbox=dict(boxstyle="round,pad=0.26", facecolor=P["legend_bg"], edgecolor=cfg["color"], lw=0.75),
                    arrowprops=dict(arrowstyle="->", color=cfg["color"], lw=0.85, connectionstyle="arc3,rad=-0.08"),
                )
                ax_tm.annotate(
                    rf"Menor tempo grossa ($\omega = {_fmt_pt_tex(w[idx_min_tm], 1)}$): {_fmt_pt(tm_m[idx_min_tm]*1000, 2)} ms",
                    xy=(w[idx_min_tm], tm_m[idx_min_tm]),
                    xytext=(0.54, 0.088),
                    fontsize=8.0,
                    color=cfg["color"],
                    bbox=dict(boxstyle="round,pad=0.26", facecolor=P["legend_bg"], edgecolor=cfg["color"], lw=0.75),
                    arrowprops=dict(arrowstyle="->", color=cfg["color"], lw=0.85, connectionstyle="arc3,rad=0.14"),
                )

        leg = ax_tm.legend(
            loc="upper right",
            frameon=True,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            framealpha=0.96,
            fontsize=8.3,
        )
        leg.get_frame().set_linewidth(0.75)

        saved = save_result_figure(fig, output_stem=output_stem, save_formats=save_formats, dpi=300)
        if show:
            plt.show()
        plt.close(fig)
        return saved


# ==============================================================================
# 5. SEÇÃO 4.9 (SÍNTESE A) — PAINEL COMPARATIVO DIRETO: ITERAÇÕES vs. TEMPO REAL
# ==============================================================================
def plot_final_solvers_benchmark_bars(
    df_benchmark_final,
    output_stem="swe_final_solvers_benchmark_bars",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Síntese visual direta (2 x 2) do benchmark final da seção 4.9:
      - Linha superior (a, b): Iterações até ||r_k||_2/||b||_2 <= 10^-10.
      - Linha inferior (c, d): Tempo mediano (± 1 DP, ms em escala log) e speedup.
    """
    df = pd.DataFrame(df_benchmark_final).copy()
    solver_order = ["CG", "PCG-Jacobi", "ADI", "PCG-SSOR"]
    y_pos = np.arange(len(solver_order))[::-1]

    with plt.rc_context(rc_tufte_context()):
        fig, axes = plt.subplots(
            2, 2,
            figsize=(12.9, 7.75),
            gridspec_kw={"hspace": 0.36, "wspace": 0.16},
        )
        fig.subplots_adjust(left=0.112, right=0.982, bottom=0.095, top=0.855)

        _add_figure_header(
            fig,
            r"Síntese Comparativa Final dos Solvers Lineares ($Ax = b$, tolerância $10^{-10}$, 5 repetições)",
            r"O paradoxo central da Etapa 4: maior compressão de iterações (PCG-SSOR / ADI) versus menor tempo efetivo de relógio (PCG-Jacobi)",
            y_title=0.968,
            y_sub=0.934,
        )

        mesh_specs = [
            ("Grossa", 0, "Malha grossa ($40 \\times 20$, $N = 800$)", 98, (0.85, 165.0)),
            ("Fina", 1, "Malha fina ($120 \\times 60$, $N = 7.200$)", 295, (3.20, 2900.0)),
        ]

        pill_label = dict(boxstyle="square,pad=0.10", facecolor=P["panel_bg"], edgecolor="none", alpha=0.86)

        for m_key, col_idx, mesh_lbl, it_xmax, tm_xlim in mesh_specs:
            ax_it = axes[0, col_idx]
            ax_tm = axes[1, col_idx]

            sub = df[df["Malha"] == m_key].set_index("Solver")
            cg_it = float(sub.loc["CG", "Iterações"])
            cg_tm_ms = float(sub.loc["CG", "Tempo mediano (s)"]) * 1000.0

            for ax in (ax_it, ax_tm):
                style_tufte_axes(ax, grid=True)
                ax.set_yticks(y_pos)
                if col_idx == 0:
                    ax.set_yticklabels(
                        [SOLVER_STYLES[s]["short"] for s in solver_order],
                        fontsize=9.3,
                        fontweight="bold",
                        color=P["ink_primary"],
                    )
                else:
                    ax.set_yticklabels([])

            p_let_it = "(a)" if col_idx == 0 else "(b)"
            p_let_tm = "(c)" if col_idx == 0 else "(d)"
            set_crisp_title(ax_it, f"{p_let_it} Esforço iterativo — {mesh_lbl}", fontsize=10.0)
            set_crisp_title(ax_tm, f"{p_let_tm} Tempo mediano (±1 DP) — {mesh_lbl}", fontsize=10.0)

            # --- LINHA SUPERIOR: ITERAÇÕES ---
            ax_it.set_xlim(0, it_xmax)
            ax_it.set_ylim(-0.55, 3.55)
            ax_it.set_xlabel("Iterações até convergência", fontsize=9.1, color=P["ink_secondary"])
            ax_it.axvline(cg_it, color=SOLVER_STYLES["CG"]["color"], ls=":", lw=0.95, alpha=0.65, zorder=1)

            for y, s_name in zip(y_pos, solver_order):
                st = SOLVER_STYLES[s_name]
                val_it = float(sub.loc[s_name, "Iterações"])
                ax_it.hlines(
                    y, 0, val_it,
                    color=st["color"],
                    linewidth=3.2 if s_name == "PCG-SSOR" else 2.2,
                    alpha=0.88,
                    zorder=3,
                )
                ax_it.plot(
                    val_it, y,
                    marker=st["marker"],
                    markersize=7.2,
                    markerfacecolor=st["mfc"],
                    markeredgecolor=st["color"] if st["mfc"] == P["panel_bg"] else P["panel_bg"],
                    markeredgewidth=1.4,
                    zorder=5,
                )

                if s_name == "CG":
                    lbl_it = f"{int(round(val_it))} iter (referência)"
                else:
                    red = 100.0 * (1.0 - val_it / cg_it)
                    suffix_win = " — menor nº de iterações" if s_name == "PCG-SSOR" else ""
                    lbl_it = f"{int(round(val_it))} iter (−{_fmt_pt(red, 1)}%){suffix_win}"

                _crisp_text(
                    ax_it,
                    val_it + it_xmax * 0.022,
                    y,
                    lbl_it,
                    color=st["color"] if s_name in ("PCG-SSOR", "PCG-Jacobi") else P["ink_secondary"],
                    fontsize=8.2,
                    fontweight="bold" if s_name == "PCG-SSOR" else "normal",
                    va="center",
                    ha="left",
                    bbox=pill_label,
                )

            # --- LINHA INFERIOR: TEMPO MEDIANO EM MS (ESCALA LOG) ---
            ax_tm.set_xscale("log")
            ax_tm.set_xlim(*tm_xlim)
            ax_tm.set_ylim(-0.62, 3.55)
            ax_tm.set_xlabel("Tempo mediano de execução (ms, escala logarítmica)", fontsize=9.1, color=P["ink_secondary"])
            ax_tm.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _fmt_int_pt(v) if v >= 10 else _fmt_pt(v, 1)))
            ax_tm.axvline(cg_tm_ms, color=SOLVER_STYLES["CG"]["color"], ls="--", lw=0.95, alpha=0.70, zorder=1)

            # Zona de ganho efetivo sobre o CG
            ax_tm.axvspan(tm_xlim[0], cg_tm_ms, color="#DCE8EE", alpha=0.40, zorder=0)
            _crisp_text(
                ax_tm,
                np.sqrt(tm_xlim[0] * cg_tm_ms),
                -0.50,
                "Zona mais rápida que CG",
                color=P["navy_deep"],
                fontsize=7.35,
                ha="center",
                va="bottom",
            )

            for y, s_name in zip(y_pos, solver_order):
                st = SOLVER_STYLES[s_name]
                t_med_ms = float(sub.loc[s_name, "Tempo mediano (s)"]) * 1000.0
                t_sd_ms = float(sub.loc[s_name, "Tempo DP (s)"]) * 1000.0

                ax_tm.hlines(
                    y, tm_xlim[0], t_med_ms,
                    color=st["color"],
                    linewidth=3.4 if s_name == "PCG-Jacobi" else 2.1,
                    alpha=0.88,
                    zorder=3,
                )
                ax_tm.errorbar(
                    t_med_ms, y, xerr=t_sd_ms,
                    fmt=st["marker"],
                    color=st["color"],
                    markersize=7.2,
                    markerfacecolor=st["mfc"],
                    markeredgecolor=st["color"] if st["mfc"] == P["panel_bg"] else P["panel_bg"],
                    markeredgewidth=1.4,
                    ecolor=st["color"],
                    elinewidth=1.1,
                    capsize=3.0,
                    zorder=5,
                )

                speedup = cg_tm_ms / t_med_ms
                if s_name == "CG":
                    badge = f"{_fmt_pt(t_med_ms, 2)} ms (1,00× — referência)"
                elif speedup >= 1.0:
                    badge = f"{_fmt_pt(t_med_ms, 2)} ms ({_fmt_pt(speedup, 2)}× mais rápido — menor tempo)"
                else:
                    slow = t_med_ms / cg_tm_ms
                    badge = f"{_fmt_pt(t_med_ms, 2 if t_med_ms < 100 else 1)} ms ({_fmt_pt(slow, 1)}× mais lento)"

                _crisp_text(
                    ax_tm,
                    (t_med_ms + t_sd_ms) * 1.14,
                    y,
                    badge,
                    color=P["navy_deep"] if s_name == "PCG-Jacobi" else (st["color"] if s_name == "PCG-SSOR" else P["ink_secondary"]),
                    fontsize=8.1,
                    fontweight="bold" if s_name == "PCG-Jacobi" else "normal",
                    va="center",
                    ha="left",
                    bbox=pill_label,
                )

        saved = save_result_figure(fig, output_stem=output_stem, save_formats=save_formats, dpi=300)
        if show:
            plt.show()
        plt.close(fig)
        return saved


# ==============================================================================
# 6. SEÇÃO 4.9 (SÍNTESE B) — PLANO DE EFICIÊNCIA ISO-TEMPO E ESCALONAMENTO 9x
# ==============================================================================
def plot_final_solvers_isotime_tradeoff(
    df_benchmark_final,
    output_stem="swe_final_solvers_isotime_tradeoff",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Diagrama didático de decomposição do tempo total T_total = N_iter * tau_iter:
      (a) Plano log-log (Iterações vs. Custo unitário por iteração em ms/iter) com
          contornos diagonais de iso-tempo constante e setas Grossa -> Fina.
      (b) Fatores empíricos de crescimento ao refinar 9x o número de incógnitas
          (N = 800 -> 7.200).
    """
    df = pd.DataFrame(df_benchmark_final).copy()
    df["Tempo_ms"] = df["Tempo mediano (s)"] * 1000.0
    df["Tau_ms"] = df["Tempo_ms"] / df["Iterações"]

    solver_order = ["PCG-Jacobi", "CG", "ADI", "PCG-SSOR"]

    with plt.rc_context(rc_tufte_context()):
        fig, (ax_iso, ax_scl) = plt.subplots(
            1, 2,
            figsize=(12.9, 5.95),
            gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.22},
        )
        fig.subplots_adjust(left=0.068, right=0.982, bottom=0.140, top=0.810)

        _add_figure_header(
            fig,
            r"Decomposição Didática do Desempenho: $T_{\mathrm{total}} = N_{\mathrm{iter}} \times \tau_{\mathrm{iter}}$ e Escalonamento ($N: 800 \to 7.200$)",
            r"Por que menos iterações nem sempre significam menor tempo: separação entre eficácia matemática e custo computacional unitário",
        )

        # --- PAINEL (a): PLANO ISO-TEMPO ---
        style_tufte_axes(ax_iso, grid=True)
        set_crisp_title(ax_iso, r"(a) Plano de eficiência e linhas de iso-tempo ($T = N_{\mathrm{iter}} \cdot \tau_{\mathrm{iter}}$)", fontsize=10.1)
        ax_iso.set_xscale("log")
        ax_iso.set_yscale("log")
        ax_iso.set_xlim(11.0, 440.0)
        ax_iso.set_ylim(0.014, 36.0)

        x_ticks_iso = [15, 25, 40, 60, 100, 160, 250, 400]
        ax_iso.xaxis.set_major_locator(FixedLocator(x_ticks_iso))
        ax_iso.xaxis.set_major_formatter(FuncFormatter(lambda v, _: str(int(v))))
        ax_iso.xaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))

        y_ticks_iso = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
        ax_iso.yaxis.set_major_locator(FixedLocator(y_ticks_iso))
        ax_iso.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: _fmt_pt(v, 2 if v < 0.1 else (1 if v < 1 else 0)))
        )
        ax_iso.yaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))

        ax_iso.set_xlabel(r"Iterações até convergência ($N_{\mathrm{iter}}$)", fontsize=9.4, color=P["ink_secondary"], labelpad=6)
        ax_iso.set_ylabel(r"Custo mediano por iteração ($\tau_{\mathrm{iter}}$, ms/iter)", fontsize=9.4, color=P["ink_secondary"])

        # Faixa arquitetural com título no quadrante esquerdo livre (x = 12..42, y ~ 0.115)
        ax_iso.axhspan(0.020, 0.130, color="#DCE8EE", alpha=0.34, zorder=0)
        _crisp_text(
            ax_iso, 12.2, 0.118,
            "Regime vetorizado Matrix-Free\n(SIMD em arrays NumPy)",
            color=P["navy_deep"], fontsize=7.55, ha="left", va="top",
        )

        # Contornos diagonais de iso-tempo com rótulos em zonas 100% livres de dados
        x_grid = np.geomspace(11.0, 440.0, 220)
        iso_levels = [
            (2.0, "2 ms", 105.0),     # y = 0.019 (abaixo dos pontos)
            (5.0, "5 ms", 22.0),      # y = 0.227 (quadrante esquerdo livre)
            (15.0, "15 ms", 22.0),    # y = 0.682 (quadrante esquerdo livre)
            (50.0, "50 ms", 230.0),   # y = 0.217 (quadrante direito livre)
            (150.0, "150 ms", 275.0), # y = 0.545 (quadrante direito livre)
            (500.0, "500 ms", 275.0), # y = 1.818 (quadrante direito livre)
        ]
        for t_ms, t_lbl, x_lbl in iso_levels:
            y_iso = t_ms / x_grid
            ax_iso.plot(x_grid, y_iso, color=P["ink_muted"], ls="--", lw=0.78, alpha=0.50, zorder=1)
            y_at = t_ms / x_lbl
            ax_iso.text(
                x_lbl, y_at * 1.07,
                f"T = {t_lbl}",
                fontsize=7.25,
                color=P["ink_muted"],
                rotation=-26,
                ha="center",
                va="bottom",
                bbox=dict(boxstyle="square,pad=0.08", facecolor=P["panel_bg"], edgecolor="none", alpha=0.82),
            )

        # Offsets cuidadosamente calibrados para zero sobreposição
        pill_iso = dict(boxstyle="round,pad=0.14", facecolor=P["panel_bg"], edgecolor="none", alpha=0.82)
        label_offsets = {
            ("PCG-Jacobi", "Grossa"): (-6, -10, "center", "top"),
            ("PCG-Jacobi", "Fina"): (0, 10, "center", "bottom"),
            ("CG", "Grossa"): (0, 9, "center", "bottom"),
            ("CG", "Fina"): (8, -2, "left", "center"),
            ("ADI", "Grossa"): (0, -11, "center", "top"),
            ("ADI", "Fina"): (8, -6, "left", "top"),
            ("PCG-SSOR", "Grossa"): (8, 5, "left", "bottom"),
            ("PCG-SSOR", "Fina"): (9, 4, "left", "bottom"),
        }

        for s_name in solver_order:
            st = SOLVER_STYLES[s_name]
            row_c = df[(df["Solver"] == s_name) & (df["Malha"] == "Grossa")].iloc[0]
            row_f = df[(df["Solver"] == s_name) & (df["Malha"] == "Fina")].iloc[0]

            xc, yc = float(row_c["Iterações"]), float(row_c["Tau_ms"])
            xf, yf = float(row_f["Iterações"]), float(row_f["Tau_ms"])

            arr = FancyArrowPatch(
                (xc, yc), (xf, yf),
                arrowstyle="-|>",
                mutation_scale=10.5,
                lw=1.45,
                color=st["color"],
                alpha=0.85,
                shrinkA=6,
                shrinkB=6,
                zorder=4,
            )
            ax_iso.add_patch(arr)

            ax_iso.plot(
                xc, yc,
                marker=st["marker"],
                markersize=7.2,
                markerfacecolor=P["panel_bg"],
                markeredgecolor=st["color"],
                markeredgewidth=1.7,
                zorder=5,
            )
            ax_iso.plot(
                xf, yf,
                marker=st["marker"],
                markersize=7.8,
                markerfacecolor=st["color"],
                markeredgecolor=P["panel_bg"],
                markeredgewidth=1.0,
                zorder=6,
            )

            for m_tag, xv, yv, t_tot in [
                ("Grossa", xc, yc, float(row_c["Tempo_ms"])),
                ("Fina", xf, yf, float(row_f["Tempo_ms"])),
            ]:
                dx_pt, dy_pt, ha_v, va_v = label_offsets[(s_name, m_tag)]
                tag_mesh = "G" if m_tag == "Grossa" else "F"
                txt = f"{st['short']} ({tag_mesh}: {_fmt_pt(t_tot, 1 if t_tot < 100 else 0)} ms)"
                ax_iso.annotate(
                    txt,
                    xy=(xv, yv),
                    xytext=(dx_pt, dy_pt),
                    textcoords="offset points",
                    fontsize=7.7,
                    fontweight="bold" if (s_name == "PCG-Jacobi" and m_tag == "Fina") else "normal",
                    color=st["color"],
                    ha=ha_v,
                    va=va_v,
                    bbox=pill_iso,
                    zorder=7,
                )

        ax_iso.plot([], [], marker="o", ls="none", mfc=P["panel_bg"], mec=P["ink_primary"], mew=1.6, ms=6.5, label="Malha grossa (G: $40 \\times 20$)")
        ax_iso.plot([], [], marker="o", ls="none", mfc=P["ink_primary"], mec=P["panel_bg"], mew=1.0, ms=6.8, label="Malha fina (F: $120 \\times 60$)")
        leg_iso = ax_iso.legend(
            loc="upper right",
            frameon=True,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            fontsize=8.0,
        )
        leg_iso.get_frame().set_linewidth(0.75)

        # --- PAINEL (b): ESCALONAMENTO EMPÍRICO SOB REFINAMENTO 9x ---
        style_tufte_axes(ax_scl, grid=True)
        set_crisp_title(ax_scl, r"(b) Fator de crescimento ($40\times 20 \to 120\times 60$, $9\times$ incógnitas)", fontsize=10.1)

        y_idx = np.arange(len(solver_order))[::-1]
        bar_h = 0.30

        it_ratios = []
        tm_ratios = []
        for s_name in solver_order:
            rc = df[(df["Solver"] == s_name) & (df["Malha"] == "Grossa")].iloc[0]
            rf = df[(df["Solver"] == s_name) & (df["Malha"] == "Fina")].iloc[0]
            it_ratios.append(float(rf["Iterações"]) / float(rc["Iterações"]))
            tm_ratios.append(float(rf["Tempo_ms"]) / float(rc["Tempo_ms"]))

        ax_scl.set_xlim(0, 23.8)
        ax_scl.set_xticks([0, 5, 10, 15, 20])
        ax_scl.set_xticklabels(["0", "5", "10", "15", "20"])
        ax_scl.set_ylim(-0.65, 3.65)
        ax_scl.set_yticks(y_idx)
        ax_scl.set_yticklabels(
            [SOLVER_STYLES[s]["short"] for s in solver_order],
            fontsize=9.2,
            fontweight="bold",
            color=P["ink_primary"],
        )
        ax_scl.set_xlabel(
            r"Razão de crescimento ($\mathrm{valor}_{\mathrm{fina}} / \mathrm{valor}_{\mathrm{grossa}}$)",
            fontsize=9.3,
            color=P["ink_secondary"],
            labelpad=6,
        )

        ax_scl.axvline(9.0, color=P["amber_acc"], ls="--", lw=1.1, zorder=2)
        _crisp_text(
            ax_scl, 9.3, 3.52,
            r"Razão de incógnitas ($9{,}0\times$)",
            color=P["amber_acc"], fontsize=7.8, ha="left", va="top",
        )

        pill_bar = dict(boxstyle="square,pad=0.08", facecolor=P["panel_bg"], edgecolor="none", alpha=0.85)
        for idx_s, (y, s_name) in enumerate(zip(y_idx, solver_order)):
            st = SOLVER_STYLES[s_name]
            r_it = it_ratios[idx_s]
            r_tm = tm_ratios[idx_s]

            ax_scl.barh(
                y + bar_h * 0.55, r_it, height=bar_h * 0.88,
                color=P["legend_bg"], edgecolor=st["color"], linewidth=1.35,
                zorder=3,
            )
            _crisp_text(
                ax_scl, r_it + 0.35, y + bar_h * 0.55,
                f"{_fmt_pt(r_it, 2)}× iter",
                color=P["ink_secondary"], fontsize=7.9, va="center", ha="left", bbox=pill_bar,
            )

            ax_scl.barh(
                y - bar_h * 0.55, r_tm, height=bar_h * 0.88,
                color=st["color"], edgecolor=st["color"], alpha=0.88,
                zorder=4,
            )
            _crisp_text(
                ax_scl, r_tm + 0.35, y - bar_h * 0.55,
                f"{_fmt_pt(r_tm, 2)}× tempo",
                color=st["color"], fontsize=8.0, fontweight="bold", va="center", ha="left", bbox=pill_bar,
            )

        # Legenda posicionada na região central-direita livre (ao lado de CG, x = 9.5..23)
        legend_handles = [
            Patch(facecolor=P["legend_bg"], edgecolor=P["ink_secondary"], lw=1.3, label=r"Razão de iterações ($N_{\mathrm{iter,F}}/N_{\mathrm{iter,G}}$)"),
            Patch(facecolor=P["navy_deep"], edgecolor=P["navy_deep"], alpha=0.88, label=r"Razão de tempo real ($T_{\mathrm{F}}/T_{\mathrm{G}}$)"),
        ]
        leg_s = ax_scl.legend(
            handles=legend_handles,
            loc="center right",
            bbox_to_anchor=(0.985, 0.57),
            frameon=True,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            fontsize=7.8,
        )
        leg_s.get_frame().set_linewidth(0.75)

        saved = save_result_figure(fig, output_stem=output_stem, save_formats=save_formats, dpi=300)
        if show:
            plt.show()
        plt.close(fig)
        return saved


# ==============================================================================
# 7. SEÇÃO 4.9 (SÍNTESE C) — DUALIDADE: CONVERGÊNCIA POR ITERAÇÃO vs. TEMPO REAL
# ==============================================================================
def plot_final_solvers_convergence_duality(
    trajectories_fine,
    df_benchmark_final,
    tol=1e-10,
    output_stem="swe_final_solvers_convergence_duality",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Ilustração didática da seção 4.9 na malha fina (120 x 60, N = 7.200):
      (a) Resíduo relativo ||r_k||_2 / ||b||_2 em função da iteração k.
      (b) O mesmo histórico mapeado para o tempo real acumulado (ms, escala log),
          revelando a inversão completa das curvas.
    """
    df = pd.DataFrame(df_benchmark_final)
    sub_f = df[df["Malha"] == "Fina"].set_index("Solver")

    solver_order = ["PCG-SSOR", "ADI", "PCG-Jacobi", "CG"]

    with plt.rc_context(rc_tufte_context()):
        fig, (ax_it, ax_tm) = plt.subplots(
            1, 2,
            figsize=(12.9, 5.55),
            sharey=True,
            gridspec_kw={"wspace": 0.11},
        )
        fig.subplots_adjust(left=0.070, right=0.982, bottom=0.145, top=0.805)

        _add_figure_header(
            fig,
            r"Dualidade da Convergência na Malha Fina ($120 \times 60$, $N = 7.200$): Iteração Algébrica versus Tempo de Relógio",
            r"Mesmo sistema $Ax = b$ (semente 42, tolerância $10^{-10}$): a ordenação dos métodos inverte-se ao passar de iterações ($k$) para milissegundos ($t$)",
        )

        for ax in (ax_it, ax_tm):
            style_tufte_axes(ax, grid=True)
            ax.set_yscale("log")
            ax.set_ylim(1.2e-11, 2.8)
            ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
            ax.axhline(tol, color=P["amber_acc"], ls=":", lw=1.05, zorder=2)

        set_crisp_title(ax_it, r"(a) Visão matemática: queda do resíduo por iteração ($k$)", fontsize=10.1)
        set_crisp_title(ax_tm, r"(b) Visão computacional: queda do resíduo no tempo real ($t$, ms)", fontsize=10.1)

        ax_it.set_xlim(0, 268)
        ax_it.set_xlabel("Iteração ($k$)", fontsize=9.4, color=P["ink_secondary"], labelpad=6)
        ax_it.set_ylabel(r"Resíduo relativo ($\|r\|_2 / \|b\|_2$)", fontsize=9.6, color=P["ink_secondary"])

        ax_tm.set_xscale("log")
        ax_tm.set_xlim(0.042, 2350.0)
        t_ticks = [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 12.0, 30.0, 100.0, 250.0, 500.0, 1500.0]
        ax_tm.xaxis.set_major_locator(FixedLocator(t_ticks))
        ax_tm.xaxis.set_major_formatter(
            FuncFormatter(lambda v, _: _fmt_int_pt(v) if v >= 1 else _fmt_pt(v, 2 if v < 0.1 else 1))
        )
        ax_tm.xaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
        ax_tm.set_xlabel("Tempo de relógio acumulado (ms, escala logarítmica)", fontsize=9.4, color=P["ink_secondary"], labelpad=6)

        endpoints_it = {}
        endpoints_tm = {}
        tau_ssor_1 = None

        for s_name in solver_order:
            st = SOLVER_STYLES[s_name]
            raw_h = np.asarray(trajectories_fine[s_name], dtype=float)
            rel_h = np.maximum(raw_h / raw_h[0], 1e-16)
            k_arr = np.arange(len(rel_h))
            n_it = len(rel_h) - 1

            t_med_ms = float(sub_f.loc[s_name, "Tempo mediano (s)"]) * 1000.0
            tau_ms = t_med_ms / max(n_it, 1)

            ax_it.plot(
                k_arr, rel_h,
                color=st["color"],
                linestyle=st["ls"],
                linewidth=st["lw"],
                label=st["label"],
                zorder=5 if s_name in ("PCG-Jacobi", "PCG-SSOR") else 4,
            )
            ax_it.plot(
                k_arr[-1], rel_h[-1],
                marker=st["marker"],
                markersize=st["ms"] + 0.8,
                markerfacecolor=st["mfc"],
                markeredgecolor=st["mec"],
                markeredgewidth=1.2,
                zorder=6,
            )
            endpoints_it[s_name] = (int(k_arr[-1]), float(rel_h[-1]))

            t_arr = k_arr[1:] * tau_ms
            r_arr = rel_h[1:]
            ax_tm.plot(
                t_arr, r_arr,
                color=st["color"],
                linestyle=st["ls"],
                linewidth=st["lw"],
                label=st["label"],
                zorder=5 if s_name in ("PCG-Jacobi", "PCG-SSOR") else 4,
            )
            if s_name == "PCG-SSOR":
                tau_ssor_1 = float(t_arr[0])
                ax_tm.plot(
                    t_arr[0], r_arr[0],
                    marker="s", markersize=5.8,
                    markerfacecolor=P["panel_bg"], markeredgecolor=P["terracotta"], markeredgewidth=1.5,
                    zorder=7,
                )
            ax_tm.plot(
                t_arr[-1], r_arr[-1],
                marker=st["marker"],
                markersize=st["ms"] + 0.8,
                markerfacecolor=st["mfc"],
                markeredgecolor=st["mec"],
                markeredgewidth=1.2,
                zorder=6,
            )
            endpoints_tm[s_name] = (float(t_arr[-1]), float(r_arr[-1]), float(r_arr[0]))

        pill_c = dict(boxstyle="square,pad=0.08", facecolor=P["panel_bg"], edgecolor="none", alpha=0.86)

        # Cotas diretas no painel (a) sem tocar na curva ADI
        _crisp_text(ax_it, endpoints_it["PCG-SSOR"][0] + 4, endpoints_it["PCG-SSOR"][1] * 2.2,
                    f"1º: SSOR (k = {endpoints_it['PCG-SSOR'][0]})",
                    color=P["terracotta"], fontsize=8.0, fontweight="bold", ha="left", va="bottom", bbox=pill_c)
        _crisp_text(ax_it, endpoints_it["ADI"][0], endpoints_it["ADI"][1] * 0.42,
                    f"2º: ADI (k = {endpoints_it['ADI'][0]})",
                    color=P["teal_mid"], fontsize=8.0, ha="center", va="top")
        _crisp_text(ax_it, endpoints_it["PCG-Jacobi"][0] + 4, endpoints_it["PCG-Jacobi"][1] * 2.1,
                    f"3º: Jacobi (k = {endpoints_it['PCG-Jacobi'][0]})",
                    color=P["navy_deep"], fontsize=8.0, ha="left", va="bottom", bbox=pill_c)
        _crisp_text(ax_it, endpoints_it["CG"][0], endpoints_it["CG"][1] * 0.42,
                    f"4º: CG (k = {endpoints_it['CG'][0]})",
                    color=SOLVER_STYLES["CG"]["color"], fontsize=8.0, ha="center", va="top")

        # Marco didático central no painel (b)
        t_jac_end = endpoints_tm["PCG-Jacobi"][0]
        ax_tm.axvline(t_jac_end, color=P["navy_deep"], ls="--", lw=0.95, alpha=0.65, zorder=2)

        if tau_ssor_1 is not None:
            ax_tm.annotate(
                f"1ª iteração do SSOR ({_fmt_pt(tau_ssor_1, 1)} ms):\n"
                f"PCG-Jacobi já convergiu em {_fmt_pt(t_jac_end, 2)} ms!",
                xy=(tau_ssor_1, endpoints_tm["PCG-SSOR"][2]),
                xytext=(0.070, 1.8e-4),
                fontsize=7.95,
                color=P["navy_deep"],
                bbox=dict(
                    boxstyle="round,pad=0.32",
                    facecolor=P["legend_bg"],
                    edgecolor=P["navy_deep"],
                    linewidth=0.80,
                ),
                arrowprops=dict(
                    arrowstyle="->",
                    color=P["terracotta"],
                    lw=0.90,
                    connectionstyle="arc3,rad=-0.16",
                ),
                zorder=8,
            )

        _crisp_text(
            ax_tm, t_jac_end * 0.86, endpoints_tm["PCG-Jacobi"][1] * 0.42,
            f"1º no relógio: Jacobi ({_fmt_pt(t_jac_end, 2)} ms)",
            color=P["navy_deep"], fontsize=8.0, fontweight="bold", ha="right", va="top",
        )
        _crisp_text(
            ax_tm, endpoints_tm["CG"][0] * 1.12, endpoints_tm["CG"][1] * 2.2,
            f"2º: CG ({_fmt_pt(endpoints_tm['CG'][0], 2)} ms)",
            color=SOLVER_STYLES["CG"]["color"], fontsize=7.95, ha="left", va="bottom", bbox=pill_c,
        )
        _crisp_text(
            ax_tm, endpoints_tm["ADI"][0], endpoints_tm["ADI"][1] * 0.42,
            f"3º: ADI ({_fmt_pt(endpoints_tm['ADI'][0], 0)} ms)",
            color=P["teal_mid"], fontsize=8.0, ha="center", va="top",
        )
        _crisp_text(
            ax_tm, endpoints_tm["PCG-SSOR"][0] * 1.16, endpoints_tm["PCG-SSOR"][1] * 1.85,
            f"4º: SSOR ({_fmt_pt(endpoints_tm['PCG-SSOR'][0], 0)} ms)",
            color=P["terracotta"], fontsize=8.0, ha="left", va="bottom", bbox=pill_c,
        )

        leg = ax_it.legend(
            loc="upper right",
            frameon=True,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            framealpha=0.96,
            fontsize=8.05,
            handlelength=2.5,
        )
        leg.get_frame().set_linewidth(0.75)

        saved = save_result_figure(fig, output_stem=output_stem, save_formats=save_formats, dpi=300)
        if show:
            plt.show()
        plt.close(fig)
        return saved
