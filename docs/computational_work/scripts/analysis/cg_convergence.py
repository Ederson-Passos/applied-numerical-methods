"""
Visualização da convergência do Gradiente Conjugado sem precondicionamento
(Seção 3.3.4 — Validação isolada do solucionador nas malhas grossa e fina).

Estrutura em dois painéis alinhados pelo mesmo eixo de iterações k (princípio
de pequenos múltiplos de Edward Tufte, sem poluição visual e mantendo a mesma
largura de leitura no notebook):
  (a) Norma do resíduo absoluto ||r^(k)||_2 vs. iteração k (preservando
      integralmente o gráfico original).
  (b) Norma do resíduo relativo ||r^(k)||_2 / ||b||_2 vs. iteração k,
      evidenciando a partida comum em 10^0 = 1 e o cruzamento exato do
      critério de parada (tol = 10^-10) em ambas as malhas.

Salva e sobrescreve automaticamente a cada execução em:
  `docs/computational_work/figures/results/swe_cg_convergence.{png,svg,pdf}`
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, MaxNLocator

from .style import (
    PALETTE_RESULTS as P,
    rc_tufte_context,
    style_tufte_axes,
    set_crisp_title,
    save_result_figure,
)


def _fmt_sci_tex(val):
    """Formata float em notação científica LaTeX limpa com vírgula decimal."""
    if val == 0.0:
        return "0"
    mant, exp = f"{val:.2e}".split("e")
    mant_pt = mant.replace(".", "{,}")
    exp_int = int(exp)
    return rf"{mant_pt} \times 10^{{{exp_int}}}"


def _extract_histories(res_obj):
    """
    Extrai os históricos absoluto e relativo de um dicionário retornado por
    `conjugate_gradient` (com fallback seguro caso apenas o absoluto exista).
    """
    if isinstance(res_obj, dict):
        abs_h = np.asarray(res_obj["residual_history"], dtype=np.float64)
        if "relative_residual_history" in res_obj:
            rel_h = np.asarray(res_obj["relative_residual_history"], dtype=np.float64)
        elif "norm_b" in res_obj and res_obj["norm_b"] > 0:
            rel_h = abs_h / float(res_obj["norm_b"])
        elif "relative_residual" in res_obj and abs_h[-1] > 0:
            scale_b = abs_h[-1] / float(res_obj["relative_residual"])
            rel_h = abs_h / scale_b
        else:
            rel_h = abs_h / (abs_h[0] if abs_h[0] > 0 else 1.0)
        tol_val = float(res_obj.get("tol", 1e-10))
    else:
        abs_h = np.asarray(res_obj, dtype=np.float64)
        rel_h = abs_h / (abs_h[0] if abs_h[0] > 0 else 1.0)
        tol_val = 1e-10
    return abs_h, rel_h, tol_val


def plot_cg_convergence(
    result_cg_coarse,
    result_cg_fine,
    tol=None,
    output_stem="swe_cg_convergence",
    save_formats=("png", "svg", "pdf"),
    show=True,
    return_paths=False,
):
    """
    Plota as curvas semilogarítmicas de convergência do resíduo absoluto e do
    resíduo relativo do Gradiente Conjugado nas malhas grossa e fina, salvando
    e sobrescrevendo automaticamente os arquivos em `figures/results/`.
    """
    abs_coarse, rel_coarse, tol_c = _extract_histories(result_cg_coarse)
    abs_fine, rel_fine, tol_f = _extract_histories(result_cg_fine)
    tol_ref = float(tol if tol is not None else min(tol_c, tol_f))

    k_coarse = np.arange(abs_coarse.size)
    k_fine = np.arange(abs_fine.size)

    n_it_coarse = int(k_coarse[-1])
    n_it_fine = int(k_fine[-1])

    with plt.rc_context(rc_tufte_context()):
        fig, (ax_abs, ax_rel) = plt.subplots(
            2, 1,
            figsize=(9.8, 7.8),
            dpi=180,
            sharex=True,
            gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0.22},
        )

        for ax in (ax_abs, ax_rel):
            style_tufte_axes(ax, grid=True)
            ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
            ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(
                True,
                which="minor",
                axis="y",
                linestyle=":",
                linewidth=0.40,
                color=P["grid_line"],
                alpha=0.50,
                zorder=0,
            )
            # Guias verticais contínuas entre os dois painéis nos pontos de convergência
            ax.axvline(
                n_it_coarse,
                color=P["navy_deep"],
                linewidth=0.80,
                linestyle="--",
                alpha=0.36,
                zorder=2,
            )
            ax.axvline(
                n_it_fine,
                color=P["terracotta"],
                linewidth=0.80,
                linestyle="--",
                alpha=0.36,
                zorder=2,
            )
            ax.tick_params(axis="both", labelsize=9.2)

        # ===================================================================
        # PAINEL (a): Norma do Resíduo Absoluto ||r^(k)||_2
        # ===================================================================
        ax_abs.semilogy(
            k_coarse,
            abs_coarse,
            color=P["navy_deep"],
            linewidth=2.15,
            zorder=4,
            label=f"Malha grossa ({n_it_coarse} iterações)",
        )
        ax_abs.plot(
            [k_coarse[0], k_coarse[-1]],
            [abs_coarse[0], abs_coarse[-1]],
            linestyle="none",
            marker="o",
            markersize=5.5,
            markerfacecolor=P["navy_deep"],
            markeredgecolor=P["panel_bg"],
            markeredgewidth=1.0,
            zorder=6,
        )

        ax_abs.semilogy(
            k_fine,
            abs_fine,
            color=P["terracotta"],
            linewidth=2.15,
            zorder=5,
            label=f"Malha fina ({n_it_fine} iterações)",
        )
        ax_abs.plot(
            [k_fine[0], k_fine[-1]],
            [abs_fine[0], abs_fine[-1]],
            linestyle="none",
            marker="s",
            markersize=5.3,
            markerfacecolor=P["terracotta"],
            markeredgecolor=P["panel_bg"],
            markeredgewidth=1.0,
            zorder=6,
        )

        ax_abs.annotate(
            rf"$k = {n_it_coarse}$: $\;\|\mathbf{{r}}\|_2 = {_fmt_sci_tex(abs_coarse[-1])}$",
            xy=(n_it_coarse, abs_coarse[-1]),
            xytext=(11, 7),
            textcoords="offset points",
            fontsize=8.45,
            fontweight="bold",
            color=P["navy_deep"],
            ha="left",
            va="bottom",
            arrowprops=dict(arrowstyle="-", color=P["navy_deep"], lw=0.75, shrinkA=0, shrinkB=3),
            bbox=dict(
                boxstyle="square,pad=0.18",
                facecolor=P["panel_bg"],
                edgecolor=P["navy_deep"],
                linewidth=0.65,
                alpha=0.95,
            ),
            zorder=7,
        )

        ax_abs.annotate(
            rf"$k = {n_it_fine}$: $\;\|\mathbf{{r}}\|_2 = {_fmt_sci_tex(abs_fine[-1])}$",
            xy=(n_it_fine, abs_fine[-1]),
            xytext=(-11, -12),
            textcoords="offset points",
            fontsize=8.45,
            fontweight="bold",
            color=P["terracotta"],
            ha="right",
            va="top",
            arrowprops=dict(arrowstyle="-", color=P["terracotta"], lw=0.75, shrinkA=0, shrinkB=3),
            bbox=dict(
                boxstyle="square,pad=0.18",
                facecolor=P["panel_bg"],
                edgecolor=P["terracotta"],
                linewidth=0.65,
                alpha=0.95,
            ),
            zorder=7,
        )

        y_abs_min = min(float(np.min(abs_coarse)), float(np.min(abs_fine)))
        y_abs_max = max(float(np.max(abs_coarse)), float(np.max(abs_fine)))
        ax_abs.set_ylim(y_abs_min * 0.25, y_abs_max * 3.8)
        ax_abs.set_ylabel(
            r"Norma do resíduo ($\|\mathbf{r}^{(k)}\|_2$)",
            fontsize=10.0,
            color=P["ink_primary"],
            labelpad=6,
        )

        set_crisp_title(
            ax_abs,
            "(a) Norma do resíduo absoluto",
            loc="left",
            pad=7,
            fontsize=10.4,
        )
        ax_abs.text(
            1.0,
            1.02,
            r"Sem precondicionamento ($M = I$)",
            transform=ax_abs.transAxes,
            fontsize=9.1,
            fontstyle="italic",
            color=P["ink_muted"],
            ha="right",
            va="bottom",
        )

        fig.suptitle(
            "Convergência do Gradiente Conjugado",
            x=0.10,
            y=0.975,
            ha="left",
            fontsize=12.2,
            fontweight="bold",
            color=P["navy_deep"],
        )

        leg = ax_abs.legend(
            loc="upper right",
            frameon=True,
            fancybox=False,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            framealpha=0.96,
            fontsize=9.2,
            borderpad=0.46,
            handlelength=2.3,
        )
        leg.get_frame().set_linewidth(0.80)

        # ===================================================================
        # PAINEL (b): Norma do Resíduo Relativo ||r^(k)||_2 / ||b||_2
        # ===================================================================
        ax_rel.semilogy(
            k_coarse,
            rel_coarse,
            color=P["navy_deep"],
            linewidth=2.15,
            zorder=4,
        )
        ax_rel.semilogy(
            k_fine,
            rel_fine,
            color=P["terracotta"],
            linewidth=2.15,
            zorder=5,
        )

        # Partida comum normalizada em (k = 0, 10^0 = 1) + pontos finais
        ax_rel.plot(
            0,
            rel_coarse[0],
            marker="o",
            markersize=6.0,
            markerfacecolor=P["panel_bg"],
            markeredgecolor=P["ink_primary"],
            markeredgewidth=1.4,
            zorder=7,
        )
        ax_rel.plot(
            k_coarse[-1],
            rel_coarse[-1],
            marker="o",
            markersize=5.5,
            markerfacecolor=P["navy_deep"],
            markeredgecolor=P["panel_bg"],
            markeredgewidth=1.0,
            zorder=6,
        )
        ax_rel.plot(
            k_fine[-1],
            rel_fine[-1],
            marker="s",
            markersize=5.3,
            markerfacecolor=P["terracotta"],
            markeredgecolor=P["panel_bg"],
            markeredgewidth=1.0,
            zorder=6,
        )

        # Linha horizontal exata do critério de parada relativo (tol = 10^-10)
        ax_rel.axhline(
            tol_ref,
            color=P["teal_mid"],
            linewidth=1.15,
            linestyle="-.",
            alpha=0.90,
            zorder=3,
        )
        exp_tol = int(round(np.log10(tol_ref)))
        ax_rel.text(
            4.0,
            tol_ref * 1.65,
            rf"Critério de parada ($\mathrm{{tol}} = 10^{{{exp_tol}}}$)",
            fontsize=8.35,
            fontweight="bold",
            color=P["teal_mid"],
            ha="left",
            va="bottom",
            bbox=dict(boxstyle="square,pad=0.12", facecolor=P["panel_bg"], edgecolor="none", alpha=0.92),
            zorder=6,
        )

        # Anotações terminais do resíduo relativo em quadrantes 100% livres!
        ax_rel.annotate(
            rf"$k = {n_it_coarse}$: $\;\|\mathbf{{r}}\|_2 / \|\mathbf{{b}}\|_2 = {_fmt_sci_tex(rel_coarse[-1])}$",
            xy=(n_it_coarse, rel_coarse[-1]),
            xytext=(12, 14),
            textcoords="offset points",
            fontsize=8.45,
            fontweight="bold",
            color=P["navy_deep"],
            ha="left",
            va="bottom",
            arrowprops=dict(arrowstyle="-", color=P["navy_deep"], lw=0.75, shrinkA=0, shrinkB=3),
            bbox=dict(
                boxstyle="square,pad=0.18",
                facecolor=P["panel_bg"],
                edgecolor=P["navy_deep"],
                linewidth=0.65,
                alpha=0.95,
            ),
            zorder=7,
        )

        ax_rel.annotate(
            rf"$k = {n_it_fine}$: $\;\|\mathbf{{r}}\|_2 / \|\mathbf{{b}}\|_2 = {_fmt_sci_tex(rel_fine[-1])}$",
            xy=(n_it_fine, rel_fine[-1]),
            xytext=(-12, -12),
            textcoords="offset points",
            fontsize=8.45,
            fontweight="bold",
            color=P["terracotta"],
            ha="right",
            va="top",
            arrowprops=dict(arrowstyle="-", color=P["terracotta"], lw=0.75, shrinkA=0, shrinkB=3),
            bbox=dict(
                boxstyle="square,pad=0.18",
                facecolor=P["panel_bg"],
                edgecolor=P["terracotta"],
                linewidth=0.65,
                alpha=0.95,
            ),
            zorder=7,
        )

        set_crisp_title(
            ax_rel,
            r"(b) Norma do resíduo relativo — partida comum em $\|\mathbf{r}^{(0)}\|_2 / \|\mathbf{b}\|_2 = 1$",
            loc="left",
            pad=7,
            fontsize=10.4,
        )

        y_rel_min = min(float(np.min(rel_coarse)), float(np.min(rel_fine)), tol_ref)
        y_rel_max = max(float(np.max(rel_coarse)), float(np.max(rel_fine)), 1.0)
        ax_rel.set_ylim(y_rel_min * 0.03, y_rel_max * 3.5)

        x_max_pad = max(n_it_coarse, n_it_fine) * 1.07
        ax_rel.set_xlim(-max(1.0, 0.025 * x_max_pad), x_max_pad)

        ax_rel.set_xlabel(
            r"Iteração ($k$)",
            fontsize=10.4,
            color=P["ink_primary"],
            labelpad=6,
        )
        ax_rel.set_ylabel(
            r"Resíduo relativo ($\|\mathbf{r}^{(k)}\|_2 / \|\mathbf{b}\|_2$)",
            fontsize=10.0,
            color=P["ink_primary"],
            labelpad=6,
        )

        fig.align_ylabels((ax_abs, ax_rel))
        fig.subplots_adjust(left=0.10, right=0.98, top=0.91, bottom=0.08, hspace=0.22)

        saved_paths = save_result_figure(
            fig,
            output_stem=output_stem,
            save_formats=save_formats,
            dpi=300,
        )

        if show:
            plt.show()
        plt.close(fig)

    return saved_paths if return_paths else None
