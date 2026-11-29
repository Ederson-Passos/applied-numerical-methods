"""
Visualização da convergência do Gradiente Conjugado sem precondicionamento
(Seção 3.3.4 — Validação isolada do solucionador nas malhas grossa e fina).

Preserva integralmente o conteúdo do gráfico semilog de decaimento da norma do
resíduo euclidiano ||r^(k)||_2 por iteração k para `result_cg_coarse` e
`result_cg_fine`, aplicando a identidade visual editorial Edward Tufte / anos
80–90 e salvando/sobrescrevendo automaticamente a cada execução em:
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
    mant, exp = f"{val:.2e}".split("e")
    mant_pt = mant.replace(".", "{,}")
    exp_int = int(exp)
    return rf"{mant_pt} \times 10^{{{exp_int}}}"


def plot_cg_convergence(
    result_cg_coarse,
    result_cg_fine,
    output_stem="swe_cg_convergence",
    save_formats=("png", "svg", "pdf"),
    show=True,
    return_paths=False,
):
    """
    Plota as curvas semilogarítmicas de convergência do Gradiente Conjugado
    para as malhas grossa e fina, sobrescrevendo os arquivos na subpasta
    `docs/computational_work/figures/results/` a cada nova execução.
    """
    hist_coarse = np.asarray(
        result_cg_coarse["residual_history"]
        if isinstance(result_cg_coarse, dict)
        else result_cg_coarse,
        dtype=np.float64,
    )
    hist_fine = np.asarray(
        result_cg_fine["residual_history"]
        if isinstance(result_cg_fine, dict)
        else result_cg_fine,
        dtype=np.float64,
    )

    k_coarse = np.arange(hist_coarse.size)
    k_fine = np.arange(hist_fine.size)

    n_it_coarse = int(k_coarse[-1])
    n_it_fine = int(k_fine[-1])

    with plt.rc_context(rc_tufte_context()):
        fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=180)
        style_tufte_axes(ax, grid=True)

        # Curva 1 — Malha grossa
        ax.semilogy(
            k_coarse,
            hist_coarse,
            color=P["navy_deep"],
            linewidth=2.15,
            zorder=4,
            label=f"Malha grossa ({n_it_coarse} iterações)",
        )
        # Marcadores discretos de partida (k = 0) e convergência final
        ax.plot(
            [k_coarse[0], k_coarse[-1]],
            [hist_coarse[0], hist_coarse[-1]],
            linestyle="none",
            marker="o",
            markersize=5.6,
            markerfacecolor=P["navy_deep"],
            markeredgecolor=P["panel_bg"],
            markeredgewidth=1.0,
            zorder=6,
        )

        # Curva 2 — Malha fina
        ax.semilogy(
            k_fine,
            hist_fine,
            color=P["terracotta"],
            linewidth=2.15,
            zorder=5,
            label=f"Malha fina ({n_it_fine} iterações)",
        )
        ax.plot(
            [k_fine[0], k_fine[-1]],
            [hist_fine[0], hist_fine[-1]],
            linestyle="none",
            marker="s",
            markersize=5.4,
            markerfacecolor=P["terracotta"],
            markeredgecolor=P["panel_bg"],
            markeredgewidth=1.0,
            zorder=6,
        )

        # Grade secundária logarítmica sutil estilo monografia anos 80/90
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=12))
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(
            True,
            which="minor",
            axis="y",
            linestyle=":",
            linewidth=0.42,
            color=P["grid_line"],
            alpha=0.55,
            zorder=0,
        )

        # Linha vertical tracejada fina demarcando o término da malha grossa vs. fina
        ax.axvline(
            n_it_coarse,
            color=P["navy_deep"],
            linewidth=0.80,
            linestyle="--",
            alpha=0.38,
            zorder=2,
        )
        ax.axvline(
            n_it_fine,
            color=P["terracotta"],
            linewidth=0.80,
            linestyle="--",
            alpha=0.38,
            zorder=2,
        )

        # Anotações pontuais limpas nos pontos finais de convergência (100% fora das curvas!)
        ax.annotate(
            rf"$k = {n_it_coarse}$" + "\n" + rf"$\|\mathbf{{r}}\|_2 = {_fmt_sci_tex(hist_coarse[-1])}$",
            xy=(n_it_coarse, hist_coarse[-1]),
            xytext=(12, 8),
            textcoords="offset points",
            fontsize=8.6,
            fontweight="bold",
            color=P["navy_deep"],
            ha="left",
            va="bottom",
            arrowprops=dict(arrowstyle="-", color=P["navy_deep"], lw=0.75, shrinkA=0, shrinkB=3),
            bbox=dict(
                boxstyle="square,pad=0.20",
                facecolor=P["panel_bg"],
                edgecolor=P["navy_deep"],
                linewidth=0.65,
                alpha=0.95,
            ),
            zorder=7,
        )

        ax.annotate(
            rf"$k = {n_it_fine}$" + "\n" + rf"$\|\mathbf{{r}}\|_2 = {_fmt_sci_tex(hist_fine[-1])}$",
            xy=(n_it_fine, hist_fine[-1]),
            xytext=(-12, -14),
            textcoords="offset points",
            fontsize=8.6,
            fontweight="bold",
            color=P["terracotta"],
            ha="right",
            va="top",
            arrowprops=dict(arrowstyle="-", color=P["terracotta"], lw=0.75, shrinkA=0, shrinkB=3),
            bbox=dict(
                boxstyle="square,pad=0.20",
                facecolor=P["panel_bg"],
                edgecolor=P["terracotta"],
                linewidth=0.65,
                alpha=0.95,
            ),
            zorder=7,
        )

        # Margens confortáveis nos eixos para acomodar rótulos terminais com folga
        x_max_pad = max(n_it_coarse, n_it_fine) * 1.07
        ax.set_xlim(-max(1.0, 0.025 * x_max_pad), x_max_pad)

        y_min_all = min(float(np.min(hist_coarse)), float(np.min(hist_fine)))
        y_max_all = max(float(np.max(hist_coarse)), float(np.max(hist_fine)))
        ax.set_ylim(y_min_all * 0.30, y_max_all * 3.2)

        ax.set_xlabel(
            r"Iteração ($k$)",
            fontsize=10.4,
            color=P["ink_primary"],
            labelpad=6,
        )
        ax.set_ylabel(
            r"Norma do resíduo ($\|\mathbf{r}^{(k)}\|_2$)",
            fontsize=10.4,
            color=P["ink_primary"],
            labelpad=6,
        )
        ax.tick_params(axis="both", labelsize=9.3)

        set_crisp_title(
            ax,
            "Convergência do Gradiente Conjugado",
            loc="left",
            pad=10,
            fontsize=11.5,
        )
        ax.text(
            1.0,
            1.02,
            r"Sem precondicionamento ($M = I$)",
            transform=ax.transAxes,
            fontsize=9.2,
            fontstyle="italic",
            color=P["ink_muted"],
            ha="right",
            va="bottom",
        )

        leg = ax.legend(
            loc="upper right",
            frameon=True,
            fancybox=False,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            framealpha=0.96,
            fontsize=9.4,
            borderpad=0.50,
            handlelength=2.3,
        )
        leg.get_frame().set_linewidth(0.80)

        fig.tight_layout()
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
