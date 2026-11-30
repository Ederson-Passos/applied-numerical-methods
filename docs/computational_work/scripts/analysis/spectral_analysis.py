"""
Visualizações matriciais, espectrais e tabelas tipográficas estilo Edward Tufte
(monografias científicas dos anos 80 e 90) para a Etapa 4:
  - 4.1: Estrutura pentadiagonal explícita de A nas malhas grossa (800 × 800) e
         fina (7200 × 7200), uma imagem por matriz, salva automaticamente em
         `docs/computational_work/figures/results/matrices/`.
  - 4.2 & 4.3: Gráficos do espectro completo, densidades espectrais individuais,
         comparação normalizada e distribuição acumulada empírica (ECDF), uma
         imagem por gráfico, salva automaticamente em
         `docs/computational_work/figures/results/`.
  - 4.3: Tabelas tipográficas `booktabs` (quantis espectrais, caudas espectrais,
         ensaios do CG por semente e síntese estatística do CG), salvas
         automaticamente em `docs/computational_work/figures/results/tables/`.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator
import matplotlib.patheffects as pe

from .style import (
    PALETTE_RESULTS as P,
    rc_tufte_context,
    save_result_figure,
    set_crisp_title,
    style_tufte_axes,
)


def _fmt_pt(val, decimals=4):
    return f"{float(val):.{decimals}f}".replace(".", ",")


def _fmt_pt_tex(val, decimals=4):
    return f"{float(val):.{decimals}f}".replace(".", "{,}")


def _fmt_sci_tex(val, decimals=2):
    val = float(val)
    if val == 0.0:
        return r"0{,}00 \times 10^{0}"
    mant_str, exp_str = f"{val:.{decimals}e}".split("e")
    m_pt = mant_str.replace(".", "{,}")
    return rf"{m_pt} \times 10^{{{int(exp_str)}}}"


def _crisp_text(ax, x, y, s, color="#11161C", stroke=0.12, **kwargs):
    t = ax.text(x, y, s, color=color, **kwargs)
    if stroke > 0:
        t.set_path_effects([pe.withStroke(linewidth=stroke, foreground=color)])
    return t


def _infer_mesh_tag(N_or_grid, label=None):
    if isinstance(N_or_grid, dict):
        nx, ny = int(N_or_grid["Nx"]), int(N_or_grid["Ny"])
    else:
        n_val = int(N_or_grid)
        if n_val == 800:
            nx, ny = 40, 20
        elif n_val == 7200:
            nx, ny = 120, 60
        else:
            nx, ny = n_val, 1

    if (nx, ny) == (40, 20):
        lbl = label or "Malha grossa"
        return lbl, "coarse", nx, ny
    if (nx, ny) == (120, 60):
        lbl = label or "Malha fina"
        return lbl, "fine", nx, ny
    lbl = label or f"Malha {nx}×{ny}"
    return lbl, f"{nx}x{ny}", nx, ny


# ==============================================================================
# 1. VISUALIZAÇÃO DA MATRIZ EXPLÍCITA PENTADIAGONAL (UMA IMAGEM POR MATRIZ)
# ==============================================================================
def plot_pentadiagonal_matrix(
    A,
    grid,
    label=None,
    output_stem=None,
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Visualiza a matriz global explícita A (N × N) em três escalas coordenadas
    (princípio micro/macro de Edward Tufte, paleta semântica idêntica à Figura 14):
      (a) Esparsidade global N × N (evidenciando o corredor diagonal e >99% de zeros).
      (b) Bloco pentadiagonal (~2,25 Nx × 2,25 Nx) atravessando a transição
          planície-canal, separando visualmente as 5 diagonais (a_S, a_W, a_P, a_E, a_N).
      (c) Lupa celular (10 × 10 entradas) na quebra entre duas linhas da malha,
          resolvendo individualmente a_W (-1), a_P (0), a_E (+1) e o zero estrutural
          de desacoplamento entre borda leste e borda oeste.

    Salva automaticamente em `figures/results/matrices/`.
    """
    lbl, suffix, Nx, Ny = _infer_mesh_tag(grid, label)
    N = A.shape[0]
    assert A.shape == (N, N) and N == Nx * Ny

    if output_stem is None:
        output_stem = f"swe_pentadiagonal_matrix_{suffix}"

    rows_nz, cols_nz = np.nonzero(A)
    nnz = int(rows_nz.size)
    zero_pct = 100.0 * (1.0 - nnz / float(N * N))
    offsets = cols_nz - rows_nz

    mask_p = offsets == 0
    mask_ew = np.abs(offsets) == 1
    mask_ns = np.abs(offsets) == Nx

    # Linhas do canal central (h = 5,0 m) na ordenação lexicográfica row = j * Nx + i
    ch_rows = np.where(grid["channel_mask"][:, 0])[0]
    r_ch_start = int(ch_rows[0] * Nx)
    r_ch_end = int((ch_rows[-1] + 1) * Nx)

    # Janela do painel (b): ~2,25 blocos Nx centrada na entrada do canal r_ch_start
    win_size = int(round(2.25 * Nx))
    w0 = max(0, r_ch_start - Nx)
    w1 = min(N, w0 + win_size)
    w0 = w1 - win_size

    # Janela do painel (c): lupa 10 × 10 exatamente na quebra r_ch_start (fim da linha
    # rasa j_ch-1 em r_ch_start-1 -> início da linha aberta do canal j_ch em r_ch_start)
    m_half = 5
    m0 = r_ch_start - m_half
    m1 = r_ch_start + m_half

    col_p = "#0D3149"    # Diagonal principal a_P > 0
    col_ew = "#9E351E"   # Sub/super-diagonais imediatas a_W, a_E < 0
    col_ns = "#176063"   # Diagonais afastadas a_S (-Nx), a_N (+Nx) < 0

    with plt.rc_context(rc_tufte_context()):
        fig = plt.figure(figsize=(13.6, 5.55), dpi=180)
        gs = fig.add_gridspec(
            1,
            3,
            width_ratios=[1.05, 1.08, 1.02],
            wspace=0.22,
            left=0.055,
            right=0.982,
            top=0.805,
            bottom=0.135,
        )

        fig.suptitle(
            f"Estrutura Pentadiagonal da Matriz Explícita $A$ — {lbl} (${N}\\times {N}$, malha ${Nx}\\times {Ny}$)",
            x=0.055,
            y=0.955,
            ha="left",
            fontsize=12.6,
            fontweight="bold",
            color=P["ink_primary"],
        )
        nnz_fmt = f"{nnz:,}".replace(",", ".")
        tot_fmt = f"{N * N:,}".replace(",", ".")
        fig.text(
            0.055,
            0.898,
            f"5 diagonais ativas em $\\{{-{Nx},\\;-1,\\;0,\\;+1,\\;+{Nx}\\}}$   |   "
            f"$\\mathrm{{nnz}} = {nnz_fmt}$ de ${tot_fmt}$ entradas (${_fmt_pt(zero_pct, 2)}\\%$ de zeros)   |   "
            "$\\Vert A - A^T\\Vert_\\infty = 0$",
            ha="left",
            fontsize=9.3,
            color=P["ink_secondary"],
        )

        # ------------------------------------------------------------------
        # PAINEL (a): Matriz Global N × N
        # ------------------------------------------------------------------
        ax_g = fig.add_subplot(gs[0, 0])
        style_tufte_axes(ax_g, grid=False)
        ax_g.set_facecolor("#FCFBF7")

        # Faixa sutil marcando as linhas correspondentes ao canal profundo
        ax_g.axhspan(r_ch_start, r_ch_end, color=P["water_fill"], alpha=0.28, zorder=1)
        ax_g.axvspan(r_ch_start, r_ch_end, color=P["water_fill"], alpha=0.18, zorder=1)

        ms_g = 0.55 if N > 2000 else 1.15
        ax_g.plot(
            cols_nz[mask_ns],
            rows_nz[mask_ns],
            linestyle="none",
            marker="s",
            markersize=ms_g,
            color=col_ns,
            alpha=0.85,
            zorder=3,
        )
        ax_g.plot(
            cols_nz[mask_ew],
            rows_nz[mask_ew],
            linestyle="none",
            marker="s",
            markersize=ms_g,
            color=col_ew,
            alpha=0.85,
            zorder=4,
        )
        ax_g.plot(
            cols_nz[mask_p],
            rows_nz[mask_p],
            linestyle="none",
            marker="s",
            markersize=ms_g * 1.15,
            color=col_p,
            zorder=5,
        )

        # Moldura âmbar indicando a janela ampliada no painel (b)
        ax_g.add_patch(
            Rectangle(
                (w0, w0),
                win_size,
                win_size,
                facecolor="none",
                edgecolor=P["amber_acc"],
                linewidth=1.35,
                zorder=8,
            )
        )

        # Placa informativa no triângulo inferior-esquerdo 100% nulo
        diag_min = float(np.min(np.diag(A)))
        diag_max = float(np.max(np.diag(A)))
        info_txt = (
            f"Zeros exatos: ${_fmt_pt_tex(zero_pct, 2)}\\%$\n"
            f"Semibanda: $b = N_x = {Nx}$\n"
            f"$a_P \\in [{_fmt_pt_tex(diag_min, 2)},\\; {_fmt_pt_tex(diag_max, 2)}]$\n"
            f"Faixa azul: linhas do canal"
        )
        ax_g.text(
            0.05 * N,
            0.94 * N,
            info_txt,
            ha="left",
            va="bottom",
            fontsize=8.35,
            color=P["ink_secondary"],
            bbox=dict(
                boxstyle="square,pad=0.28",
                facecolor="#F6F2E9",
                edgecolor=P["grid_line"],
                linewidth=0.75,
            ),
            zorder=9,
        )

        ax_g.set_xlim(0, N)
        ax_g.set_ylim(N, 0)
        ax_g.set_aspect("equal")
        ticks_g = [0, N // 4, N // 2, (3 * N) // 4, N]
        ax_g.set_xticks(ticks_g)
        ax_g.set_yticks(ticks_g)
        ax_g.set_xlabel("Índice de coluna $q$", fontsize=9.6, color=P["ink_primary"])
        ax_g.set_ylabel("Índice de linha $p = j N_x + i$", fontsize=9.6, color=P["ink_primary"])
        set_crisp_title(ax_g, f"(a) Visão global esparsa (${N}\\times {N}$)", fontsize=10.2)

        # ------------------------------------------------------------------
        # PAINEL (b): Bloco Pentadiagonal (~2,25 Nx × 2,25 Nx) — 5 diagonais visíveis!
        # ------------------------------------------------------------------
        ax_b = fig.add_subplot(gs[0, 1])
        style_tufte_axes(ax_b, grid=False)
        ax_b.set_facecolor("#FCFBF7")

        # Faixa das linhas pertencentes ao canal profundo dentro da janela
        ch_w0 = max(w0, r_ch_start)
        ch_w1 = min(w1, r_ch_end)
        if ch_w1 > ch_w0:
            ax_b.axhspan(ch_w0, ch_w1, color=P["water_fill"], alpha=0.26, zorder=1)

        # Divisórias pontilhadas a cada bloco de tamanho Nx (linhas horizontais da malha 2D)
        first_blk = ((w0 // Nx) + 1) * Nx
        for blk in range(first_blk, w1, Nx):
            ax_b.axhline(blk, color=P["ink_muted"], lw=0.65, ls=":", alpha=0.60, zorder=2)
            ax_b.axvline(blk, color=P["ink_muted"], lw=0.65, ls=":", alpha=0.60, zorder=2)

        in_w = (rows_nz >= w0) & (rows_nz < w1) & (cols_nz >= w0) & (cols_nz < w1)
        rw = rows_nz[in_w]
        cw = cols_nz[in_w]
        off_w = cw - rw

        ms_b = 1.65 if Nx >= 100 else 3.3
        m_b_ns = np.abs(off_w) == Nx
        m_b_ew = np.abs(off_w) == 1
        m_b_p = off_w == 0

        ax_b.plot(cw[m_b_ns] + 0.5, rw[m_b_ns] + 0.5, "s", markersize=ms_b, color=col_ns, zorder=4, label=f"$a_S,\\,a_N < 0$ ($\\pm {Nx}$)")
        ax_b.plot(cw[m_b_ew] + 0.5, rw[m_b_ew] + 0.5, "s", markersize=ms_b, color=col_ew, zorder=5, label="$a_W,\\,a_E < 0$ ($\\pm 1$)")
        ax_b.plot(cw[m_b_p] + 0.5, rw[m_b_p] + 0.5, "s", markersize=ms_b * 1.1, color=col_p, zorder=6, label="$a_P > 0$ (diag. $0$)")

        # Moldura indicando a lupa 10 × 10 do painel (c)
        ax_b.add_patch(
            Rectangle(
                (m0, m0),
                m1 - m0,
                m1 - m0,
                facecolor="none",
                edgecolor=P["terracotta"],
                linewidth=1.35,
                zorder=9,
            )
        )

        # Rótulos diretos apontando para as 5 bandas pentadiagonais
        box_tag = dict(boxstyle="round,pad=0.18", facecolor="#FFFDF9", edgecolor=P["grid_line"], lw=0.65, alpha=0.94)

        # Rótulo a_N (+Nx, canto superior direito da banda)
        r_an = w0 + 0.24 * win_size
        c_an = r_an + Nx
        ax_b.annotate(
            f"$a_N$ ($+{Nx}$)",
            xy=(c_an, r_an),
            xytext=(w0 + 0.66 * win_size, w0 + 0.11 * win_size),
            fontsize=8.6,
            fontweight="bold",
            color=col_ns,
            bbox=box_tag,
            arrowprops=dict(arrowstyle="->", color=col_ns, lw=0.85),
            zorder=10,
        )

        # Rótulo a_S (-Nx, canto inferior esquerdo da banda)
        r_as = w0 + 0.76 * win_size
        c_as = r_as - Nx
        ax_b.annotate(
            f"$a_S$ ($-{Nx}$)",
            xy=(c_as, r_as),
            xytext=(w0 + 0.06 * win_size, w0 + 0.89 * win_size),
            fontsize=8.6,
            fontweight="bold",
            color=col_ns,
            bbox=box_tag,
            arrowprops=dict(arrowstyle="->", color=col_ns, lw=0.85),
            zorder=10,
        )

        # Rótulo tridiagonal central (a_W, a_P, a_E)
        r_tr = w0 + 0.72 * win_size
        ax_b.annotate(
            "Tridiagonal central\n$(a_W,\\,a_P,\\,a_E)$",
            xy=(r_tr + 2.0, r_tr),
            xytext=(w0 + 0.53 * win_size, w0 + 0.86 * win_size),
            fontsize=8.2,
            color=col_p,
            bbox=box_tag,
            arrowprops=dict(arrowstyle="->", color=col_p, lw=0.85),
            zorder=10,
        )

        ax_b.set_xlim(w0, w1)
        ax_b.set_ylim(w1, w0)
        ax_b.set_aspect("equal")
        ticks_b = [w0, r_ch_start, min(w1, r_ch_start + Nx), w1]
        ticks_b = sorted(list(set(ticks_b)))
        ax_b.set_xticks(ticks_b)
        ax_b.set_yticks(ticks_b)
        ax_b.set_xlabel("Coluna $q$ (transição planície $\\to$ canal)", fontsize=9.4, color=P["ink_primary"])
        set_crisp_title(
            ax_b,
            f"(b) As 5 bandas no recorte $[{w0},\\,{w1}]$",
            fontsize=10.2,
            color=P["amber_acc"],
        )

        # ------------------------------------------------------------------
        # PAINEL (c): Lupa Celular 10 × 10 na quebra entre linhas da malha
        # ------------------------------------------------------------------
        ax_c = fig.add_subplot(gs[0, 2])
        style_tufte_axes(ax_c, grid=False)
        ax_c.set_facecolor("#FCFBF7")

        sub_M = A[m0:m1, m0:m1]
        n_m = m1 - m0

        for rr in range(n_m):
            for cc in range(n_m):
                val = float(sub_M[rr, cc])
                g_r = m0 + rr
                g_c = m0 + cc
                if rr == cc:
                    # Destaca mais escuro as células já dentro do canal (g_r >= r_ch_start)
                    fc = "#0D3149" if g_r >= r_ch_start else "#2F668A"
                    tc = "#FFFDF9"
                    txt_cell = f"{val:.1f}".replace(".", ",") if val < 100 else f"{val:.0f}"
                elif abs(rr - cc) == 1 and abs(val) > 1e-14:
                    fc = "#C85A40" if g_r >= r_ch_start and g_c >= r_ch_start else "#E5A593"
                    tc = "#FFFDF9" if (g_r >= r_ch_start and g_c >= r_ch_start) else "#4A180D"
                    txt_cell = f"{val:.1f}".replace(".", ",") if abs(val) < 100 else f"{val:.0f}"
                elif abs(rr - cc) == 1 and abs(val) <= 1e-14:
                    # Quebra estrutural de bloco (parede leste da linha j-1 não acopla com oeste da linha j!)
                    fc = "#FBF0DC"
                    tc = P["amber_acc"]
                    txt_cell = "0"
                else:
                    fc = "#FCFBF7"
                    tc = "#C4BCB0"
                    txt_cell = "·"

                ax_c.add_patch(
                    Rectangle(
                        (cc, rr),
                        1.0,
                        1.0,
                        facecolor=fc,
                        edgecolor="#D8D0C4",
                        linewidth=0.65,
                        zorder=3,
                    )
                )
                ax_c.text(
                    cc + 0.5,
                    rr + 0.5,
                    txt_cell,
                    ha="center",
                    va="center",
                    fontsize=7.3 if txt_cell not in ("0", "·") else 8.3,
                    fontweight="bold" if (rr == cc or txt_cell == "0") else "normal",
                    color=tc,
                    zorder=5,
                )

        # Divisória exata da mudança de linha da malha 2D (r_ch_start)
        brk = r_ch_start - m0
        ax_c.axhline(brk, color=P["ink_primary"], lw=1.25, ls="--", zorder=7)
        ax_c.axvline(brk, color=P["ink_primary"], lw=1.25, ls="--", zorder=7)

        ax_c.annotate(
            "Quebra de bloco ($a_E = a_W = 0$):\nfim da linha rasa $\\to$ início do canal",
            xy=(brk + 0.5, brk - 0.5),
            xytext=(0.35, n_m - 1.35),
            fontsize=7.95,
            color=P["amber_acc"],
            bbox=box_tag,
            arrowprops=dict(arrowstyle="->", color=P["amber_acc"], lw=0.85, connectionstyle="arc3,rad=-0.15"),
            zorder=9,
        )
        ax_c.text(
            n_m - 0.35,
            1.15,
            "$a_P > 0$ (azul)\n$a_W, a_E < 0$ (terracota)\n(+ $a_S, a_N$ em $\\pm N_x$)",
            ha="right",
            va="top",
            fontsize=7.85,
            color=P["ink_secondary"],
            bbox=box_tag,
            zorder=9,
        )

        ax_c.set_xlim(0, n_m)
        ax_c.set_ylim(n_m, 0)
        ax_c.set_aspect("equal")
        tick_pos_c = [0, brk, n_m]
        tick_lbl_c = [str(m0), str(r_ch_start), str(m1)]
        ax_c.set_xticks(tick_pos_c)
        ax_c.set_xticklabels(tick_lbl_c)
        ax_c.set_yticks(tick_pos_c)
        ax_c.set_yticklabels(tick_lbl_c)
        ax_c.set_xlabel("Entradas individuais $(p,\\,q)$", fontsize=9.4, color=P["ink_primary"])
        set_crisp_title(
            ax_c,
            f"(c) Lupa celular $[{m0}:{m1}]$ ($a_W,\\,a_P,\\,a_E$)",
            fontsize=10.2,
            color=P["terracotta"],
        )

        saved = save_result_figure(
            fig,
            output_stem=output_stem,
            save_formats=save_formats,
            dpi=300,
            subdir="matrices",
        )
        if show:
            plt.show()
        plt.close(fig)
        return saved


# ==============================================================================
# 2. GRÁFICOS DO ESPECTRO COMPLETO (UMA IMAGEM POR MALHA)
# ==============================================================================
def plot_full_spectrum(
    eigenvalues,
    grid=None,
    label=None,
    output_stem=None,
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Plota a curva ordenada do espectro completo lambda_1 <= ... <= lambda_N no
    estilo Edward Tufte (anos 80/90), destacando lambda_min, lambda_max, kappa_2(A)
    e o percentil P90 que delimita os 10% superiores da cauda espectral.
    """
    ev = np.sort(np.asarray(eigenvalues, dtype=np.float64))
    N = ev.size
    lbl, suffix, Nx, Ny = _infer_mesh_tag(grid if grid is not None else N, label)

    if output_stem is None:
        output_stem = f"swe_full_spectrum_{suffix}"

    idx = np.arange(1, N + 1)
    lmin = float(ev[0])
    lmax = float(ev[-1])
    cond = lmax / lmin
    k90 = int(round(0.90 * N))
    ev_p90 = float(ev[k90 - 1])

    with plt.rc_context(rc_tufte_context()):
        fig, ax = plt.subplots(figsize=(10.2, 5.0), dpi=180)
        style_tufte_axes(ax, grid=True)

        # Preenchimento hidrográfico sutil sob o espectro + curva principal
        ax.fill_between(idx[:k90], 0.0, ev[:k90], color=P["water_fill"], alpha=0.34, zorder=2)
        ax.fill_between(idx[k90 - 1:], 0.0, ev[k90 - 1:], color=P["ebb_fill"], alpha=0.42, zorder=2)

        ax.plot(
            idx[:k90],
            ev[:k90],
            color=P["navy_deep"],
            linewidth=2.15,
            zorder=4,
            label=f"Faixa inferior do espectro ($90\\%$, $\\lambda \\leq P_{{90}} = {_fmt_pt_tex(ev_p90, 2)}$)",
        )
        ax.plot(
            idx[k90 - 1:],
            ev[k90 - 1:],
            color=P["terracotta"],
            linewidth=2.30,
            zorder=5,
            label=f"Cauda espectral superior ($10\\%$, até $\\lambda_{{\\max}} = {_fmt_pt_tex(lmax, 2)}$)",
        )

        # Marcadores nos extremos espectrais e em P90
        ax.plot(1, lmin, "o", markersize=5.8, color=P["teal_mid"], zorder=7)
        ax.plot(k90, ev_p90, "D", markersize=5.2, color=P["amber_acc"], zorder=7)
        ax.plot(N, lmax, "s", markersize=5.8, color=P["terracotta"], zorder=7)

        # Guia vertical em P90 (k = 0,90 N) e cota inferior de Gershgorin lambda = 1
        ax.axvline(k90, color=P["amber_acc"], lw=0.95, ls="--", alpha=0.75, zorder=3)
        ax.axhline(1.0, color=P["teal_mid"], lw=0.85, ls="-.", alpha=0.65, zorder=3)

        box_clean = dict(
            boxstyle="square,pad=0.25",
            facecolor=P["panel_bg"],
            edgecolor=P["ink_secondary"],
            linewidth=0.70,
            alpha=0.96,
        )

        # Quadro síntese espectral em espaço livre no centro-esquerda
        summary_str = (
            rf"$\lambda_{{\min}} = {_fmt_pt_tex(lmin, 6)}$" + "\n"
            rf"$\lambda_{{\max}} = {_fmt_pt_tex(lmax, 4)}$" + "\n"
            rf"$\kappa_2(A) = \lambda_{{\max}}/\lambda_{{\min}} = {_fmt_pt_tex(cond, 2)}$"
        )
        ax.text(
            0.04,
            0.66,
            summary_str,
            transform=ax.transAxes,
            fontsize=9.4,
            color=P["ink_primary"],
            va="top",
            ha="left",
            bbox=box_clean,
            zorder=8,
        )

        ax.annotate(
            f"$P_{{90}}$ ($k = {k90}$): $\\lambda = {_fmt_pt_tex(ev_p90, 2)}$",
            xy=(k90, ev_p90),
            xytext=(0.56 * N, 0.36 * lmax),
            fontsize=8.8,
            color=P["amber_acc"],
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.20", facecolor=P["panel_bg"], edgecolor=P["grid_line"], lw=0.65),
            arrowprops=dict(arrowstyle="->", color=P["amber_acc"], lw=0.9, connectionstyle="arc3,rad=0.12"),
            zorder=8,
        )

        ax.set_xlim(-0.015 * N, 1.025 * N)
        ax.set_ylim(0.0, lmax * 1.10)
        ax.set_xlabel("Índice ordenado do autovalor $k$", fontsize=10.2, color=P["ink_primary"], labelpad=6)
        ax.set_ylabel("Autovalor $\\lambda_k(A)$", fontsize=10.2, color=P["ink_primary"], labelpad=6)
        set_crisp_title(
            ax,
            f"Espectro completo — {lbl.lower()} (${Nx}\\times {Ny}$, $N = {N}$ incógnitas)",
            fontsize=11.4,
            pad=9,
        )

        leg = ax.legend(
            loc="upper left",
            frameon=True,
            fancybox=False,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            fontsize=8.9,
        )
        leg.get_frame().set_linewidth(0.75)

        fig.subplots_adjust(left=0.09, right=0.975, top=0.89, bottom=0.13)
        saved = save_result_figure(fig, output_stem=output_stem, save_formats=save_formats, dpi=300)
        if show:
            plt.show()
        plt.close(fig)
        return saved


# ==============================================================================
# 3. HISTOGRAMAS DE DENSIDADE ESPECTRAL (UMA IMAGEM POR GRÁFICO)
# ==============================================================================
def plot_spectral_density(
    eigenvalues,
    grid=None,
    label=None,
    bins=50,
    output_stem=None,
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Plota o histograma de densidade espectral (bins=50, density=True) para uma
    malha individual em tela cheia, acrescentando uma lente inset de Edward Tufte
    para revelar a cauda espectral superior acima de P90 (que fica comprimida
    próxima de zero na escala vertical linear).
    """
    ev = np.asarray(eigenvalues, dtype=np.float64)
    N = ev.size
    lbl, suffix, Nx, Ny = _infer_mesh_tag(grid if grid is not None else N, label)

    if output_stem is None:
        output_stem = f"swe_spectral_density_{suffix}"

    p50 = float(np.percentile(ev, 50))
    p90 = float(np.percentile(ev, 90))
    lmax = float(np.max(ev))

    bar_fill = "#B8D6E8" if suffix == "coarse" else "#DFC2B8"
    bar_edge = P["navy_deep"] if suffix == "coarse" else P["terracotta"]

    with plt.rc_context(rc_tufte_context()):
        fig, ax = plt.subplots(figsize=(10.2, 4.95), dpi=180)
        style_tufte_axes(ax, grid=True)

        counts, bin_edges, _ = ax.hist(
            ev,
            bins=bins,
            density=True,
            facecolor=bar_fill,
            edgecolor=bar_edge,
            linewidth=0.65,
            alpha=0.92,
            zorder=3,
            label=f"Densidade empírica ({bins} intervalos, $N = {N}$)",
        )

        ax.axvline(p50, color=P["teal_mid"], lw=1.2, ls="--", zorder=5, label=f"Mediana $P_{{50}} = {_fmt_pt_tex(p50, 2)}$")
        ax.axvline(p90, color=P["amber_acc"], lw=1.2, ls="-.", zorder=5, label=f"Percentil $P_{{90}} = {_fmt_pt_tex(p90, 2)}$")

        # Lente de zoom Tufte para a cauda superior (lambda >= P90) no espaço vazio à direita
        ax_ins = ax.inset_axes([0.42, 0.28, 0.54, 0.42])
        style_tufte_axes(ax_ins, grid=True)
        tail_mask = bin_edges[:-1] >= p90 * 0.92
        if np.any(tail_mask):
            widths = np.diff(bin_edges)[tail_mask]
            ax_ins.bar(
                bin_edges[:-1][tail_mask],
                counts[tail_mask],
                width=widths,
                align="edge",
                facecolor=bar_fill,
                edgecolor=bar_edge,
                linewidth=0.65,
                zorder=3,
            )
            ax_ins.set_xlim(p90 * 0.90, lmax * 1.02)
            max_tail_d = float(np.max(counts[tail_mask])) if np.max(counts[tail_mask]) > 0 else 1e-3
            ax_ins.set_ylim(0.0, max_tail_d * 1.25)
        ax_ins.tick_params(labelsize=7.8)
        set_crisp_title(
            ax_ins,
            f"Detalhe da cauda superior ($\\lambda \\geq P_{{90}} = {_fmt_pt_tex(p90, 1)}$)",
            fontsize=8.6,
            pad=4,
            color=bar_edge,
        )

        ax.set_xlim(0.0, lmax * 1.03)
        ax.set_xlabel("Autovalor $\\lambda$", fontsize=10.2, color=P["ink_primary"], labelpad=6)
        ax.set_ylabel("Densidade espectral", fontsize=10.2, color=P["ink_primary"], labelpad=6)
        set_crisp_title(
            ax,
            f"Distribuição espectral — {lbl.lower()} (${Nx}\\times {Ny}$)",
            fontsize=11.4,
            pad=9,
            color=bar_edge,
        )

        leg = ax.legend(
            loc="upper right",
            frameon=True,
            fancybox=False,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            fontsize=8.6,
        )
        leg.get_frame().set_linewidth(0.75)

        fig.subplots_adjust(left=0.095, right=0.975, top=0.89, bottom=0.13)
        saved = save_result_figure(fig, output_stem=output_stem, save_formats=save_formats, dpi=300)
        if show:
            plt.show()
        plt.close(fig)
        return saved


# ==============================================================================
# 4. COMPARAÇÃO DAS DISTRIBUIÇÕES ESPECTRAIS NORMALIZADAS (lambda / lambda_max)
# ==============================================================================
def plot_normalized_spectral_density(
    mu_coarse,
    mu_fine,
    bins=None,
    output_stem="swe_spectral_density_normalized",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Compara os histogramas normalizados mu = lambda / lambda_max nas duas malhas
    sobre os mesmos bins em [0, 1], utilizando degraus vetoriais sobrepostos sem
    opacidade turva e lente de ampliação para a cauda [0,18, 1,00].
    """
    mc = np.asarray(mu_coarse, dtype=np.float64)
    mf = np.asarray(mu_fine, dtype=np.float64)
    if bins is None:
        bins = np.linspace(0.0, 1.0, 51)

    with plt.rc_context(rc_tufte_context()):
        fig, ax = plt.subplots(figsize=(10.4, 5.05), dpi=180)
        style_tufte_axes(ax, grid=True)

        c_vals, edges, _ = ax.hist(
            mc,
            bins=bins,
            density=True,
            histtype="stepfilled",
            facecolor="#B8D6E8",
            edgecolor=P["navy_deep"],
            linewidth=1.35,
            alpha=0.62,
            label="Malha grossa ($40\\times 20$)",
            zorder=3,
        )
        f_vals, _, _ = ax.hist(
            mf,
            bins=bins,
            density=True,
            histtype="stepfilled",
            facecolor="#E8C7BC",
            edgecolor=P["terracotta"],
            linewidth=1.45,
            alpha=0.52,
            label="Malha fina ($120\\times 60$)",
            zorder=4,
        )
        # Reforça contorno em degrau nítido de ambas as curvas
        ax.hist(mc, bins=bins, density=True, histtype="step", edgecolor=P["navy_deep"], linewidth=1.45, zorder=5)
        ax.hist(mf, bins=bins, density=True, histtype="step", edgecolor=P["terracotta"], linewidth=1.45, linestyle="--", zorder=6)

        # Lente de zoom para a cauda normalizada [0.18, 1.00]
        ax_ins = ax.inset_axes([0.36, 0.30, 0.60, 0.45])
        style_tufte_axes(ax_ins, grid=True)
        t_mask = edges[:-1] >= 0.18
        if np.any(t_mask):
            sub_edges = np.append(edges[:-1][t_mask], edges[-1])
            ax_ins.stairs(c_vals[t_mask], sub_edges, fill=True, facecolor="#B8D6E8", alpha=0.55, zorder=3)
            ax_ins.stairs(c_vals[t_mask], sub_edges, edgecolor=P["navy_deep"], linewidth=1.35, zorder=5)
            ax_ins.stairs(f_vals[t_mask], sub_edges, fill=True, facecolor="#E8C7BC", alpha=0.45, zorder=4)
            ax_ins.stairs(f_vals[t_mask], sub_edges, edgecolor=P["terracotta"], linewidth=1.35, linestyle="--", zorder=6)
            ymax_t = max(float(np.max(c_vals[t_mask])), float(np.max(f_vals[t_mask])))
            ax_ins.set_xlim(0.18, 1.0)
            ax_ins.set_ylim(0.0, ymax_t * 1.28)
        ax_ins.tick_params(labelsize=7.9)
        set_crisp_title(
            ax_ins,
            "Ampliação da cauda espectral normalizada ($\\lambda/\\lambda_{\\max} \\in [0{,}18,\\,1{,}00]$)",
            fontsize=8.6,
            pad=4,
        )

        ax.set_xlim(-0.01, 1.01)
        ax.set_xlabel(r"Autovalor normalizado $\lambda / \lambda_{\max}$", fontsize=10.2, color=P["ink_primary"], labelpad=6)
        ax.set_ylabel("Densidade", fontsize=10.2, color=P["ink_primary"], labelpad=6)
        set_crisp_title(
            ax,
            "Comparação das distribuições espectrais normalizadas",
            fontsize=11.4,
            pad=9,
        )

        leg = ax.legend(
            loc="upper right",
            frameon=True,
            fancybox=False,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            fontsize=9.1,
        )
        leg.get_frame().set_linewidth(0.75)

        fig.subplots_adjust(left=0.09, right=0.975, top=0.89, bottom=0.13)
        saved = save_result_figure(fig, output_stem=output_stem, save_formats=save_formats, dpi=300)
        if show:
            plt.show()
        plt.close(fig)
        return saved


# ==============================================================================
# 5. DISTRIBUIÇÃO ACUMULADA EMPÍRICA DOS AUTOVALORES (ECDF)
# ==============================================================================
def plot_spectral_ecdf(
    mu_coarse,
    cdf_coarse=None,
    mu_fine=None,
    cdf_fine=None,
    output_stem="swe_spectral_ecdf",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Plota as funções de distribuição acumulada empírica (ECDF) de lambda / lambda_max
    nas malhas grossa e fina, destacando a concentração de 90% dos autovalores
    abaixo de 0,173 (grossa) e 0,126 (fina) e os limiares de cauda 0,50, 0,75 e 0,90.
    """
    mc = np.sort(np.asarray(mu_coarse, dtype=np.float64))
    if mu_fine is None and cdf_coarse is not None:
        # Caso chamado como plot_spectral_ecdf(mu_coarse, mu_fine)
        mf = np.sort(np.asarray(cdf_coarse, dtype=np.float64))
        cc = np.arange(1, mc.size + 1) / mc.size
        cf = np.arange(1, mf.size + 1) / mf.size
    else:
        mf = np.sort(np.asarray(mu_fine, dtype=np.float64))
        cc = np.asarray(cdf_coarse, dtype=np.float64) if cdf_coarse is not None else np.arange(1, mc.size + 1) / mc.size
        cf = np.asarray(cdf_fine, dtype=np.float64) if cdf_fine is not None else np.arange(1, mf.size + 1) / mf.size

    p90_c = float(np.percentile(mc, 90))
    p90_f = float(np.percentile(mf, 90))

    with plt.rc_context(rc_tufte_context()):
        fig, ax = plt.subplots(figsize=(10.4, 5.05), dpi=180)
        style_tufte_axes(ax, grid=True)

        # Guias sutis nos quantis P50 e P90 e nos limiares de cauda 0.50, 0.75, 0.90
        ax.axhline(0.90, color=P["amber_acc"], lw=0.90, ls=":", alpha=0.80, zorder=2)
        ax.axhline(0.50, color=P["teal_mid"], lw=0.80, ls=":", alpha=0.65, zorder=2)
        for alpha_th in (0.50, 0.75, 0.90):
            ax.axvline(alpha_th, color=P["ink_muted"], lw=0.75, ls="--", alpha=0.45, zorder=2)
            ax.text(
                alpha_th,
                0.04,
                f"$\\alpha = {_fmt_pt_tex(alpha_th, 2)}$",
                rotation=90,
                ha="right",
                va="bottom",
                fontsize=8.0,
                color=P["ink_muted"],
            )

        ax.plot(
            mc,
            cc,
            color=P["navy_deep"],
            linewidth=2.25,
            label="Malha grossa ($40\\times 20$)",
            zorder=5,
        )
        ax.plot(
            mf,
            cf,
            color=P["terracotta"],
            linewidth=2.25,
            linestyle="--",
            label="Malha fina ($120\\times 60$)",
            zorder=6,
        )

        ax.plot([p90_c, p90_f], [0.90, 0.90], "o", markersize=5.5, color=P["amber_acc"], zorder=8)

        ax.annotate(
            f"$90\\%$ do espectro ($P_{{90}}$) concentrado em:\n"
            f"$\\bullet$ Fina: $\\lambda/\\lambda_{{\\max}} \\leq {_fmt_pt_tex(p90_f, 3)}$\n"
            f"$\\bullet$ Grossa: $\\lambda/\\lambda_{{\\max}} \\leq {_fmt_pt_tex(p90_c, 3)}$",
            xy=(p90_c, 0.90),
            xytext=(0.31, 0.66),
            fontsize=8.8,
            color=P["ink_primary"],
            bbox=dict(
                boxstyle="square,pad=0.26",
                facecolor=P["panel_bg"],
                edgecolor=P["amber_acc"],
                linewidth=0.75,
                alpha=0.96,
            ),
            arrowprops=dict(arrowstyle="->", color=P["amber_acc"], lw=0.95, connectionstyle="arc3,rad=-0.12"),
            zorder=9,
        )

        ax.set_xlim(-0.015, 1.015)
        ax.set_ylim(-0.02, 1.04)
        ax.set_xlabel(r"Autovalor normalizado $\lambda / \lambda_{\max}$", fontsize=10.2, color=P["ink_primary"], labelpad=6)
        ax.set_ylabel("Proporção acumulada $F(\\lambda / \\lambda_{\\max})$", fontsize=10.2, color=P["ink_primary"], labelpad=6)
        set_crisp_title(
            ax,
            "Distribuição acumulada empírica dos autovalores (ECDF)",
            fontsize=11.4,
            pad=9,
        )

        leg = ax.legend(
            loc="lower right",
            bbox_to_anchor=(0.985, 0.22),
            frameon=True,
            fancybox=False,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            fontsize=9.2,
        )
        leg.get_frame().set_linewidth(0.75)

        fig.subplots_adjust(left=0.09, right=0.975, top=0.89, bottom=0.13)
        saved = save_result_figure(fig, output_stem=output_stem, save_formats=save_formats, dpi=300)
        if show:
            plt.show()
        plt.close(fig)
        return saved


# ==============================================================================
# 6. MOTOR GENÉRICO DE TABELAS TIPOGRÁFICAS BOOKTABS (EDWARD TUFTE / ANOS 80-90)
# ==============================================================================
def _render_booktabs_table(
    title,
    subtitle,
    headers,
    rows,
    col_x,
    col_aligns,
    output_stem,
    highlight_rows=(),
    group_dividers=(),
    footer_note=None,
    fig_width=10.8,
    row_h=0.42,
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Renderiza uma tabela científica em estilo LaTeX `booktabs` sobre papel marfim,
    sem grades verticais, com tipografia Latin Modern Roman nítida, salvando
    automaticamente em `figures/results/tables/`.
    """
    n_rows = len(rows)
    header_h = 0.56
    title_h = 0.88
    footer_h = 0.48 if footer_note else 0.20
    fig_height = title_h + header_h + n_rows * row_h + footer_h + 0.18

    with plt.rc_context(rc_tufte_context()):
        fig = plt.figure(figsize=(fig_width, fig_height), dpi=180)
        fig.patch.set_facecolor(P["bg_canvas"])
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, fig_width)
        ax.set_ylim(0.0, fig_height)
        ax.axis("off")

        x_left = 0.34
        x_right = fig_width - 0.34

        y_cursor = fig_height - 0.34
        _crisp_text(
            ax,
            x_left,
            y_cursor,
            title,
            color=P["navy_deep"],
            fontsize=11.8,
            fontweight="bold",
            ha="left",
            va="center",
        )
        if subtitle:
            y_cursor -= 0.31
            _crisp_text(
                ax,
                x_left,
                y_cursor,
                subtitle,
                color=P["ink_secondary"],
                stroke=0.06,
                fontsize=9.1,
                ha="left",
                va="center",
            )

        y_top_rule = fig_height - title_h
        ax.plot([x_left, x_right], [y_top_rule, y_top_rule], color="#1E3246", lw=1.45)

        ax.add_patch(
            Rectangle(
                (x_left, y_top_rule - header_h),
                x_right - x_left,
                header_h,
                facecolor="#F3EFE6",
                edgecolor="none",
                zorder=1,
            )
        )

        yc_hdr = y_top_rule - 0.5 * header_h
        for h_txt, x_pos, aln in zip(headers, col_x, col_aligns):
            _crisp_text(
                ax,
                x_pos,
                yc_hdr,
                h_txt,
                color=P["ink_primary"],
                fontsize=9.7,
                fontweight="bold",
                ha=aln,
                va="center",
                zorder=4,
            )

        y_mid_rule = y_top_rule - header_h
        ax.plot([x_left, x_right], [y_mid_rule, y_mid_rule], color="#1E3246", lw=0.95)

        for r_idx, row_vals in enumerate(rows):
            y_row_top = y_mid_rule - r_idx * row_h
            yc = y_row_top - 0.5 * row_h

            if r_idx in group_dividers:
                ax.plot([x_left, x_right], [y_row_top, y_row_top], color="#CFC5B7", lw=0.75, zorder=3)

            is_hi = r_idx in highlight_rows
            if is_hi:
                ax.add_patch(
                    Rectangle(
                        (x_left, y_row_top - row_h + 0.025),
                        x_right - x_left,
                        row_h - 0.05,
                        facecolor="#EBF3F9",
                        edgecolor="#A6C4DA",
                        linewidth=0.70,
                        zorder=2,
                    )
                )
            elif r_idx % 2 == 1:
                ax.add_patch(
                    Rectangle(
                        (x_left, y_row_top - row_h),
                        x_right - x_left,
                        row_h,
                        facecolor="#F7F4EC",
                        edgecolor="none",
                        zorder=1,
                    )
                )

            for c_idx, (cell_str, x_pos, aln) in enumerate(zip(row_vals, col_x, col_aligns)):
                _crisp_text(
                    ax,
                    x_pos,
                    yc,
                    cell_str,
                    color=P["navy_deep"] if is_hi else (P["ink_primary"] if c_idx == 0 else P["ink_secondary"]),
                    fontsize=9.65 if is_hi else 9.45,
                    fontweight="bold" if is_hi else "normal",
                    stroke=0.13 if is_hi else 0.07,
                    ha=aln,
                    va="center",
                    zorder=5,
                )

        y_bot_rule = y_mid_rule - n_rows * row_h
        ax.plot([x_left, x_right], [y_bot_rule, y_bot_rule], color="#1E3246", lw=1.45)

        if footer_note:
            _crisp_text(
                ax,
                x_left,
                y_bot_rule - 0.25,
                footer_note,
                color=P["ink_muted"],
                stroke=0.05,
                fontsize=8.6,
                ha="left",
                va="center",
            )

        saved = save_result_figure(
            fig,
            output_stem=output_stem,
            save_formats=save_formats,
            dpi=300,
            subdir="tables",
        )
        if show:
            plt.show()
        plt.close(fig)
        return saved


def plot_spectral_quantiles_table(
    df_quantiles,
    output_stem="swe_table_spectral_quantiles",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """Renderiza `df_spectral_quantiles` como tabela `booktabs` e salva em `results/tables/`."""
    headers = [
        "Percentil",
        "Malha grossa ($\\lambda$)",
        "Malha fina ($\\lambda$)",
        "Grossa norm. ($\\lambda / \\lambda_{\\max}$)",
        "Fina norm. ($\\lambda / \\lambda_{\\max}$)",
    ]
    rows = []
    hi_rows = []
    for idx, r in df_quantiles.iterrows():
        p_lbl = str(r["Percentil"])
        if p_lbl in ("P0", "P50", "P90", "P100"):
            hi_rows.append(idx)
        tag_map = {
            "P0": "P0 (mínimo)",
            "P50": "P50 (mediana)",
            "P90": "P90",
            "P100": "P100 (máximo)",
        }
        rows.append([
            tag_map.get(p_lbl, p_lbl),
            _fmt_pt(r["Grossa"], 4),
            _fmt_pt(r["Fina"], 4),
            _fmt_pt(r["Grossa_normalizada"], 6),
            _fmt_pt(r["Fina_normalizada"], 6),
        ])

    return _render_booktabs_table(
        title="Quantis da Distribuição Espectral de $A$ — Escala Absoluta e Normalizada",
        subtitle="Comparação entre malha grossa ($N = 800$) e malha fina ($N = 7200$); linhas destacadas indicam extremos, mediana e percentil $P_{90}$",
        headers=headers,
        rows=rows,
        col_x=[0.52, 3.85, 5.85, 8.20, 10.55],
        col_aligns=["left", "right", "right", "right", "right"],
        output_stem=output_stem,
        highlight_rows=tuple(hi_rows),
        group_dividers=(5, 8),
        footer_note="Hipótese: por serem propriedades globais de $A$, o salto entre $P_{90}$ e $P_{95}$ sugere influência do contraste batimétrico global (a investigar na análise de sensibilidade).",
        fig_width=11.0,
        row_h=0.40,
        save_formats=save_formats,
        show=show,
    )


def plot_spectral_tails_table(
    df_tails,
    n_coarse=800,
    n_fine=7200,
    output_stem="swe_table_spectral_tails",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """Renderiza `df_spectral_tails` como tabela `booktabs` e salva em `results/tables/`."""
    headers = [
        "Limiar ($\\alpha$)",
        "Condição espectral",
        f"Contagem grossa ($N={n_coarse}$)",
        "Fração grossa ($\\%$)",
        f"Contagem fina ($N={n_fine}$)",
        "Fração fina ($\\%$)",
    ]
    rows = []
    for _, r in df_tails.iterrows():
        alpha_v = float(r["Limite relativo"])
        rows.append([
            _fmt_pt(alpha_v, 2),
            rf"$\lambda \geq {_fmt_pt_tex(alpha_v, 2)}\,\lambda_{{\max}}$",
            f"{int(r['Contagem grossa'])}",
            f"{_fmt_pt(r['Percentual grosso (%)'], 3)}%",
            f"{int(r['Contagem fina'])}",
            f"{_fmt_pt(r['Percentual fino (%)'], 3)}%",
        ])

    return _render_booktabs_table(
        title="Concentração na Cauda Espectral Superior ($\\lambda \\geq \\alpha\\,\\lambda_{\\max}$)",
        subtitle="Quantidade e percentual de autovalores situados no topo do intervalo espectral nas duas resoluções",
        headers=headers,
        rows=rows,
        col_x=[0.48, 2.25, 6.28, 7.98, 10.12, 11.62],
        col_aligns=["left", "left", "right", "right", "right", "right"],
        output_stem=output_stem,
        highlight_rows=(2,),
        footer_note="A fração de autovalores acima de $0{,}90\\,\\lambda_{\\max}$ reduz-se de $1{,}375\\%$ na malha grossa para $0{,}681\\%$ na malha fina.",
        fig_width=12.1,
        row_h=0.44,
        save_formats=save_formats,
        show=show,
    )


def plot_cg_spectral_trials_table(
    df_trials,
    output_stem="swe_table_cg_spectral_trials",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """Renderiza `df_cg_spectral` como tabela `booktabs` e salva em `results/tables/`."""
    headers = [
        "Malha",
        "Semente aleatória",
        "Iterações do CG",
        "Resíduo relativo ($\\Vert r\\Vert_2 / \\Vert b\\Vert_2$)",
        "Erro relativo ($\\Vert x - x_{\\mathrm{exata}}\\Vert_2 / \\Vert x_{\\mathrm{exata}}\\Vert_2$)",
    ]
    rows = []
    dividers = []
    prev_mesh = None
    for idx, r in df_trials.iterrows():
        m_name = str(r["Malha"])
        if prev_mesh is not None and m_name != prev_mesh:
            dividers.append(idx)
        prev_mesh = m_name
        rows.append([
            f"Malha {m_name.lower()}",
            f"{int(r['Semente'])}",
            f"{int(r['Iterações'])}",
            f"${_fmt_sci_tex(r['Resíduo relativo'], 3)}$",
            f"${_fmt_sci_tex(r['Erro relativo'], 3)}$",
        ])

    return _render_booktabs_table(
        title="Desempenho do Gradiente Conjugado sob Diferentes Sementes Manufaturadas",
        subtitle="Mesmo operador pentadiagonal $A$ analisado espectralmente (sem precondicionamento, $\\mathrm{tol} = 10^{-10}$)",
        headers=headers,
        rows=rows,
        col_x=[0.52, 2.85, 4.75, 7.65, 10.95],
        col_aligns=["left", "right", "right", "right", "right"],
        output_stem=output_stem,
        group_dividers=tuple(dividers),
        footer_note="Nos três ensaios avaliados por malha, observa-se pequena variação no número de iterações frente à mudança da semente aleatória.",
        fig_width=11.4,
        row_h=0.43,
        save_formats=save_formats,
        show=show,
    )


def plot_cg_spectral_summary_table(
    df_summary,
    condition_coarse=None,
    condition_fine=None,
    output_stem="swe_table_cg_spectral_summary",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """Renderiza `df_cg_spectral_summary` como tabela `booktabs` e salva em `results/tables/`."""
    # Ordena Grossa primeiro, Fina depois para leitura progressiva natural
    df_ord = df_summary.copy()
    order_map = {"Grossa": 0, "Fina": 1}
    df_ord["_ord"] = df_ord["Malha"].map(lambda x: order_map.get(str(x), 9))
    df_ord = df_ord.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

    has_cond = (condition_coarse is not None) and (condition_fine is not None)
    headers = ["Malha"]
    if has_cond:
        headers.append("$\\kappa_2(A)$")
    headers.extend([
        "Iterações (média $\\pm$ DP)",
        "Mín. – Máx.",
        "Resíduo relativo médio",
        "Erro relativo médio",
    ])

    rows = []
    for _, r in df_ord.iterrows():
        m_str = str(r["Malha"])
        mean_it = float(r["Iterações_média"])
        std_it = float(r["Iterações_desvio"])
        min_it = int(r["Iterações_mínimo"])
        max_it = int(r["Iterações_máximo"])
        row_item = [f"Malha {m_str.lower()}"]
        if has_cond:
            c_val = condition_coarse if "gross" in m_str.lower() else condition_fine
            row_item.append(_fmt_pt(c_val, 2))
        row_item.extend([
            f"{_fmt_pt(mean_it, 2)} ± {_fmt_pt(std_it, 2)}",
            f"{min_it} – {max_it}",
            f"${_fmt_sci_tex(r['Resíduo_médio'], 3)}$",
            f"${_fmt_sci_tex(r['Erro_médio'], 3)}$",
        ])
        rows.append(row_item)

    if has_cond:
        col_x = [0.52, 2.70, 5.35, 6.95, 9.15, 11.25]
        col_aligns = ["left", "right", "right", "right", "right", "right"]
    else:
        col_x = [0.52, 4.10, 5.95, 8.55, 11.05]
        col_aligns = ["left", "right", "right", "right", "right"]

    return _render_booktabs_table(
        title="Síntese Estatística da Convergência do Gradiente Conjugado vs. Condicionamento",
        subtitle="Comparação nas duas resoluções avaliadas (3 sementes por malha, $\\mathrm{tol} = 10^{-10}$): $\\kappa_2(A)$ aumenta $\\approx 10{,}4\\times$ e a média de iterações aumenta $\\approx 3{,}09\\times$",
        headers=headers,
        rows=rows,
        col_x=col_x,
        col_aligns=col_aligns,
        output_stem=output_stem,
        highlight_rows=(0, 1),
        footer_note="Concordância empírica preliminar: nestas duas malhas, o fator $\\approx 3{,}09\\times$ aproxima-se da tendência teórica $\\sqrt{\\kappa_2^{\\mathrm{fina}}/\\kappa_2^{\\mathrm{grossa}}} \\approx 3{,}23$ (não suficiente para atestar regime assintótico).",
        fig_width=11.9,
        row_h=0.48,
        save_formats=save_formats,
        show=show,
    )


# ==============================================================================
# 7. CONVERGÊNCIA DO MÉTODO DAS POTÊNCIAS (ETAPA 4.4.1)
# ==============================================================================
def _thin_curve_indices(n_pts, dense_head=400, step=20):
    """Subamostra trajetórias longas preservando transitório inicial e ponto terminal exato."""
    if n_pts <= dense_head + step:
        return np.arange(n_pts, dtype=int)
    head = np.arange(min(dense_head, n_pts), dtype=int)
    tail = np.arange(dense_head, n_pts - 1, step, dtype=int)
    return np.unique(np.concatenate([head, tail, np.array([n_pts - 1], dtype=int)]))


def plot_power_method_convergence(
    power_result_coarse,
    lambda_max_coarse,
    power_result_fine,
    lambda_max_fine,
    tol=1e-10,
    ref_error_tol=1e-7,
    output_stem="swe_power_method_convergence",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Visualiza a convergência do Método das Potências nas malhas grossa (40 × 20) e
    fina (120 × 60) segundo a estética editorial de Edward Tufte (pequenos múltiplos
    alinhados pelo eixo de iterações k, análogos à figura de convergência do CG):
      (a) Erro relativo do quociente de Rayleigh |lambda_k - lambda_max| / lambda_max,
          com decaimento quadrático O((lambda_{N-1}/lambda_N)^{2k}) até o patamar de
          arredondamento IEEE-754 float64 e lente de ampliação em k in [1, 10.500].
      (b) Resíduo relativo do par autovalor-autovetor ||Ax_k - lambda_k x_k||_2 / ||Ax_k||_2,
          evidenciando o decaimento linear O((lambda_{N-1}/lambda_N)^k) até o cruzamento
          exato do critério de parada (tol = 10^-10).

    Salva automaticamente em `docs/computational_work/figures/results/swe_power_method_convergence.{png,svg,pdf}`.
    """
    eig_c = np.asarray(power_result_coarse["eigenvalue_history"], dtype=np.float64)
    eig_f = np.asarray(power_result_fine["eigenvalue_history"], dtype=np.float64)
    res_c = np.asarray(power_result_coarse["relative_residual_history"], dtype=np.float64)
    res_f = np.asarray(power_result_fine["relative_residual_history"], dtype=np.float64)

    err_c = np.maximum(np.abs(eig_c - float(lambda_max_coarse)) / abs(float(lambda_max_coarse)), 1e-16)
    err_f = np.maximum(np.abs(eig_f - float(lambda_max_fine)) / abs(float(lambda_max_fine)), 1e-16)

    k_c = np.arange(1, err_c.size + 1, dtype=int)
    k_f = np.arange(1, err_f.size + 1, dtype=int)
    n_it_c = int(k_c[-1])
    n_it_f = int(k_f[-1])

    idx_c = _thin_curve_indices(err_c.size, dense_head=350, step=8)
    idx_f = _thin_curve_indices(err_f.size, dense_head=500, step=25)

    fmt_int_pt = FuncFormatter(
        lambda val, _pos: f"{int(round(val)):,}".replace(",", ".") if val >= 0 else ""
    )
    n_it_c_str = f"{n_it_c:,}".replace(",", ".")
    n_it_f_str = f"{n_it_f:,}".replace(",", ".")

    with plt.rc_context(rc_tufte_context()):
        fig, (ax_err, ax_res) = plt.subplots(
            2,
            1,
            figsize=(10.4, 7.95),
            dpi=180,
            sharex=True,
            gridspec_kw={"height_ratios": [1.06, 1.0], "hspace": 0.23},
        )

        fig.suptitle(
            "Convergência do Método das Potências — Operador Pentadiagonal Matrix-Free $A$",
            x=0.095,
            y=0.972,
            ha="left",
            fontsize=12.2,
            fontweight="bold",
            color=P["ink_primary"],
        )
        fig.text(
            0.095,
            0.936,
            r"Contraste entre a convergência quadrática do quociente de Rayleigh $\mathcal{O}(\rho^{2k})$ "
            r"e a convergência linear do resíduo do autovetor $\mathcal{O}(\rho^{k})$, onde $\rho = \lambda_{N-1}/\lambda_N$",
            ha="left",
            fontsize=9.15,
            color=P["ink_secondary"],
        )

        for ax in (ax_err, ax_res):
            style_tufte_axes(ax, grid=True)
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
            ax.xaxis.set_major_formatter(fmt_int_pt)
            ax.axvline(n_it_c, color=P["navy_deep"], lw=0.85, ls="--", alpha=0.38, zorder=2)
            ax.axvline(n_it_f, color=P["terracotta"], lw=0.85, ls="--", alpha=0.38, zorder=2)
            ax.tick_params(axis="both", labelsize=9.0)

        # ======================================================================
        # PAINEL (a): Erro Relativo de lambda_max (Quociente de Rayleigh)
        # ======================================================================
        ax_err.axhline(ref_error_tol, color=P["amber_acc"], lw=0.95, ls=":", alpha=0.85, zorder=2)
        exp_ref = int(round(np.log10(ref_error_tol)))
        ax_err.text(
            23500,
            ref_error_tol * 1.65,
            rf"Tolerância de validação ($10^{{{exp_ref}}}$)",
            fontsize=8.15,
            color=P["amber_acc"],
            ha="left",
            va="bottom",
            bbox=dict(boxstyle="square,pad=0.12", facecolor=P["panel_bg"], edgecolor="none", alpha=0.94),
            zorder=4,
        )

        # Faixa sutil indicando o piso de arredondamento IEEE-754 float64 (~10^-16 a 2*10^-15)
        ax_err.axhspan(1e-16, 2.2e-15, color=P["wall_shade"], alpha=0.52, zorder=1)
        ax_err.text(
            14500,
            2.6e-16,
            r"Patamar de precisão dupla IEEE-754 ($\varepsilon_{\mathrm{mach}} \approx 2{,}2 \times 10^{-16}$)",
            fontsize=8.0,
            fontstyle="italic",
            color=P["ink_muted"],
            ha="left",
            va="bottom",
            zorder=4,
        )

        ax_err.plot(
            k_c[idx_c],
            err_c[idx_c],
            color=P["navy_deep"],
            linewidth=2.05,
            label=f"Malha grossa ($40\\times 20$, $k = {n_it_c_str}$)",
            zorder=5,
        )
        ax_err.plot(
            k_f[idx_f],
            err_f[idx_f],
            color=P["terracotta"],
            linewidth=1.95,
            label=f"Malha fina ($120\\times 60$, $k = {n_it_f_str}$)",
            zorder=4,
        )

        ax_err.plot(n_it_c, err_c[-1], "o", markersize=5.4, color=P["navy_deep"], markeredgecolor=P["panel_bg"], markeredgewidth=0.9, zorder=7)
        ax_err.plot(n_it_f, err_f[-1], "s", markersize=5.2, color=P["terracotta"], markeredgecolor=P["panel_bg"], markeredgewidth=0.9, zorder=7)

        ax_err.annotate(
            rf"$k = {n_it_c_str}$: erro $= {_fmt_sci_tex(err_c[-1], 2)}$",
            xy=(n_it_c, err_c[-1]),
            xytext=(13500, 1.8e-12),
            fontsize=8.35,
            fontweight="bold",
            color=P["navy_deep"],
            bbox=dict(boxstyle="square,pad=0.20", facecolor=P["panel_bg"], edgecolor=P["navy_deep"], lw=0.65, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=P["navy_deep"], lw=0.80, connectionstyle="arc3,rad=0.14"),
            zorder=8,
        )
        ax_err.annotate(
            rf"$k = {n_it_f_str}$: erro $= {_fmt_sci_tex(err_f[-1], 2)}$",
            xy=(n_it_f, err_f[-1]),
            xytext=(81800, 4.5e-12),
            ha="right",
            fontsize=8.35,
            fontweight="bold",
            color=P["terracotta"],
            bbox=dict(boxstyle="square,pad=0.20", facecolor=P["panel_bg"], edgecolor=P["terracotta"], lw=0.65, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=P["terracotta"], lw=0.80, connectionstyle="arc3,rad=-0.14"),
            zorder=8,
        )

        # Máscara opaca sob a lente de ampliação + seus rótulos para isolar linhas de fundo
        ax_err.add_patch(
            Rectangle(
                (0.485, 0.34),
                0.505,
                0.645,
                transform=ax_err.transAxes,
                facecolor=P["panel_bg"],
                edgecolor=P["grid_line"],
                linewidth=0.70,
                alpha=0.97,
                zorder=5,
            )
        )

        # Lente de ampliação nas primeiras 10.500 iterações (região superior direita 100% livre)
        k_zoom_max = int(np.ceil((n_it_c * 1.06) / 500.0) * 500)
        ax_ins = ax_err.inset_axes([0.545, 0.44, 0.425, 0.47], zorder=6)
        style_tufte_axes(ax_ins, grid=True)
        ax_ins.set_yscale("log")
        ax_ins.xaxis.set_major_formatter(fmt_int_pt)
        ax_ins.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,), numticks=6))
        ax_ins.axhspan(1e-16, 2.2e-15, color=P["wall_shade"], alpha=0.45, zorder=1)
        ax_ins.plot(k_c[idx_c], err_c[idx_c], color=P["navy_deep"], lw=1.75, zorder=5)
        m_f_zoom = k_f <= k_zoom_max
        idx_fz = _thin_curve_indices(int(np.sum(m_f_zoom)), dense_head=250, step=10)
        ax_ins.plot(k_f[m_f_zoom][idx_fz], err_f[m_f_zoom][idx_fz], color=P["terracotta"], lw=1.65, zorder=4)
        ax_ins.plot(n_it_c, err_c[-1], "o", markersize=4.5, color=P["navy_deep"], zorder=6)
        ax_ins.set_xlim(0, k_zoom_max)
        ax_ins.set_ylim(4e-17, 2.0)
        ax_ins.set_xticks([0, 2500, 5000, 7500, 10000])
        ax_ins.set_yticks([1e0, 1e-4, 1e-8, 1e-12, 1e-16])
        ax_ins.tick_params(labelsize=7.6)
        set_crisp_title(
            ax_ins,
            f"Ampliação inicial ($k \\in [0,\\,{f'{k_zoom_max:,}'.replace(',', '.')}]$)",
            fontsize=8.2,
            pad=4,
        )

        ax_err.set_ylim(3e-17, 4.0)
        ax_err.set_ylabel(
            r"Erro relativo $|\lambda_k - \lambda_{\max}| / \lambda_{\max}$",
            fontsize=9.9,
            color=P["ink_primary"],
            labelpad=6,
        )
        set_crisp_title(
            ax_err,
            r"(a) Erro relativo do quociente de Rayleigh ($\lambda_k = x_k^T A x_k$)",
            fontsize=10.4,
            pad=7,
        )

        # ======================================================================
        # PAINEL (b): Resíduo Relativo do Par Autovalor-Autovetor (Critério de Parada)
        # ======================================================================
        ax_res.axhline(tol, color=P["teal_mid"], lw=1.15, ls="-.", alpha=0.92, zorder=3)
        exp_tol = int(round(np.log10(tol)))
        ax_res.text(
            13500,
            tol * 1.75,
            rf"Critério de parada ($\mathrm{{tol}} = 10^{{{exp_tol}}}$)",
            fontsize=8.35,
            fontweight="bold",
            color=P["teal_mid"],
            ha="left",
            va="bottom",
            bbox=dict(boxstyle="square,pad=0.12", facecolor=P["panel_bg"], edgecolor="none", alpha=0.92),
            zorder=5,
        )

        ax_res.plot(
            k_c[idx_c],
            res_c[idx_c],
            color=P["navy_deep"],
            linewidth=2.10,
            label=f"Malha grossa ($40\\times 20$, $\\rho \\approx 0{{,}}99819$)",
            zorder=5,
        )
        ax_res.plot(
            k_f[idx_f],
            res_f[idx_f],
            color=P["terracotta"],
            linewidth=2.10,
            label=f"Malha fina ($120\\times 60$, $\\rho \\approx 0{{,}}99982$)",
            zorder=4,
        )

        ax_res.plot(n_it_c, res_c[-1], "o", markersize=5.5, color=P["navy_deep"], markeredgecolor=P["panel_bg"], markeredgewidth=0.9, zorder=7)
        ax_res.plot(n_it_f, res_f[-1], "s", markersize=5.3, color=P["terracotta"], markeredgecolor=P["panel_bg"], markeredgewidth=0.9, zorder=7)

        # Destaca k = 20.000 na malha fina (onde o resíduo ainda valia 7,12e-6 > 10^-10)
        if n_it_f > 20000:
            res_20k = float(res_f[19999])
            ax_res.plot(20000, res_20k, "D", markersize=4.8, color=P["amber_acc"], markeredgecolor=P["panel_bg"], markeredgewidth=0.8, zorder=7)
            ax_res.annotate(
                rf"$k = 20.000$: resíduo $= {_fmt_sci_tex(res_20k, 2)} > \mathrm{{tol}}$",
                xy=(20000, res_20k),
                xytext=(24500, 1.4e-4),
                fontsize=8.15,
                color=P["amber_acc"],
                bbox=dict(boxstyle="square,pad=0.18", facecolor=P["panel_bg"], edgecolor=P["amber_acc"], lw=0.65, alpha=0.95),
                arrowprops=dict(arrowstyle="->", color=P["amber_acc"], lw=0.80, connectionstyle="arc3,rad=-0.12"),
                zorder=8,
            )

        ax_res.annotate(
            rf"$k = {n_it_c_str}$: resíduo $= {_fmt_sci_tex(res_c[-1], 2)}$",
            xy=(n_it_c, res_c[-1]),
            xytext=(13500, 3.8e-12),
            fontsize=8.35,
            fontweight="bold",
            color=P["navy_deep"],
            bbox=dict(boxstyle="square,pad=0.20", facecolor=P["panel_bg"], edgecolor=P["navy_deep"], lw=0.65, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=P["navy_deep"], lw=0.80, connectionstyle="arc3,rad=-0.12"),
            zorder=8,
        )
        ax_res.annotate(
            rf"$k = {n_it_f_str}$: resíduo $= {_fmt_sci_tex(res_f[-1], 2)}$",
            xy=(n_it_f, res_f[-1]),
            xytext=(51500, 3.8e-12),
            fontsize=8.35,
            fontweight="bold",
            color=P["terracotta"],
            bbox=dict(boxstyle="square,pad=0.20", facecolor=P["panel_bg"], edgecolor=P["terracotta"], lw=0.65, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=P["terracotta"], lw=0.80, connectionstyle="arc3,rad=0.12"),
            zorder=8,
        )

        leg = ax_res.legend(
            loc="upper right",
            frameon=True,
            fancybox=False,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            fontsize=8.85,
            borderpad=0.45,
            handlelength=2.2,
        )
        leg.get_frame().set_linewidth(0.75)

        x_pad = n_it_f * 1.045
        ax_res.set_xlim(-0.02 * x_pad, x_pad)
        ax_res.set_ylim(8e-13, 3.0)
        ax_res.set_xlabel(r"Iteração ($k$)", fontsize=10.3, color=P["ink_primary"], labelpad=6)
        ax_res.set_ylabel(
            r"Resíduo relativo $\|Ax_k - \lambda_k x_k\|_2 / \|Ax_k\|_2$",
            fontsize=9.9,
            color=P["ink_primary"],
            labelpad=6,
        )
        set_crisp_title(
            ax_res,
            r"(b) Resíduo relativo do par autovalor-autovetor — governado pela separação $1 - \lambda_{N-1}/\lambda_N$",
            fontsize=10.4,
            pad=7,
        )

        fig.align_ylabels((ax_err, ax_res))
        fig.subplots_adjust(left=0.095, right=0.98, top=0.885, bottom=0.082, hspace=0.23)

        saved = save_result_figure(
            fig,
            output_stem=output_stem,
            save_formats=save_formats,
            dpi=300,
        )
        if show:
            plt.show()
        plt.close(fig)
        return saved


# ==============================================================================
# 8. CONVERGÊNCIA DO MÉTODO DA POTÊNCIA INVERSA (ETAPA 4.4.2)
# ==============================================================================
def plot_inverse_power_convergence(
    inverse_result_coarse,
    lambda_min_coarse,
    inverse_result_fine,
    lambda_min_fine,
    tol=1e-10,
    inner_tol=1e-12,
    ref_error_tol=1e-7,
    output_stem="swe_inverse_power_convergence",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Visualiza a convergência do Método da Potência Inversa (com sistemas internos
    resolvidos via Gradiente Conjugado Matrix-Free e warm start) nas malhas grossa
    (40 × 20) e fina (120 × 60), seguindo a mesma arquitetura editorial de
    pequenos múltiplos alinhados de Edward Tufte:
      (a) Erro relativo do quociente de Rayleigh |lambda_k - lambda_min| / lambda_min,
          destacando a convergência quadrática O((lambda_1/lambda_2)^{2k}), os
          patamares impostos pela tolerância interna do CG (inner_tol = 10^-12) e,
          em lente superior direita, a redução das iterações internas do CG por
          passo externo graças ao warm start.
      (b) Resíduo relativo do par próprio ||Ax_k - lambda_k x_k||_2 / ||Ax_k||_2,
          evidenciando a quase invariança da separação espectral inferior
          (1 - lambda_1/lambda_2 ≈ 1,27e-2 vs. 1,25e-2) sob refinamento de malha.

    Salva automaticamente em `docs/computational_work/figures/results/swe_inverse_power_convergence.{png,svg,pdf}`.
    """
    eig_c = np.asarray(inverse_result_coarse["eigenvalue_history"], dtype=np.float64)
    eig_f = np.asarray(inverse_result_fine["eigenvalue_history"], dtype=np.float64)
    res_c = np.asarray(inverse_result_coarse["relative_residual_history"], dtype=np.float64)
    res_f = np.asarray(inverse_result_fine["relative_residual_history"], dtype=np.float64)
    inn_c = np.asarray(inverse_result_coarse.get("inner_iterations_history", []), dtype=np.float64)
    inn_f = np.asarray(inverse_result_fine.get("inner_iterations_history", []), dtype=np.float64)

    err_c = np.maximum(np.abs(eig_c - float(lambda_min_coarse)) / abs(float(lambda_min_coarse)), 1e-16)
    err_f = np.maximum(np.abs(eig_f - float(lambda_min_fine)) / abs(float(lambda_min_fine)), 1e-16)

    k_c = np.arange(1, err_c.size + 1, dtype=int)
    k_f = np.arange(1, err_f.size + 1, dtype=int)
    n_it_c = int(k_c[-1])
    n_it_f = int(k_f[-1])

    fmt_int_pt = FuncFormatter(
        lambda val, _pos: f"{int(round(val)):,}".replace(",", ".") if val >= 0 else ""
    )
    n_it_c_str = f"{n_it_c:,}".replace(",", ".")
    n_it_f_str = f"{n_it_f:,}".replace(",", ".")

    tot_inn_c = int(inverse_result_coarse.get("total_inner_iterations", int(np.sum(inn_c))))
    tot_inn_f = int(inverse_result_fine.get("total_inner_iterations", int(np.sum(inn_f))))
    tot_c_str = f"{tot_inn_c:,}".replace(",", ".")
    tot_f_str = f"{tot_inn_f:,}".replace(",", ".")

    with plt.rc_context(rc_tufte_context()):
        fig, (ax_err, ax_res) = plt.subplots(
            2,
            1,
            figsize=(10.4, 7.95),
            dpi=180,
            sharex=True,
            gridspec_kw={"height_ratios": [1.08, 1.0], "hspace": 0.23},
        )

        fig.suptitle(
            "Convergência do Método da Potência Inversa — Soluções Internas via CG Matrix-Free",
            x=0.095,
            y=0.972,
            ha="left",
            fontsize=12.2,
            fontweight="bold",
            color=P["ink_primary"],
        )
        fig.text(
            0.095,
            0.936,
            r"Quase invariança da razão espectral inferior $\rho_{\mathrm{inv}} = \lambda_1/\lambda_2 \approx 0{,}987$ "
            rf"sob refinamento espacial (${n_it_c_str}$ vs. ${n_it_f_str}$ iterações externas; $\mathrm{{tol}}_{{\mathrm{{CG}}}} = 10^{{{int(round(np.log10(inner_tol)))}}}$)",
            ha="left",
            fontsize=9.1,
            color=P["ink_secondary"],
        )

        for ax in (ax_err, ax_res):
            style_tufte_axes(ax, grid=True)
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
            ax.xaxis.set_major_formatter(fmt_int_pt)
            ax.axvline(n_it_c, color=P["navy_deep"], lw=0.85, ls="--", alpha=0.38, zorder=2)
            ax.axvline(n_it_f, color=P["terracotta"], lw=0.85, ls="--", alpha=0.38, zorder=2)
            ax.tick_params(axis="both", labelsize=9.0)

        # ======================================================================
        # PAINEL (a): Erro Relativo de lambda_min (Quociente de Rayleigh)
        # ======================================================================
        ax_err.axhline(ref_error_tol, color=P["amber_acc"], lw=0.95, ls=":", alpha=0.85, zorder=2)
        exp_ref = int(round(np.log10(ref_error_tol)))
        ax_err.text(
            45,
            ref_error_tol * 0.52,
            rf"Tolerância de validação ($10^{{{exp_ref}}}$)",
            fontsize=8.15,
            color=P["amber_acc"],
            ha="left",
            va="top",
            bbox=dict(boxstyle="square,pad=0.12", facecolor=P["panel_bg"], edgecolor="none", alpha=0.94),
            zorder=4,
        )

        # Faixa sutil indicando o piso de exatidão imposto pelo CG interno inexato (inner_tol = 10^-12)
        ax_err.axhspan(1e-16, 2.5e-13, color=P["wall_shade"], alpha=0.48, zorder=1)
        ax_err.text(
            45,
            2.4e-16,
            rf"Piso de exatidão da iteração inversa inexata ($\mathrm{{tol}}_{{\mathrm{{interno}}}} = 10^{{{int(round(np.log10(inner_tol)))}}}$)",
            fontsize=7.95,
            fontstyle="italic",
            color=P["ink_muted"],
            ha="left",
            va="bottom",
            zorder=4,
        )

        ax_err.plot(
            k_c,
            err_c,
            color=P["navy_deep"],
            linewidth=2.05,
            label=f"Malha grossa ($40\\times 20$, $k = {n_it_c_str}$)",
            zorder=5,
        )
        ax_err.plot(
            k_f,
            err_f,
            color=P["terracotta"],
            linewidth=1.95,
            label=f"Malha fina ($120\\times 60$, $k = {n_it_f_str}$)",
            zorder=4,
        )

        ax_err.plot(n_it_c, err_c[-1], "o", markersize=5.4, color=P["navy_deep"], markeredgecolor=P["panel_bg"], markeredgewidth=0.9, zorder=7)
        ax_err.plot(n_it_f, err_f[-1], "s", markersize=5.2, color=P["terracotta"], markeredgecolor=P["panel_bg"], markeredgewidth=0.9, zorder=7)

        ax_err.annotate(
            rf"$k = {n_it_c_str}$: erro $= {_fmt_sci_tex(err_c[-1], 2)}$",
            xy=(n_it_c, err_c[-1]),
            xytext=(1355, 1.8e-16),
            ha="right",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=P["navy_deep"],
            bbox=dict(boxstyle="square,pad=0.20", facecolor=P["panel_bg"], edgecolor=P["navy_deep"], lw=0.65, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=P["navy_deep"], lw=0.80, connectionstyle="arc3,rad=0.14"),
            zorder=8,
        )
        ax_err.annotate(
            rf"$k = {n_it_f_str}$: erro $= {_fmt_sci_tex(err_f[-1], 2)}$",
            xy=(n_it_f, err_f[-1]),
            xytext=(1475, 2.2e-11),
            ha="right",
            fontsize=8.3,
            fontweight="bold",
            color=P["terracotta"],
            bbox=dict(boxstyle="square,pad=0.20", facecolor=P["panel_bg"], edgecolor=P["terracotta"], lw=0.65, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=P["terracotta"], lw=0.80, connectionstyle="arc3,rad=-0.12"),
            zorder=8,
        )

        # Lente superior direita: custo interno do CG por passo externo (efeito do warm start)
        if inn_c.size > 0 and inn_f.size > 0:
            ax_err.add_patch(
                Rectangle(
                    (0.505, 0.395),
                    0.485,
                    0.585,
                    transform=ax_err.transAxes,
                    facecolor=P["panel_bg"],
                    edgecolor=P["grid_line"],
                    linewidth=0.70,
                    alpha=0.97,
                    zorder=5,
                )
            )
            ax_ins = ax_err.inset_axes([0.562, 0.490, 0.410, 0.422], zorder=6)
            style_tufte_axes(ax_ins, grid=True)
            ax_ins.xaxis.set_major_formatter(fmt_int_pt)
            ax_ins.plot(k_c, inn_c, color=P["navy_deep"], lw=1.55, zorder=5)
            ax_ins.plot(k_f, inn_f, color=P["terracotta"], lw=1.45, zorder=4)

            mean_c = float(np.mean(inn_c))
            mean_f = float(np.mean(inn_f))
            ax_ins.text(
                0.97,
                0.93,
                f"Total CG (com warm start):\n"
                f"Fina: ${tot_f_str}$ (méd. ${_fmt_pt_tex(mean_f, 1)}$/passo)\n"
                f"Grossa: ${tot_c_str}$ (méd. ${_fmt_pt_tex(mean_c, 1)}$/passo)",
                transform=ax_ins.transAxes,
                ha="right",
                va="top",
                fontsize=7.35,
                color=P["ink_secondary"],
                bbox=dict(boxstyle="square,pad=0.18", facecolor=P["legend_bg"], edgecolor=P["grid_line"], lw=0.60, alpha=0.95),
                zorder=7,
            )
            ax_ins.set_xlim(0, max(n_it_c, n_it_f) * 1.03)
            ax_ins.set_ylim(0, max(float(np.max(inn_c)), float(np.max(inn_f))) * 1.08)
            ax_ins.set_xticks([0, 500, 1000, 1500])
            ax_ins.tick_params(labelsize=7.55)
            set_crisp_title(
                ax_ins,
                "Iterações internas do CG por passo externo",
                fontsize=8.15,
                pad=4,
            )

        ax_err.set_ylim(4e-17, 8.0)
        ax_err.set_ylabel(
            r"Erro relativo $|\lambda_k - \lambda_{\min}| / \lambda_{\min}$",
            fontsize=9.9,
            color=P["ink_primary"],
            labelpad=6,
        )
        set_crisp_title(
            ax_err,
            r"(a) Erro relativo do quociente de Rayleigh ($\lambda_k = x_k^T A x_k$)",
            fontsize=10.4,
            pad=7,
        )

        # ======================================================================
        # PAINEL (b): Resíduo Relativo do Par Próprio (Critério de Parada)
        # ======================================================================
        ax_res.axhline(tol, color=P["teal_mid"], lw=1.15, ls="-.", alpha=0.92, zorder=3)
        exp_tol = int(round(np.log10(tol)))
        ax_res.text(
            60,
            tol * 1.75,
            rf"Critério de parada externo ($\mathrm{{tol}} = 10^{{{exp_tol}}}$)",
            fontsize=8.35,
            fontweight="bold",
            color=P["teal_mid"],
            ha="left",
            va="bottom",
            bbox=dict(boxstyle="square,pad=0.12", facecolor=P["panel_bg"], edgecolor="none", alpha=0.92),
            zorder=5,
        )

        ax_res.plot(
            k_c,
            res_c,
            color=P["navy_deep"],
            linewidth=2.10,
            label=r"Malha grossa ($40\times 20$, $\lambda_1/\lambda_2 \approx 0{,}98730$)",
            zorder=5,
        )
        ax_res.plot(
            k_f,
            res_f,
            color=P["terracotta"],
            linewidth=2.10,
            label=r"Malha fina ($120\times 60$, $\lambda_1/\lambda_2 \approx 0{,}98751$)",
            zorder=4,
        )

        ax_res.plot(n_it_c, res_c[-1], "o", markersize=5.5, color=P["navy_deep"], markeredgecolor=P["panel_bg"], markeredgewidth=0.9, zorder=7)
        ax_res.plot(n_it_f, res_f[-1], "s", markersize=5.3, color=P["terracotta"], markeredgecolor=P["panel_bg"], markeredgewidth=0.9, zorder=7)

        ax_res.annotate(
            rf"$k = {n_it_c_str}$: resíduo $= {_fmt_sci_tex(res_c[-1], 2)}$",
            xy=(n_it_c, res_c[-1]),
            xytext=(1240, 3.8e-12),
            ha="right",
            fontsize=8.35,
            fontweight="bold",
            color=P["navy_deep"],
            bbox=dict(boxstyle="square,pad=0.20", facecolor=P["panel_bg"], edgecolor=P["navy_deep"], lw=0.65, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=P["navy_deep"], lw=0.80, connectionstyle="arc3,rad=0.12"),
            zorder=8,
        )
        ax_res.annotate(
            rf"$k = {n_it_f_str}$: resíduo $= {_fmt_sci_tex(res_f[-1], 2)}$",
            xy=(n_it_f, res_f[-1]),
            xytext=(1475, 4.5e-8),
            ha="right",
            fontsize=8.35,
            fontweight="bold",
            color=P["terracotta"],
            bbox=dict(boxstyle="square,pad=0.20", facecolor=P["panel_bg"], edgecolor=P["terracotta"], lw=0.65, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=P["terracotta"], lw=0.80, connectionstyle="arc3,rad=-0.12"),
            zorder=8,
        )

        leg = ax_res.legend(
            loc="upper right",
            frameon=True,
            fancybox=False,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            fontsize=8.85,
            borderpad=0.45,
            handlelength=2.2,
        )
        leg.get_frame().set_linewidth(0.75)

        x_pad = max(n_it_c, n_it_f) * 1.05
        ax_res.set_xlim(-0.02 * x_pad, x_pad)
        ax_res.set_ylim(8e-13, 3.0)
        ax_res.set_xlabel(r"Iteração externa ($k$)", fontsize=10.3, color=P["ink_primary"], labelpad=6)
        ax_res.set_ylabel(
            r"Resíduo relativo $\|Ax_k - \lambda_k x_k\|_2 / \|Ax_k\|_2$",
            fontsize=9.9,
            color=P["ink_primary"],
            labelpad=6,
        )
        set_crisp_title(
            ax_res,
            r"(b) Resíduo relativo do par autovalor-autovetor — inclinações paralelas ($\lambda_1/\lambda_2$ invariante à malha)",
            fontsize=10.4,
            pad=7,
        )

        fig.align_ylabels((ax_err, ax_res))
        fig.subplots_adjust(left=0.095, right=0.98, top=0.885, bottom=0.082, hspace=0.23)

        saved = save_result_figure(
            fig,
            output_stem=output_stem,
            save_formats=save_formats,
            dpi=300,
        )
        if show:
            plt.show()
        plt.close(fig)
        return saved


# ==============================================================================
# 9. MÉTODO DE LANCZOS MATRIX-FREE (ETAPA 4.4.3)
# ==============================================================================
def _extract_lanczos_errors(result, lmin_ref, lmax_ref, floor=1e-16):
    hist = result["history"]
    k_arr = np.asarray([int(item["iterations"]) for item in hist], dtype=int)
    err_min = np.asarray(
        [max(abs(float(item["lambda_min"]) - float(lmin_ref)) / abs(float(lmin_ref)), floor) for item in hist],
        dtype=np.float64,
    )
    err_max = np.asarray(
        [max(abs(float(item["lambda_max"]) - float(lmax_ref)) / abs(float(lmax_ref)), floor) for item in hist],
        dtype=np.float64,
    )
    return k_arr, err_min, err_max


def plot_lanczos_convergence(
    result_coarse,
    result_fine,
    lambda_min_coarse,
    lambda_max_coarse,
    lambda_min_fine,
    lambda_max_fine,
    ref_error_tol=1e-7,
    output_stem="swe_lanczos_convergence_m120",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Visualiza a convergência dos valores de Ritz extremos (lambda_min e lambda_max)
    no Método de Lanczos Matrix-Free (m = 120) para as malhas grossa (40 × 20) e
    fina (120 × 60), utilizando escala vertical comum (princípio de comparação
    visual honesta de Edward Tufte) para evidenciar a assimetria de convergência
    entre a base densa do espectro e a cauda superior esparsa.

    Salva automaticamente em `docs/computational_work/figures/results/swe_lanczos_convergence_m120.{png,svg,pdf}`.
    """
    kc, emin_c, emax_c = _extract_lanczos_errors(result_coarse, lambda_min_coarse, lambda_max_coarse)
    kf, emin_f, emax_f = _extract_lanczos_errors(result_fine, lambda_min_fine, lambda_max_fine)

    m_max = int(max(kc[-1], kf[-1]))
    err_min_c_final = abs(float(result_coarse.get("lambda_min", result_coarse["history"][-1]["lambda_min"])) - float(lambda_min_coarse)) / abs(float(lambda_min_coarse))
    err_max_c_final = max(abs(float(result_coarse.get("lambda_max", result_coarse["history"][-1]["lambda_max"])) - float(lambda_max_coarse)) / abs(float(lambda_max_coarse)), 1e-16)
    err_min_f_final = abs(float(result_fine.get("lambda_min", result_fine["history"][-1]["lambda_min"])) - float(lambda_min_fine)) / abs(float(lambda_min_fine))
    err_max_f_final = max(abs(float(result_fine.get("lambda_max", result_fine["history"][-1]["lambda_max"])) - float(lambda_max_fine)) / abs(float(lambda_max_fine)), 1e-16)

    with plt.rc_context(rc_tufte_context()):
        fig, (ax_min, ax_max) = plt.subplots(
            1,
            2,
            figsize=(12.4, 5.45),
            dpi=180,
            sharey=True,
            gridspec_kw={"wspace": 0.10},
        )

        fig.suptitle(
            f"Convergência dos Valores de Ritz no Método de Lanczos Matrix-Free ($m = {m_max}$)",
            x=0.072,
            y=0.968,
            ha="left",
            fontsize=12.4,
            fontweight="bold",
            color=P["ink_primary"],
        )
        fig.text(
            0.072,
            0.916,
            "Escala vertical comum evidenciando a assimetria espectral de Krylov: convergência rápida no extremo superior esparso "
            r"($\lambda_{\max}$) vs. lenta no extremo inferior denso ($\lambda_{\min}$)",
            ha="left",
            fontsize=9.15,
            color=P["ink_secondary"],
        )

        exp_ref = int(round(np.log10(ref_error_tol)))
        xticks = sorted(list(set([10, 20, 40, 60, 80, 100, m_max])))

        for ax in (ax_min, ax_max):
            style_tufte_axes(ax, grid=True)
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
            ax.axhspan(1e-16, 2.2e-15, color=P["wall_shade"], alpha=0.50, zorder=1)
            ax.axhline(ref_error_tol, color=P["amber_acc"], lw=0.95, ls=":", alpha=0.88, zorder=2)
            ax.set_xlim(4, m_max + 7)
            ax.set_ylim(3e-17, 18.0)
            ax.set_xticks(xticks)
            ax.set_xlabel(r"Dimensão do subespaço de Krylov ($k$)", fontsize=10.0, color=P["ink_primary"], labelpad=6)
            ax.tick_params(axis="both", labelsize=8.9)

        # ----------------------------------------------------------------------
        # PAINEL (a): Convergência de lambda_min
        # ----------------------------------------------------------------------
        ax_min.plot(
            kc,
            emin_c,
            color=P["navy_deep"],
            linewidth=2.05,
            marker="o",
            markersize=4.9,
            markerfacecolor=P["navy_deep"],
            markeredgecolor=P["panel_bg"],
            markeredgewidth=0.85,
            label="Malha grossa ($40\\times 20$)",
            zorder=5,
        )
        ax_min.plot(
            kf,
            emin_f,
            color=P["terracotta"],
            linewidth=2.05,
            marker="s",
            markersize=4.7,
            markerfacecolor=P["terracotta"],
            markeredgecolor=P["panel_bg"],
            markeredgewidth=0.85,
            label="Malha fina ($120\\times 60$)",
            zorder=6,
        )

        ax_min.text(
            8.0,
            ref_error_tol * 1.70,
            rf"Limiar de referência ($10^{{{exp_ref}}}$)",
            fontsize=8.1,
            color=P["amber_acc"],
            ha="left",
            va="bottom",
            bbox=dict(boxstyle="square,pad=0.10", facecolor=P["panel_bg"], edgecolor="none", alpha=0.92),
            zorder=4,
        )
        ax_min.text(
            8.0,
            2.5e-16,
            r"Patamar IEEE-754 $\mathrm{float64}$",
            fontsize=7.9,
            fontstyle="italic",
            color=P["ink_muted"],
            ha="left",
            va="bottom",
            zorder=4,
        )

        ax_min.annotate(
            rf"$k = {m_max}$: erro $= {_fmt_sci_tex(err_min_f_final, 2)}$",
            xy=(kf[-1], emin_f[-1]),
            xytext=(m_max - 4, 4.5e-1),
            ha="right",
            fontsize=8.3,
            fontweight="bold",
            color=P["terracotta"],
            bbox=dict(boxstyle="square,pad=0.20", facecolor=P["panel_bg"], edgecolor=P["terracotta"], lw=0.65, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=P["terracotta"], lw=0.80, connectionstyle="arc3,rad=-0.14"),
            zorder=8,
        )
        ax_min.annotate(
            rf"$k = {m_max}$: erro $= {_fmt_sci_tex(err_min_c_final, 2)}$",
            xy=(kc[-1], emin_c[-1]),
            xytext=(m_max - 4, 1.8e-6),
            ha="right",
            fontsize=8.3,
            fontweight="bold",
            color=P["navy_deep"],
            bbox=dict(boxstyle="square,pad=0.20", facecolor=P["panel_bg"], edgecolor=P["navy_deep"], lw=0.65, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=P["navy_deep"], lw=0.80, connectionstyle="arc3,rad=0.14"),
            zorder=8,
        )

        ax_min.text(
            10.0,
            2.8e-12,
            "Alta densidade espectral junto a $\\lambda_{\\min}$:\n"
            "pequena folga relativa ao diâmetro $(\\lambda_2 - \\lambda_1)/(\\lambda_{\\max} - \\lambda_{\\min})$\n"
            "retarda a separação do menor valor de Ritz",
            fontsize=8.05,
            color=P["ink_secondary"],
            ha="left",
            va="center",
            bbox=dict(boxstyle="square,pad=0.26", facecolor=P["legend_bg"], edgecolor=P["grid_line"], lw=0.70, alpha=0.95),
            zorder=7,
        )

        ax_min.set_ylabel(r"Erro relativo do valor de Ritz $|\theta^{(k)} - \lambda| / \lambda$", fontsize=10.0, color=P["ink_primary"], labelpad=6)
        set_crisp_title(ax_min, r"(a) Convergência do extremo inferior ($\lambda_{\min}$)", fontsize=10.5, pad=8)

        # ----------------------------------------------------------------------
        # PAINEL (b): Convergência de lambda_max
        # ----------------------------------------------------------------------
        ax_max.plot(
            kc,
            emax_c,
            color=P["navy_deep"],
            linewidth=2.05,
            marker="o",
            markersize=4.9,
            markerfacecolor=P["navy_deep"],
            markeredgecolor=P["panel_bg"],
            markeredgewidth=0.85,
            label="Malha grossa ($40\\times 20$)",
            zorder=5,
        )
        ax_max.plot(
            kf,
            emax_f,
            color=P["terracotta"],
            linewidth=2.05,
            marker="s",
            markersize=4.7,
            markerfacecolor=P["terracotta"],
            markeredgecolor=P["panel_bg"],
            markeredgewidth=0.85,
            label="Malha fina ($120\\times 60$)",
            zorder=6,
        )

        ax_max.annotate(
            rf"$k = {m_max}$: erro $= {_fmt_sci_tex(err_max_f_final, 2)}$",
            xy=(kf[-1], emax_f[-1]),
            xytext=(m_max - 4, 2.2e-9),
            ha="right",
            fontsize=8.3,
            fontweight="bold",
            color=P["terracotta"],
            bbox=dict(boxstyle="square,pad=0.20", facecolor=P["panel_bg"], edgecolor=P["terracotta"], lw=0.65, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=P["terracotta"], lw=0.80, connectionstyle="arc3,rad=0.14"),
            zorder=8,
        )

        # Ponto em que a malha grossa atinge o piso float64 (k = 70)
        idx_c70 = int(np.where(emax_c <= 2.2e-15)[0][0]) if np.any(emax_c <= 2.2e-15) else -1
        k_c_floor = int(kc[idx_c70])
        ax_max.annotate(
            f"Precisão dupla atingida em $k = {k_c_floor}$\n"
            rf"($k = {m_max}$: erro $= {_fmt_sci_tex(err_max_c_final, 2)}$)",
            xy=(k_c_floor, emax_c[idx_c70]),
            xytext=(m_max - 4, 2.2e-13),
            ha="right",
            fontsize=8.2,
            fontweight="bold",
            color=P["navy_deep"],
            bbox=dict(boxstyle="square,pad=0.20", facecolor=P["panel_bg"], edgecolor=P["navy_deep"], lw=0.65, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=P["navy_deep"], lw=0.80, connectionstyle="arc3,rad=0.14"),
            zorder=8,
        )

        leg = ax_max.legend(
            loc="upper right",
            frameon=True,
            fancybox=False,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            fontsize=9.0,
            borderpad=0.45,
            handlelength=2.3,
        )
        leg.get_frame().set_linewidth(0.75)

        set_crisp_title(ax_max, r"(b) Convergência do extremo superior ($\lambda_{\max}$)", fontsize=10.5, pad=8)

        fig.subplots_adjust(left=0.072, right=0.982, top=0.835, bottom=0.135, wspace=0.10)
        saved = save_result_figure(
            fig,
            output_stem=output_stem,
            save_formats=save_formats,
            dpi=300,
        )
        if show:
            plt.show()
        plt.close(fig)
        return saved


def plot_lanczos_dimension_comparison(
    results,
    references,
    labels,
    ref_error_tol=1e-7,
    output_stem="swe_lanczos_dimension_comparison",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Compara a evolução dos erros relativos dos valores de Ritz extremos sob
    expansão do subespaço de Krylov (ex.: m = 120 vs. m = 240, e extensível a
    m = 480) nas malhas grossa e fina.

    Como subespaços de Lanczos com mesma semente satisfazem K_120 ⊂ K_240, utiliza
    codificação concêntrica (marcadores vazados para m menor sob marcadores sólidos
    tracejados para m maior, mantendo estritamente a paleta semântica Azul = Grossa
    e Terracota = Fina).

    Salva automaticamente em `docs/computational_work/figures/results/swe_lanczos_dimension_comparison.{png,svg,pdf}`.
    """
    series = []
    for res, ref, lbl in zip(results, references, labels):
        k_arr, emin, emax = _extract_lanczos_errors(res, ref[0], ref[1])
        lbl_str = str(lbl)
        lbl_norm = lbl_str.lower().replace(" ", "")
        is_coarse = ("gross" in lbl_norm) or ("40x20" in lbl_norm) or ("40×20" in lbl_norm)
        m_val = int(k_arr[-1])
        e_min_end = abs(float(res.get("lambda_min", res["history"][-1]["lambda_min"])) - float(ref[0])) / abs(float(ref[0]))
        e_max_end = max(abs(float(res.get("lambda_max", res["history"][-1]["lambda_max"])) - float(ref[1])) / abs(float(ref[1])), 1e-16)
        series.append({
            "k": k_arr,
            "emin": emin,
            "emax": emax,
            "label": lbl_str,
            "is_coarse": is_coarse,
            "m": m_val,
            "emin_end": e_min_end,
            "emax_end": e_max_end,
        })

    m_global_max = max(s["m"] for s in series)
    m_milestones = sorted(list({s["m"] for s in series if s["m"] < m_global_max}))

    # Ordena dentro de cada malha por m crescente para estilizar m menor (halo/vazado) e m maior (núcleo/tracejado)
    coarse_m_list = sorted(list({s["m"] for s in series if s["is_coarse"]}))
    fine_m_list = sorted(list({s["m"] for s in series if not s["is_coarse"]}))

    def _style_for_series(s):
        if s["is_coarse"]:
            rank = coarse_m_list.index(s["m"])
            if rank == 0 and len(coarse_m_list) > 1:
                return dict(
                    color="#236693",
                    lw=2.55,
                    ls="-",
                    marker="o",
                    ms=5.8,
                    mfc=P["panel_bg"],
                    mec="#236693",
                    mew=1.25,
                    zorder=4,
                )
            elif rank == 1 or len(coarse_m_list) == 1:
                return dict(
                    color=P["navy_deep"],
                    lw=1.70,
                    ls="--",
                    marker="o",
                    ms=3.3,
                    mfc=P["navy_deep"],
                    mec=P["navy_deep"],
                    mew=0.6,
                    zorder=6,
                )
            else:
                return dict(
                    color="#071D2C",
                    lw=1.55,
                    ls=":",
                    marker="^",
                    ms=4.0,
                    mfc="#071D2C",
                    mec=P["panel_bg"],
                    mew=0.6,
                    zorder=7,
                )
        else:
            rank = fine_m_list.index(s["m"])
            if rank == 0 and len(fine_m_list) > 1:
                return dict(
                    color="#C85A40",
                    lw=2.55,
                    ls="-",
                    marker="s",
                    ms=5.6,
                    mfc=P["panel_bg"],
                    mec="#C85A40",
                    mew=1.25,
                    zorder=4,
                )
            elif rank == 1 or len(fine_m_list) == 1:
                return dict(
                    color="#7D2311",
                    lw=1.70,
                    ls="--",
                    marker="s",
                    ms=3.2,
                    mfc="#7D2311",
                    mec="#7D2311",
                    mew=0.6,
                    zorder=6,
                )
            else:
                return dict(
                    color="#4D1206",
                    lw=1.55,
                    ls=":",
                    marker="D",
                    ms=3.8,
                    mfc="#4D1206",
                    mec=P["panel_bg"],
                    mew=0.6,
                    zorder=7,
                )

    with plt.rc_context(rc_tufte_context()):
        fig, (ax_min, ax_max) = plt.subplots(
            1,
            2,
            figsize=(12.6, 5.55),
            dpi=180,
            sharey=True,
            gridspec_kw={"wspace": 0.10},
        )

        m_list_str = ", ".join(str(v) for v in sorted(list({s["m"] for s in series})))
        fig.suptitle(
            f"Efeito da Expansão do Subespaço de Krylov no Método de Lanczos ($m \\in \\{{{m_list_str}\\}}$)",
            x=0.070,
            y=0.968,
            ha="left",
            fontsize=12.3,
            fontweight="bold",
            color=P["ink_primary"],
        )
        fig.text(
            0.070,
            0.916,
            r"Aninhamento exato $\mathcal{K}_{120}(A, q_1) \subset \mathcal{K}_{240}(A, q_1)$ com reortogonalização completa: "
            r"transição superlinear para precisão dupla em $\lambda_{\min}$ (grossa) e $\lambda_{\max}$ (fina)",
            ha="left",
            fontsize=9.1,
            color=P["ink_secondary"],
        )

        exp_ref = int(round(np.log10(ref_error_tol)))
        step_tick = 40 if m_global_max <= 260 else 80
        xticks = sorted(list(set([10] + list(range(step_tick, m_global_max + 1, step_tick)) + m_milestones + [m_global_max])))

        for ax in (ax_min, ax_max):
            style_tufte_axes(ax, grid=True)
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
            ax.axhspan(1e-16, 2.2e-15, color=P["wall_shade"], alpha=0.50, zorder=1)
            ax.axhline(ref_error_tol, color=P["amber_acc"], lw=0.95, ls=":", alpha=0.85, zorder=2)
            for m_ms in m_milestones:
                ax.axvline(m_ms, color=P["teal_mid"], lw=0.95, ls="-.", alpha=0.55, zorder=2)
            ax.set_xlim(2, m_global_max * 1.055)
            ax.set_ylim(3e-17, 18.0)
            ax.set_xticks(xticks)
            ax.set_xlabel(r"Dimensão do subespaço de Krylov ($k$)", fontsize=10.0, color=P["ink_primary"], labelpad=6)
            ax.tick_params(axis="both", labelsize=8.85)

        for s in series:
            st = _style_for_series(s)
            lbl_pretty = s["label"].replace("m=", "$m = $").replace("Grossa", "Malha grossa —").replace("Fina", "Malha fina —")
            ax_min.plot(
                s["k"],
                s["emin"],
                color=st["color"],
                linewidth=st["lw"],
                linestyle=st["ls"],
                marker=st["marker"],
                markersize=st["ms"],
                markerfacecolor=st["mfc"],
                markeredgecolor=st["mec"],
                markeredgewidth=st["mew"],
                label=lbl_pretty,
                zorder=st["zorder"],
            )
            ax_max.plot(
                s["k"],
                s["emax"],
                color=st["color"],
                linewidth=st["lw"],
                linestyle=st["ls"],
                marker=st["marker"],
                markersize=st["ms"],
                markerfacecolor=st["mfc"],
                markeredgecolor=st["mec"],
                markeredgewidth=st["mew"],
                label=lbl_pretty,
                zorder=st["zorder"],
            )

        # Rótulos de referência em (a)
        ax_min.text(
            10.0,
            ref_error_tol * 1.70,
            rf"Limiar de referência ($10^{{{exp_ref}}}$)",
            fontsize=8.05,
            color=P["amber_acc"],
            ha="left",
            va="bottom",
            bbox=dict(boxstyle="square,pad=0.10", facecolor=P["panel_bg"], edgecolor="none", alpha=0.92),
            zorder=4,
        )
        ax_min.text(
            10.0,
            2.5e-16,
            r"Patamar IEEE-754 $\mathrm{float64}$",
            fontsize=7.9,
            fontstyle="italic",
            color=P["ink_muted"],
            ha="left",
            va="bottom",
            zorder=4,
        )
        if m_milestones:
            m0_ms = m_milestones[0]
            ax_min.text(
                m0_ms - 3,
                4.5,
                f"$k = {m0_ms}$",
                fontsize=8.1,
                fontweight="bold",
                color=P["teal_mid"],
                ha="right",
                va="top",
                bbox=dict(boxstyle="square,pad=0.10", facecolor=P["panel_bg"], edgecolor="none", alpha=0.90),
                zorder=5,
            )

        # Anotações de marcos finais em (a) e (b)
        s_c_max = max([s for s in series if s["is_coarse"]], key=lambda x: x["m"], default=None)
        s_c_min = min([s for s in series if s["is_coarse"]], key=lambda x: x["m"], default=None)
        s_f_max = max([s for s in series if not s["is_coarse"]], key=lambda x: x["m"], default=None)
        s_f_min = min([s for s in series if not s["is_coarse"]], key=lambda x: x["m"], default=None)

        if s_f_min is not None and s_f_max is not None and s_f_min["m"] < s_f_max["m"]:
            ax_min.annotate(
                f"Fina ($m = {s_f_min['m']}$): ${_fmt_sci_tex(s_f_min['emin_end'], 2)}$",
                xy=(s_f_min["k"][-1], s_f_min["emin"][-1]),
                xytext=(s_f_min["m"] + 12, 5.5e-4),
                ha="left",
                fontsize=8.05,
                color="#C85A40",
                bbox=dict(boxstyle="square,pad=0.18", facecolor=P["panel_bg"], edgecolor="#C85A40", lw=0.65, alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#C85A40", lw=0.75, connectionstyle="arc3,rad=-0.12"),
                zorder=8,
            )
        if s_f_max is not None:
            ax_min.annotate(
                f"Fina ($m = {s_f_max['m']}$): ${_fmt_sci_tex(s_f_max['emin_end'], 2)}$",
                xy=(s_f_max["k"][-1], s_f_max["emin"][-1]),
                xytext=(m_global_max - 4, 3.8e-1),
                ha="right",
                fontsize=8.2,
                fontweight="bold",
                color="#7D2311",
                bbox=dict(boxstyle="square,pad=0.18", facecolor=P["panel_bg"], edgecolor="#7D2311", lw=0.65, alpha=0.96),
                arrowprops=dict(arrowstyle="->", color="#7D2311", lw=0.80, connectionstyle="arc3,rad=-0.14"),
                zorder=8,
            )
        if s_c_min is not None and s_c_max is not None and s_c_min["m"] < s_c_max["m"]:
            ax_min.annotate(
                f"Grossa ($m = {s_c_min['m']}$):\n${_fmt_sci_tex(s_c_min['emin_end'], 2)}$",
                xy=(s_c_min["k"][-1], s_c_min["emin"][-1]),
                xytext=(s_c_min["m"] - 10, 3.2e-10),
                ha="right",
                fontsize=8.05,
                color="#236693",
                bbox=dict(boxstyle="square,pad=0.18", facecolor=P["panel_bg"], edgecolor="#236693", lw=0.65, alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#236693", lw=0.75, connectionstyle="arc3,rad=0.12"),
                zorder=8,
            )
        if s_c_max is not None:
            idx_c_min_best = int(np.argmin(s_c_max["emin"]))
            ax_min.annotate(
                f"Grossa ($m = {s_c_max['m']}$): ${_fmt_sci_tex(s_c_max['emin_end'], 2)}$",
                xy=(s_c_max["k"][idx_c_min_best], s_c_max["emin"][idx_c_min_best]),
                xytext=(m_global_max - 62, 1.8e-14),
                ha="right",
                fontsize=8.15,
                fontweight="bold",
                color=P["navy_deep"],
                bbox=dict(boxstyle="square,pad=0.18", facecolor=P["panel_bg"], edgecolor=P["navy_deep"], lw=0.65, alpha=0.96),
                arrowprops=dict(arrowstyle="->", color=P["navy_deep"], lw=0.80, connectionstyle="arc3,rad=0.10"),
                zorder=8,
            )

        # Anotações em (b) (lambda_max)
        if s_f_min is not None and s_f_max is not None and s_f_min["m"] < s_f_max["m"]:
            ax_max.annotate(
                f"Fina ($m = {s_f_min['m']}$): ${_fmt_sci_tex(s_f_min['emax_end'], 2)}$",
                xy=(s_f_min["k"][-1], s_f_min["emax"][-1]),
                xytext=(s_f_min["m"] + 12, 2.8e-4),
                ha="left",
                fontsize=8.05,
                color="#C85A40",
                bbox=dict(boxstyle="square,pad=0.18", facecolor=P["panel_bg"], edgecolor="#C85A40", lw=0.65, alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#C85A40", lw=0.75, connectionstyle="arc3,rad=-0.12"),
                zorder=8,
            )
        if s_f_max is not None:
            idx_f_fl = int(np.where(s_f_max["emax"] <= 2.2e-15)[0][0]) if np.any(s_f_max["emax"] <= 2.2e-15) else -1
            k_f_fl = int(s_f_max["k"][idx_f_fl])
            ax_max.annotate(
                f"Fina ($m = {s_f_max['m']}$):\n"
                f"${_fmt_sci_tex(s_f_max['emax_end'], 2)}$ ($k \\geq {k_f_fl}$)",
                xy=(k_f_fl, s_f_max["emax"][idx_f_fl]),
                xytext=(m_global_max + 2, 1.8e-9),
                ha="right",
                fontsize=8.1,
                fontweight="bold",
                color="#7D2311",
                bbox=dict(boxstyle="square,pad=0.18", facecolor=P["panel_bg"], edgecolor="#7D2311", lw=0.65, alpha=0.96),
                arrowprops=dict(arrowstyle="->", color="#7D2311", lw=0.80, connectionstyle="arc3,rad=-0.12"),
                zorder=8,
            )
        if s_c_max is not None:
            idx_c_fl = int(np.where(s_c_max["emax"] <= 2.2e-15)[0][0]) if np.any(s_c_max["emax"] <= 2.2e-15) else -1
            k_c_fl = int(s_c_max["k"][idx_c_fl])
            ax_max.annotate(
                f"Grossa:\nprecisão dupla\njá em $k = {k_c_fl}$",
                xy=(k_c_fl, s_c_max["emax"][idx_c_fl]),
                xytext=(k_c_fl + 8, 2.2e-12),
                ha="left",
                fontsize=8.0,
                fontweight="bold",
                color=P["navy_deep"],
                bbox=dict(boxstyle="square,pad=0.18", facecolor=P["panel_bg"], edgecolor=P["navy_deep"], lw=0.65, alpha=0.96),
                arrowprops=dict(arrowstyle="->", color=P["navy_deep"], lw=0.75, connectionstyle="arc3,rad=0.12"),
                zorder=8,
            )

        ax_min.set_ylabel(r"Erro relativo do valor de Ritz $|\theta^{(k)} - \lambda| / \lambda$", fontsize=10.0, color=P["ink_primary"], labelpad=6)
        set_crisp_title(ax_min, r"(a) Convergência de $\lambda_{\min}$ sob expansão de Krylov", fontsize=10.5, pad=8)
        set_crisp_title(ax_max, r"(b) Convergência de $\lambda_{\max}$ sob expansão de Krylov", fontsize=10.5, pad=8)

        leg = ax_max.legend(
            loc="upper right",
            frameon=True,
            fancybox=False,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            fontsize=8.6,
            borderpad=0.44,
            handlelength=2.4,
        )
        leg.get_frame().set_linewidth(0.75)

        fig.subplots_adjust(left=0.070, right=0.982, top=0.835, bottom=0.135, wspace=0.10)
        saved = save_result_figure(
            fig,
            output_stem=output_stem,
            save_formats=save_formats,
            dpi=300,
        )
        if show:
            plt.show()
        plt.close(fig)
        return saved


# Re-exporta as funções das seções 4.5 a 4.9 via `spectral_analysis` para conveniência no notebook
from .solver_synthesis import (  # noqa: E402, F401
    plot_spectral_sensitivity_courant_bathymetry,
    plot_cg_vs_pcg_jacobi_convergence,
    plot_cg_jacobi_ssor_convergence,
    plot_ssor_omega_sensitivity,
    plot_final_solvers_benchmark_bars,
    plot_final_solvers_isotime_tradeoff,
    plot_final_solvers_convergence_duality,
)


