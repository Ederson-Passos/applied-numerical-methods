"""
Visualizações científicas e diagnóstico hidrodinâmico estilo Edward Tufte
(monografias dos anos 80 e 90) para a Etapa 5 (Seção 5.6 — Reprodução numérica
de Casulli, 1990).

Todas as figuras são salvas automaticamente em `docs/computational_work/figures/results/`
nos formatos `.png` (300 DPI), `.svg` e `.pdf`.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, LogLocator
import matplotlib.patheffects as pe

from .style import (
    PALETTE_RESULTS as P,
    rc_tufte_context,
    save_result_figure,
    set_crisp_title,
    style_tufte_axes,
)


STAGE5_CASE_STYLES = {
    "Grossa — dt=60 s": {
        "color": P["navy_deep"],
        "ls": "-",
        "lw": 1.65,
        "label": r"Malha grossa ($40 \times 20$, $\Delta t = 60\ \mathrm{s}$)",
        "zorder": 4,
    },
    "Grossa — dt=360 s": {
        "color": P["teal_mid"],
        "ls": "--",
        "lw": 1.55,
        "label": r"Malha grossa ($40 \times 20$, $\Delta t = 360\ \mathrm{s}$)",
        "zorder": 3,
    },
    "Fina — dt=60 s": {
        "color": P["terracotta"],
        "ls": "-",
        "lw": 1.75,
        "label": r"Malha fina ($120 \times 60$, $\Delta t = 60\ \mathrm{s}$)",
        "zorder": 5,
    },
}


def _fmt_pt(val, decimals=2):
    return f"{float(val):.{decimals}f}".replace(".", ",")


def _fmt_pt_tex(val, decimals=2):
    return f"{float(val):.{decimals}f}".replace(".", "{,}")


def _pt_tick(decimals=2):
    return FuncFormatter(lambda v, _: _fmt_pt(v, decimals))


def _crisp_text(ax, x, y, s, color="#11161C", stroke=0.10, **kwargs):
    t = ax.text(x, y, s, color=color, **kwargs)
    if stroke > 0:
        t.set_path_effects([pe.withStroke(linewidth=stroke, foreground=color)])
    return t


def _add_header(fig, title, subtitle, x=0.058, y_title=0.968, y_sub=0.935):
    t_obj = fig.text(
        x, y_title, title,
        fontsize=12.3, fontweight="bold", color=P["ink_primary"], ha="left", va="top",
    )
    t_obj.set_path_effects([pe.withStroke(linewidth=0.15, foreground=P["ink_primary"])])
    fig.text(
        x, y_sub, subtitle,
        fontsize=9.15, color=P["ink_muted"], ha="left", va="top",
    )


def _cell_centered_velocity(u, v):
    u_c = 0.5 * (u[:, :-1] + u[:, 1:])
    v_c = 0.5 * (v[:-1, :] + v[1:, :])
    return u_c, v_c


# ==============================================================================
# DIAGNÓSTICO DE CICLO PERIÓDICO PASSO A PASSO (A PARTIR DO ESTADO EM t = 120 h)
# ==============================================================================
def analyze_periodic_depth_cycle(
    grid,
    final_state,
    step_fn,
    dt=60.0,
    tau=15.0,
    amplitude=0.4,
    period=12.0 * 3600.0,
    Cz=80.0,
    g=9.81,
    solver_tol=1e-10,
):
    """
    Integra um ciclo periódico M2 adicional (12 h, a partir de t = 120 h)
    registrando a cada passo temporal (60 s) H_min global, H_min regional
    (fronteira oeste, interface canal-plataforma e interior) e a trajetória
    espacial (x_min, y_min).
    """
    n_steps = int(round(period / dt))
    state = {k: np.asarray(v, dtype=np.float64).copy() for k, v in final_state.items()}
    Xc, Yc = grid["Xc"], grid["Yc"]
    y_center = 0.5 * float(grid["Ny"] * grid["dy"])

    shelf_mask = ~grid["channel_mask"]
    ch_mask = grid["channel_mask"]

    west_shelf_mask = shelf_mask & (Xc <= 450.0)
    interface_mask = shelf_mask & ((np.abs(Yc - 1350.0) <= 300.0) | (np.abs(Yc - 1650.0) <= 300.0))
    interface_east_mask = interface_mask & (Xc > 450.0)
    interior_shelf_mask = shelf_mask & (~west_shelf_mask) & (~interface_mask)

    rows = []
    best_min_val = np.inf
    snap_global_min = None
    snap_delayed_shelf = None
    target_delayed_h = 9.75

    for step in range(0, n_steps + 1):
        phase_s = step * dt
        phase_h = phase_s / 3600.0
        t_abs = 120.0 * 3600.0 + phase_s
        eta_west_val = float(amplitude * np.sin(2.0 * np.pi * t_abs / period))

        depth = grid["h"] + state["eta"]
        j_min, i_min = np.unravel_index(np.argmin(depth), depth.shape)
        d_min = float(depth[j_min, i_min])
        x_m = float(Xc[j_min, i_min])
        y_m = float(Yc[j_min, y_min_idx := i_min] if False else Yc[j_min, i_min])
        dy_center = abs(y_m - y_center)

        if west_shelf_mask[j_min, i_min]:
            zone = "Fronteira oeste (quina boca-plataforma)"
        elif interface_east_mask[j_min, i_min]:
            zone = "Interface canal-plataforma (leste)"
        else:
            zone = "Plataforma rasa externa/interna"

        rows.append({
            "step": step,
            "phase_h": phase_h,
            "eta_west": eta_west_val,
            "H_min_global": d_min,
            "H_min_west": float(np.min(depth[west_shelf_mask])),
            "H_min_interface": float(np.min(depth[interface_east_mask])),
            "H_min_interior": float(np.min(depth[interior_shelf_mask])),
            "H_min_channel": float(np.min(depth[ch_mask])),
            "x_min_m": x_m,
            "y_min_m": y_m,
            "dist_channel_axis_m": dy_center,
            "zone": zone,
        })

        if d_min < best_min_val:
            best_min_val = d_min
            snap_global_min = {
                "phase_h": phase_h,
                "eta_west": eta_west_val,
                "eta": state["eta"].copy(),
                "u": state["u"].copy(),
                "v": state["v"].copy(),
                "depth": depth.copy(),
                "x_min_m": x_m,
                "y_min_m": y_m,
                "H_min": d_min,
            }

        if snap_delayed_shelf is None or abs(phase_h - target_delayed_h) < abs(snap_delayed_shelf["phase_h"] - target_delayed_h):
            snap_delayed_shelf = {
                "phase_h": phase_h,
                "eta_west": eta_west_val,
                "eta": state["eta"].copy(),
                "u": state["u"].copy(),
                "v": state["v"].copy(),
                "depth": depth.copy(),
            }

        if step < n_steps:
            res = step_fn(
                grid,
                state,
                t=t_abs,
                dt=dt,
                tau=tau,
                solver_tol=solver_tol,
                amplitude=amplitude,
                period=period,
                Cz=Cz,
                g=g,
            )
            state = res["state"]

    df_cycle = pd.DataFrame(rows)
    return {
        "df_cycle": df_cycle,
        "snap_global_min": snap_global_min,
        "snap_delayed_shelf": snap_delayed_shelf,
    }


def build_periodic_phase_summary_table(diag_fine):
    """
    Constrói tabela enxuta das fases representativas do ciclo periódico de 12 h
    na malha fina (corrigindo a amostragem anterior que caía apenas em eta_oeste = 0).
    """
    df = diag_fine["df_cycle"]
    target_phases = [
        (0.0, "Meia-maré de enchente"),
        (3.0, "Preamar na fronteira"),
        (6.0, "Meia-maré de vazante"),
        (8.0, "Vazante avançada"),
        (float(diag_fine["snap_global_min"]["phase_h"]), "Baixa-mar (mínimo global)"),
        (9.75, "Início da enchente (atraso na plataforma)"),
        (11.0, "Enchente intermediária"),
    ]
    records = []
    for ph, desc in target_phases:
        idx = (df["phase_h"] - ph).abs().idxmin()
        r = df.loc[idx]
        records.append({
            "Fase no ciclo (h)": round(float(r["phase_h"]), 2),
            "Estágio da maré": desc,
            "eta_oeste (m)": round(float(r["eta_west"]), 4),
            "H_min global (m)": round(float(r["H_min_global"]), 5),
            "H_min fronteira oeste (m)": round(float(r["H_min_west"]), 5),
            "H_min interface leste (m)": round(float(r["H_min_interface"]), 5),
            "H_min interior plat. (m)": round(float(r["H_min_interior"]), 5),
            "x_min (m)": round(float(r["x_min_m"]), 1),
            "|y_min - 1500| (m)": round(float(r["dist_channel_axis_m"]), 1),
            "Região do mínimo": str(r["zone"]),
        })
    return pd.DataFrame(records)


# ==============================================================================
# 1. EVOLUÇÃO HIDRODINÂMICA (120 h + DETALHE DO 10º CICLO PERIÓDICO)
# ==============================================================================
def plot_stage5_hydrodynamic_history(
    casulli_results,
    output_stem="casulli_stage5_hydrodynamic_history",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    with plt.rc_context(rc_tufte_context()):
        fig, axes = plt.subplots(
            3, 2,
            figsize=(12.9, 7.6),
            gridspec_kw={"width_ratios": [1.85, 1.0], "wspace": 0.14, "hspace": 0.34},
        )
        fig.subplots_adjust(left=0.068, right=0.982, bottom=0.088, top=0.825)

        _add_header(
            fig,
            r"Evolução Hidrodinâmica em Dez Ciclos de Maré $\mathrm{M}_2$ ($0\text{–}120\ \mathrm{h}$) e Regime Periódico",
            r"Comparação entre malha grossa ($\Delta t = 60\ \mathrm{s}$ e $360\ \mathrm{s}$) e malha fina ($\Delta t = 60\ \mathrm{s}$): partida do repouso e detalhe do 10º ciclo ($108\text{–}120\ \mathrm{h}$)",
        )

        row_configs = [
            ("u_max", r"$\max |u|$ ($\mathrm{m/s}$)", (0.0, 1.30), "(a) Velocidade longitudinal máxima ($0\\text{–}120\\ \\mathrm{h}$)", "(b) Detalhe do 10º ciclo ($108\\text{–}120\\ \\mathrm{h}$)"),
            ("v_max", r"$\max |v|$ ($\mathrm{m/s}$)", (0.0, 0.74), "(c) Velocidade transversal máxima ($0\\text{–}120\\ \\mathrm{h}$)", "(d) Detalhe do 10º ciclo ($108\\text{–}120\\ \\mathrm{h}$)"),
            ("depth_min", r"$H_{\min}$ ($\mathrm{m}$)", (-0.02, 1.04), "(e) Profundidade total mínima ($0\\text{–}120\\ \\mathrm{h}$)", "(f) Fase da depleção no 10º ciclo ($108\\text{–}120\\ \\mathrm{h}$)"),
        ]

        for r_idx, (col_name, ylabel, ylims, t_left, t_right) in enumerate(row_configs):
            ax_l = axes[r_idx, 0]
            ax_r = axes[r_idx, 1]

            for ax in (ax_l, ax_r):
                style_tufte_axes(ax, grid=True)
                ax.set_ylim(*ylims)
                ax.yaxis.set_major_formatter(_pt_tick(2))

            ax_l.set_xlim(0.0, 120.0)
            ax_l.set_xticks(np.arange(0, 121, 12))
            ax_r.set_xlim(108.0, 120.0)
            ax_r.set_xticks([108, 111, 114, 117, 120])
            ax_r.set_yticklabels([])

            if r_idx < 2:
                ax_l.set_xticklabels([])
                ax_r.set_xticklabels([])
            else:
                ax_l.set_xlabel("Tempo físico acumulado ($t$, horas — marcas a cada ciclo de $12\\ \\mathrm{h}$)", fontsize=9.2, color=P["ink_secondary"], labelpad=6)
                ax_r.set_xlabel("Tempo no 10º ciclo ($t$, horas)", fontsize=9.2, color=P["ink_secondary"], labelpad=6)

            ax_l.set_ylabel(ylabel, fontsize=9.4, color=P["ink_secondary"])
            set_crisp_title(ax_l, t_left, fontsize=9.8)
            set_crisp_title(ax_r, t_right, fontsize=9.8)

            ax_l.axvspan(108.0, 120.0, color="#EDE7DC", alpha=0.45, zorder=0)

            for key in ("Grossa — dt=360 s", "Grossa — dt=60 s", "Fina — dt=60 s"):
                if key not in casulli_results:
                    continue
                st = STAGE5_CASE_STYLES[key]
                hist = casulli_results[key]["history"]
                t_h = hist["time_h"].to_numpy(dtype=float)
                y_v = hist[col_name].to_numpy(dtype=float)

                ax_l.plot(
                    t_h, y_v,
                    color=st["color"], ls=st["ls"], lw=st["lw"] * 0.85,
                    label=st["label"] if r_idx == 0 else None,
                    zorder=st["zorder"],
                )

                mask_10 = t_h >= 107.9
                ax_r.plot(
                    t_h[mask_10], y_v[mask_10],
                    color=st["color"], ls=st["ls"], lw=st["lw"] * 1.15,
                    zorder=st["zorder"],
                )

            if col_name == "depth_min":
                t_ref = np.linspace(108.0, 120.0, 241)
                h_hydro = 0.5 + 0.4 * np.sin(2.0 * np.pi * t_ref / 12.0)
                ax_r.plot(
                    t_ref, h_hydro,
                    color=P["amber_acc"], ls=":", lw=1.25,
                    zorder=2,
                )
                ax_r.axvline(117.0, color=P["ink_muted"], ls=":", lw=0.85, alpha=0.7, zorder=1)
                _crisp_text(
                    ax_r, 116.82, 0.96,
                    "Baixa-mar\n($t = 117\\ \\mathrm{h}$)",
                    color=P["ink_muted"], fontsize=7.6, ha="right", va="top",
                )
                ax_r.annotate(
                    r"$H_{\min} = 0{,}076\ \mathrm{m}$",
                    xy=(116.97, 0.076),
                    xytext=(113.8, 0.085),
                    fontsize=7.95,
                    fontweight="bold",
                    color=P["terracotta"],
                    ha="right",
                    va="center",
                    arrowprops=dict(arrowstyle="->", color=P["terracotta"], lw=0.85),
                )
                _crisp_text(
                    ax_r, 111.0, 0.93,
                    r"$0{,}5 + \eta_{\mathrm{oeste}}(t)$",
                    color=P["amber_acc"], fontsize=7.6, ha="center", va="bottom",
                )

        leg = axes[0, 0].legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.20),
            ncol=3,
            frameon=True,
            fancybox=False,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            fontsize=8.35,
            handlelength=2.6,
            columnspacing=1.6,
        )
        leg.get_frame().set_linewidth(0.75)

        saved = save_result_figure(fig, output_stem=output_stem, save_formats=save_formats, dpi=300)
        if show:
            plt.show()
        plt.close(fig)
        return saved


# ==============================================================================
# 2. DESEMPENHO DO SOLVER PCG-JACOBI E CONSERVAÇÃO DISCRETA DE MASSA
# ==============================================================================
def plot_stage5_solver_and_conservation(
    casulli_results,
    output_stem="casulli_stage5_solver_and_conservation",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    with plt.rc_context(rc_tufte_context()):
        fig, axes = plt.subplots(
            3, 1,
            figsize=(12.6, 7.3),
            sharex=True,
            gridspec_kw={"hspace": 0.32},
        )
        fig.subplots_adjust(left=0.075, right=0.982, bottom=0.088, top=0.820)

        _add_header(
            fig,
            r"Desempenho do Solver Linear (PCG-Jacobi) e Conservação Discreta de Massa ($0\text{–}120\ \mathrm{h}$)",
            r"Modulação periódica do esforço iterativo pelo estado hidrodinâmico $H(x,y,t)$ e verificação passo a passo da continuidade local e global",
        )

        for ax in axes:
            style_tufte_axes(ax, grid=True)
            ax.set_xlim(0.0, 120.0)
            ax.set_xticks(np.arange(0, 121, 12))

        for key in ("Grossa — dt=360 s", "Grossa — dt=60 s", "Fina — dt=60 s"):
            if key not in casulli_results:
                continue
            st = STAGE5_CASE_STYLES[key]
            hist = casulli_results[key]["history"]
            t_h = hist["time_h"].to_numpy(dtype=float)

            axes[0].plot(
                t_h, hist["cg_iterations"].to_numpy(dtype=float),
                color=st["color"], ls=st["ls"], lw=1.35,
                label=st["label"], zorder=st["zorder"],
            )
            axes[1].plot(
                t_h, np.maximum(hist["continuity_inf"].to_numpy(dtype=float), 1e-16),
                color=st["color"], ls=st["ls"], lw=1.15,
                zorder=st["zorder"],
            )
            axes[2].plot(
                t_h, np.maximum(hist["mass_error_relative"].to_numpy(dtype=float), 1e-16),
                color=st["color"], ls=st["ls"], lw=1.05, alpha=0.88,
                zorder=st["zorder"],
            )

        set_crisp_title(axes[0], r"(a) Iterações por passo temporal do PCG-Jacobi (tolerância $10^{-10}$, aquecimento por $\eta^k$)", fontsize=9.9)
        set_crisp_title(axes[1], r"(b) Resíduo máximo local da continuidade discreta $\|\eta^{k+1} - \eta^k + \Delta t\,\nabla\cdot\mathbf{q}\|_{\infty}$", fontsize=9.9)
        set_crisp_title(axes[2], r"(c) Erro relativo instantâneo do balanço global de volume na bacia", fontsize=9.9)

        axes[0].set_ylim(25, 206)
        axes[0].set_ylabel("Iterações", fontsize=9.4, color=P["ink_secondary"])

        # Cotas posicionadas nas faixas horizontais livres (acima de 180, entre 62 e 85, e abaixo de 36)
        pill_it = dict(boxstyle="square,pad=0.08", facecolor=P["panel_bg"], edgecolor="none", alpha=0.88)
        for key, y_off in [("Fina — dt=60 s", 185), ("Grossa — dt=360 s", 70), ("Grossa — dt=60 s", 58)]:
            if key in casulli_results:
                m_it = float(casulli_results[key]["history"]["cg_iterations"].mean())
                x_pos = 119.2 if key != "Grossa — dt=60 s" else 107.0
                _crisp_text(
                    axes[0], x_pos, y_off,
                    f"média: {_fmt_pt(m_it, 1)} iter",
                    color=STAGE5_CASE_STYLES[key]["color"],
                    fontsize=7.85, fontweight="bold", ha="right", va="bottom",
                    bbox=pill_it,
                )

        axes[1].set_yscale("log")
        axes[1].set_ylim(5e-13, 3e-8)
        axes[1].yaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
        axes[1].set_ylabel("Resíduo (m)", fontsize=9.4, color=P["ink_secondary"])

        axes[2].set_yscale("log")
        axes[2].set_ylim(1e-16, 4e-6)
        axes[2].yaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
        axes[2].set_ylabel("Erro relativo", fontsize=9.4, color=P["ink_secondary"])
        axes[2].set_xlabel("Tempo físico acumulado ($t$, horas — marcas a cada ciclo de $12\\ \\mathrm{h}$)", fontsize=9.3, color=P["ink_secondary"], labelpad=6)

        leg = axes[0].legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.22),
            ncol=3,
            frameon=True,
            fancybox=False,
            facecolor=P["legend_bg"],
            edgecolor=P["ink_secondary"],
            fontsize=8.35,
            handlelength=2.6,
            columnspacing=1.6,
        )
        leg.get_frame().set_linewidth(0.75)

        saved = save_result_figure(fig, output_stem=output_stem, save_formats=save_formats, dpi=300)
        if show:
            plt.show()
        plt.close(fig)
        return saved


# ==============================================================================
# 3. EVOLUÇÃO ESPACIAL DA SUPERFÍCIE LIVRE (DESVIO HIDRODINÂMICO + CIRCULAÇÃO)
# ==============================================================================
def plot_stage5_surface_evolution_cycle(
    grid_fine,
    result_fine,
    output_stem="casulli_stage5_fine_surface_evolution",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Plota a estrutura espacial da superfície livre no 10º ciclo periódico através
    da anomalia espacial Delta eta(x,y,t) = [eta(x,y,t) - eta_oeste(t)] em centímetros,
    acompanhada da cota absoluta eta_oeste(t) e dos vetores de circulação (u, v).
    Isso evita que a variação uniforme de ±40 cm da maré mascare os gradientes
    espaciais de 2 a 6,5 cm que governam o escoamento e a reflexão na parede leste.
    """
    snaps = result_fine["snapshots"]
    period = 12.0 * 3600.0
    amp = 0.4

    phase_specs = [
        (111.0, r"(a) Preamar ($t = 111\ \mathrm{h}$, $\tau_{\phi} = 3\ \mathrm{h}$, $\eta_{\mathrm{oeste}} = +0{,}40\ \mathrm{m}$)"),
        (114.0, r"(b) Meia-vazante ($t = 114\ \mathrm{h}$, $\tau_{\phi} = 6\ \mathrm{h}$, $\eta_{\mathrm{oeste}} = 0{,}00\ \mathrm{m}$)"),
        (117.0, r"(c) Baixa-mar ($t = 117\ \mathrm{h}$, $\tau_{\phi} = 9\ \mathrm{h}$, $\eta_{\mathrm{oeste}} = -0{,}40\ \mathrm{m}$)"),
        (120.0, r"(d) Meia-enchente ($t = 120\ \mathrm{h}$, $\tau_{\phi} = 12\ \mathrm{h}$, $\eta_{\mathrm{oeste}} = 0{,}00\ \mathrm{m}$)"),
    ]

    chosen = []
    for th, title in phase_specs:
        s = min(snaps, key=lambda item: abs(item["time"] / 3600.0 - th))
        eta_w = float(amp * np.sin(2.0 * np.pi * s["time"] / period))
        chosen.append((s, eta_w, title))

    d_eta_cmap = LinearSegmentedColormap.from_list(
        "tufte_deta_cm",
        [
            P["terracotta"],
            "#C87457",
            P["ebb_fill"],
            "#FAF8F3",
            P["water_fill"],
            "#5B94B6",
            P["navy_deep"],
        ],
        N=256,
    )
    levels_cm = np.linspace(-6.5, 6.5, 27)

    X_km = grid_fine["Xc"] / 1000.0
    Y_km = grid_fine["Yc"] / 1000.0

    with plt.rc_context(rc_tufte_context()):
        fig, axes = plt.subplots(
            2, 2,
            figsize=(12.9, 6.55),
            sharex=True,
            sharey=True,
            gridspec_kw={"wspace": 0.10, "hspace": 0.28},
        )
        fig.subplots_adjust(left=0.062, right=0.892, bottom=0.105, top=0.825)

        _add_header(
            fig,
            r"Gradiente Espacial da Superfície Livre $\Delta\eta = \eta(x,y,t) - \eta_{\mathrm{oeste}}(t)$ e Circulação no 10º Ciclo ($120 \times 60$)",
            r"Anomalia espacial em centímetros em relação à cota prescrita na fronteira aberta: evidencia a reflexão na parede leste e a drenagem canal-plataforma",
        )

        mappable = None
        step_x, step_y = 8, 5

        for idx, (ax, (snap, eta_w, title)) in enumerate(zip(axes.ravel(), chosen)):
            eta = snap["eta"]
            d_eta_cm = (eta - eta_w) * 100.0
            u_c, v_c = _cell_centered_velocity(snap["u"], snap["v"])

            mappable = ax.contourf(
                X_km, Y_km, d_eta_cm,
                levels=levels_cm, cmap=d_eta_cmap, extend="both", zorder=1,
            )
            ax.contour(
                X_km, Y_km, d_eta_cm,
                levels=np.arange(-6.0, 6.1, 1.0),
                colors=P["ink_secondary"], linewidths=0.45, alpha=0.48, zorder=2,
            )

            for y_bank in (1.35, 1.65):
                ax.axhline(y_bank, color=P["ink_primary"], ls="--", lw=0.65, alpha=0.55, zorder=3)
            ax.plot([0.0, 0.0], [1.35, 1.65], color=P["amber_acc"], lw=2.8, solid_capstyle="butt", zorder=5)

            spd = np.hypot(u_c, v_c)
            if np.max(spd) > 1e-3:
                ax.quiver(
                    X_km[2::step_y, 3::step_x],
                    Y_km[2::step_y, 3::step_x],
                    u_c[2::step_y, 3::step_x],
                    v_c[2::step_y, 3::step_x],
                    color=P["ink_primary"],
                    alpha=0.72,
                    scale=7.5,
                    width=0.0024,
                    headwidth=3.6,
                    zorder=4,
                )

            style_tufte_axes(ax, grid=False)
            ax.set_aspect("equal")
            ax.set_xlim(0.0, 6.0)
            ax.set_ylim(0.0, 3.0)
            ax.xaxis.set_major_formatter(_pt_tick(1))
            ax.yaxis.set_major_formatter(_pt_tick(1))
            set_crisp_title(ax, title, fontsize=9.4, pad=6)

            eta_min_v, eta_max_v = float(np.min(eta)), float(np.max(eta))
            _crisp_text(
                ax, 5.88, 2.86,
                rf"$\eta \in [{_fmt_pt_tex(eta_min_v, 3)};\ {_fmt_pt_tex(eta_max_v, 3)}]\ \mathrm{{m}}$",
                color=P["ink_primary"], fontsize=7.5, ha="right", va="top",
                bbox=dict(boxstyle="square,pad=0.14", facecolor=P["panel_bg"], edgecolor=P["grid_line"], lw=0.55, alpha=0.92),
                zorder=6,
            )

            if idx >= 2:
                ax.set_xlabel("Posição longitudinal $x$ (km)", fontsize=9.2, color=P["ink_secondary"])
            if idx % 2 == 0:
                ax.set_ylabel("Posição transversal $y$ (km)", fontsize=9.2, color=P["ink_secondary"])

        cax = fig.add_axes([0.910, 0.115, 0.016, 0.695])
        cbar = fig.colorbar(mappable, cax=cax)
        cbar.set_ticks([-6, -4, -2, 0, 2, 4, 6])
        cbar.ax.yaxis.set_major_formatter(_pt_tick(1))
        cbar.ax.tick_params(labelsize=8.3, colors=P["ink_secondary"], direction="out", length=3.2)
        cbar.outline.set_edgecolor(P["ink_secondary"])
        cbar.outline.set_linewidth(0.80)
        cbar.set_label(r"Desvio espacial $\Delta\eta = \eta - \eta_{\mathrm{oeste}}$ (cm)", fontsize=9.3, color=P["ink_secondary"], labelpad=8)

        saved = save_result_figure(fig, output_stem=output_stem, save_formats=save_formats, dpi=300)
        if show:
            plt.show()
        plt.close(fig)
        return saved


# ==============================================================================
# 4. PROFUNDIDADE TOTAL H(x, y, t) COM ESCALA ESTRATIFICADA
# ==============================================================================
def plot_stage5_total_depth_phases(
    grid_fine,
    result_fine,
    output_stem="casulli_stage5_fine_total_depth",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    snaps = result_fine["snapshots"]
    phase_specs = [
        (111.0, r"(a) Preamar ($t = 111\ \mathrm{h}$, $\tau_{\phi} = 3\ \mathrm{h}$)"),
        (114.0, r"(b) Meia-vazante ($t = 114\ \mathrm{h}$, $\tau_{\phi} = 6\ \mathrm{h}$)"),
        (117.0, r"(c) Baixa-mar ($t = 117\ \mathrm{h}$, $\tau_{\phi} = 9\ \mathrm{h}$)"),
        (120.0, r"(d) Meia-enchente ($t = 120\ \mathrm{h}$, $\tau_{\phi} = 12\ \mathrm{h}$)"),
    ]

    chosen = []
    for th, title in phase_specs:
        s = min(snaps, key=lambda item: abs(item["time"] / 3600.0 - th))
        chosen.append((s, title))

    depth_levels = np.array([
        0.07, 0.082, 0.095, 0.115, 0.16, 0.30, 0.48, 0.52, 0.70, 0.89, 0.94, 4.50, 5.50
    ])
    band_colors = [
        "#7A1F12",  # 0,070 - 0,082 m: depleção extrema (interface leste na baixa-mar)
        "#A33B20",  # 0,082 - 0,095 m: depleção severa (canal-plataforma / cantos)
        "#C46538",  # 0,095 - 0,115 m: plataforma em baixa-mar (boca oeste e interior)
        "#DA9658",  # 0,115 - 0,160 m
        "#E7C28D",  # 0,160 - 0,300 m
        "#F0E3C4",  # 0,300 - 0,480 m
        "#F6F2E7",  # 0,480 - 0,520 m: em torno do repouso (0,50 m)
        "#D4E5EE",  # 0,520 - 0,700 m
        "#A9CDE1",  # 0,700 - 0,890 m
        "#78AECB",  # 0,890 - 0,940 m: amplificação de preamar na plataforma leste
        "#2D6C8E",  # 0,940 - 4,500 m
        P["navy_deep"],  # 4,500 - 5,500 m: canal central profundo
    ]
    depth_cmap = LinearSegmentedColormap.from_list("tufte_depth_bands", band_colors, N=len(band_colors))
    depth_norm = BoundaryNorm(depth_levels, ncolors=len(band_colors), clip=True)

    X_km = grid_fine["Xc"] / 1000.0
    Y_km = grid_fine["Yc"] / 1000.0

    with plt.rc_context(rc_tufte_context()):
        fig, axes = plt.subplots(
            2, 2,
            figsize=(12.9, 6.55),
            sharex=True,
            sharey=True,
            gridspec_kw={"wspace": 0.10, "hspace": 0.28},
        )
        fig.subplots_adjust(left=0.062, right=0.892, bottom=0.105, top=0.825)

        _add_header(
            fig,
            r"Distribuição Espacial da Profundidade Total $H(x,y,t) = h(x,y) + \eta(x,y,t)$ no 10º Ciclo (Malha $120 \times 60$)",
            r"Escala estratificada destacando o adelgaçamento na plataforma rasa ($0{,}076\ \mathrm{m}$ na baixa-mar) e a posição simétrica de $H_{\min}$",
        )

        mappable = None
        for idx, (ax, (snap, title)) in enumerate(zip(axes.ravel(), chosen)):
            depth = grid_fine["h"] + snap["eta"]
            mappable = ax.pcolormesh(
                X_km, Y_km, depth,
                cmap=depth_cmap, norm=depth_norm, shading="nearest", zorder=1,
            )

            for y_bank in (1.35, 1.65):
                ax.axhline(y_bank, color=P["panel_bg"], ls="--", lw=0.60, alpha=0.75, zorder=2)
            ax.plot([0.0, 0.0], [1.35, 1.65], color=P["amber_acc"], lw=2.8, solid_capstyle="butt", zorder=4)

            d_min = float(np.min(depth))
            min_mask = np.abs(depth - d_min) <= 1e-6
            js, is_ = np.where(min_mask)
            y_vals = Y_km[js, is_]
            x_vals = X_km[js, is_]
            pts = []
            south_idx = np.where(y_vals < 1.5)[0]
            north_idx = np.where(y_vals >= 1.5)[0]
            if len(south_idx) > 0:
                pts.append((float(x_vals[south_idx[0]]), float(y_vals[south_idx[0]])))
            if len(north_idx) > 0:
                pts.append((float(x_vals[north_idx[0]]), float(y_vals[north_idx[0]])))

            for px, py in pts:
                ax.plot(
                    px, py,
                    marker="o", markersize=6.8,
                    markerfacecolor="none", markeredgecolor="#FAF8F3", markeredgewidth=2.1,
                    clip_on=False, zorder=5,
                )
                ax.plot(
                    px, py,
                    marker="o", markersize=6.4,
                    markerfacecolor="none", markeredgecolor=P["ink_primary"], markeredgewidth=1.15,
                    clip_on=False, zorder=6,
                )

            style_tufte_axes(ax, grid=False)
            ax.set_aspect("equal")
            ax.set_xlim(0.0, 6.0)
            ax.set_ylim(0.0, 3.0)
            ax.xaxis.set_major_formatter(_pt_tick(1))
            ax.yaxis.set_major_formatter(_pt_tick(1))
            set_crisp_title(ax, f"{title} — $H_{{\\min}} = {_fmt_pt_tex(d_min, 3)}\\ \\mathrm{{m}}$", fontsize=9.4, pad=6)

            x_rep = pts[0][0] if pts else 0.0
            loc_str = "interface oeste" if x_rep < 0.5 else "interface leste"
            _crisp_text(
                ax, 5.88, 2.86,
                f"mínimo em x = {_fmt_pt(x_rep, 2)} km ({loc_str})",
                color=P["ink_primary"], fontsize=7.5, ha="right", va="top",
                bbox=dict(boxstyle="square,pad=0.14", facecolor=P["panel_bg"], edgecolor=P["grid_line"], lw=0.55, alpha=0.92),
                zorder=7,
            )

            if idx >= 2:
                ax.set_xlabel("Posição longitudinal $x$ (km)", fontsize=9.2, color=P["ink_secondary"])
            if idx % 2 == 0:
                ax.set_ylabel("Posição transversal $y$ (km)", fontsize=9.2, color=P["ink_secondary"])

        cax = fig.add_axes([0.910, 0.115, 0.017, 0.695])
        cbar = fig.colorbar(mappable, cax=cax, ticks=depth_levels, spacing="uniform")
        cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _fmt_pt(v, 3 if v < 0.12 else 2)))
        cbar.ax.tick_params(labelsize=8.0, colors=P["ink_secondary"], direction="out", length=3.2)
        cbar.outline.set_edgecolor(P["ink_secondary"])
        cbar.outline.set_linewidth(0.80)
        cbar.set_label(r"Profundidade total $H = h + \eta$ (m — escala estratificada)", fontsize=9.3, color=P["ink_secondary"], labelpad=8)

        saved = save_result_figure(fig, output_stem=output_stem, save_formats=save_formats, dpi=300)
        if show:
            plt.show()
        plt.close(fig)
        return saved


# ==============================================================================
# 5. DIAGNÓSTICO ESPAÇO-TEMPORAL DE H_min: ONDE, EM QUE FASE E COMO SE DESLOCA
# ==============================================================================
def plot_stage5_minimum_depth_diagnostics(
    grid_fine,
    diag_fine,
    diag_coarse=None,
    output_stem="casulli_stage5_minimum_depth_diagnostics",
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    df_f = diag_fine["df_cycle"]
    snap_min = diag_fine["snap_global_min"]
    snap_del = diag_fine["snap_delayed_shelf"]

    ph = df_f["phase_h"].to_numpy(dtype=float)

    with plt.rc_context(rc_tufte_context()):
        fig, axes = plt.subplots(
            2, 2,
            figsize=(13.1, 7.90),
            gridspec_kw={"wspace": 0.19, "hspace": 0.37},
        )
        fig.subplots_adjust(left=0.068, right=0.982, bottom=0.088, top=0.835)

        _add_header(
            fig,
            r"Diagnóstico Espaço-Temporal da Redução de Profundidade em Regime Periódico ($\Delta t = 60\ \mathrm{s}$)",
            r"Decomposição regional (fronteira aberta, interface canal-plataforma e interior), fase da maré e migração em três estágios de $(x_{\min}, y_{\min})$",
        )

        ax_reg = axes[0, 0]
        ax_mig = axes[0, 1]
        ax_lon = axes[1, 0]
        ax_lat = axes[1, 1]

        for ax in (ax_reg, ax_mig, ax_lon, ax_lat):
            style_tufte_axes(ax, grid=True)

        # ------------------------------------------------------------------
        # PAINEL (a): H_min por zona física vs. fase da maré tau_phi in [0, 12] h
        # ------------------------------------------------------------------
        set_crisp_title(ax_reg, r"(a) Profundidade mínima por zona física e fase no ciclo $\mathrm{M}_2$", fontsize=9.85)
        ax_reg.set_xlim(0.0, 12.0)
        ax_reg.set_xticks([0, 3, 6, 9, 12])
        ax_reg.set_xticklabels(["0\n(enchente)", "3\n(preamar)", "6\n(vazante)", "9\n(baixa-mar)", "12\n(enchente)"])
        ax_reg.set_ylim(0.01, 0.98)
        ax_reg.yaxis.set_major_formatter(_pt_tick(2))
        ax_reg.set_ylabel(r"Profundidade mínima regional $H_{\min}$ (m)", fontsize=9.3, color=P["ink_secondary"])

        ax_reg.axvspan(8.35, 10.4, color="#EDE7DC", alpha=0.55, zorder=0)
        ax_reg.axvline(9.0, color=P["ink_muted"], ls=":", lw=0.85, zorder=1)

        ax_reg.plot(
            ph, 0.5 + df_f["eta_west"].to_numpy(dtype=float),
            color=P["amber_acc"], ls=":", lw=1.25,
            label=r"Ref. fronteira ($0{,}50 + \eta_{\mathrm{oeste}}$)", zorder=2,
        )
        ax_reg.plot(
            ph, df_f["H_min_west"].to_numpy(dtype=float),
            color=P["navy_deep"], ls="--", lw=1.75,
            label=r"Fronteira aberta oeste ($x \leq 450\ \mathrm{m}$)", zorder=3,
        )
        ax_reg.plot(
            ph, df_f["H_min_interior"].to_numpy(dtype=float),
            color=P["teal_mid"], ls="-.", lw=1.85,
            label=r"Interior / bordas da plataforma", zorder=4,
        )
        ax_reg.plot(
            ph, df_f["H_min_interface"].to_numpy(dtype=float),
            color=P["terracotta"], ls="-", lw=2.10,
            label=r"Interface canal-plataforma (leste)", zorder=5,
        )

        ph_g = float(snap_min["phase_h"])
        hm_g = float(snap_min["H_min"])
        idx_int = int(df_f["H_min_interior"].idxmin())
        ph_i = float(df_f.loc[idx_int, "phase_h"])
        hm_i = float(df_f.loc[idx_int, "H_min_interior"])

        ax_reg.plot(ph_g, hm_g, marker="o", ms=5.8, mfc=P["terracotta"], mec=P["panel_bg"], mew=1.0, zorder=6)
        ax_reg.plot(ph_i, hm_i, marker="^", ms=6.2, mfc=P["teal_mid"], mec=P["panel_bg"], mew=1.0, zorder=6)

        ax_reg.annotate(
            f"Mín. global: {_fmt_pt(hm_g, 4)} m " + rf"($\tau_\phi = {_fmt_pt_tex(ph_g, 2)}$ h)",
            xy=(ph_g, hm_g),
            xytext=(3.95, 0.076),
            fontsize=7.75,
            fontweight="bold",
            color=P["terracotta"],
            ha="left",
            va="center",
            arrowprops=dict(arrowstyle="->", color=P["terracotta"], lw=0.80),
        )
        ax_reg.annotate(
            f"Interior: {_fmt_pt(hm_i, 4)} m\n" + r"(atraso $+0{,}75$ h)",
            xy=(ph_i, hm_i),
            xytext=(8.90, 0.48),
            fontsize=7.65,
            color=P["teal_mid"],
            ha="center",
            va="bottom",
            arrowprops=dict(arrowstyle="->", color=P["teal_mid"], lw=0.80, connectionstyle="arc3,rad=-0.12"),
        )

        leg_a = ax_reg.legend(
            loc="lower left", bbox_to_anchor=(0.015, 0.12),
            frameon=True, fancybox=False,
            facecolor=P["legend_bg"], edgecolor=P["ink_secondary"], fontsize=7.6, handlelength=2.2,
        )
        leg_a.get_frame().set_linewidth(0.70)

        # ------------------------------------------------------------------
        # PAINEL (b): Migração de x_min(t) e |y_min(t) - 1,5 km| no ciclo
        # ------------------------------------------------------------------
        set_crisp_title(ax_mig, r"(b) Deslocamento da posição do mínimo $(x_{\min}, |y_{\min} - y_c|)$ no ciclo", fontsize=9.85)
        ax_mig.set_xlim(0.0, 12.0)
        ax_mig.set_xticks([0, 3, 6, 8.4, 9.4, 12])
        ax_mig.set_xticklabels(["0", "3", "6", "8,4", "9,4", "12"])
        ax_mig.set_ylim(-0.25, 6.75)
        ax_mig.yaxis.set_major_formatter(_pt_tick(1))
        ax_mig.set_xlabel(r"Fase no ciclo de maré $\tau_{\phi} = t \;\mathrm{mod}\; 12\ \mathrm{h}$ (horas)", fontsize=9.1, color=P["ink_secondary"])
        ax_mig.set_ylabel("Posição / distância (km)", fontsize=9.3, color=P["ink_secondary"])

        ax_mig.axvspan(8.38, 9.40, color="#F3DFD8", alpha=0.55, zorder=0)
        ax_mig.axvspan(9.40, 11.60, color="#DDEBE9", alpha=0.50, zorder=0)
        ax_mig.axvline(8.38, color=P["terracotta"], ls=":", lw=0.90, zorder=1)
        ax_mig.axvline(9.40, color=P["teal_mid"], ls=":", lw=0.90, zorder=1)

        if diag_coarse is not None:
            df_c = diag_coarse["df_cycle"]
            ax_mig.plot(
                df_c["phase_h"].to_numpy(dtype=float),
                df_c["x_min_m"].to_numpy(dtype=float) / 1000.0,
                color=P["navy_deep"], ls="--", lw=1.35, alpha=0.75,
                label=r"$x_{\min}$ — Malha grossa ($40 \times 20$)", zorder=3,
            )

        ax_mig.plot(
            ph, df_f["x_min_m"].to_numpy(dtype=float) / 1000.0,
            color=P["terracotta"], ls="-", lw=2.05,
            label=r"$x_{\min}$ — Malha fina ($120 \times 60$)", zorder=5,
        )
        ax_mig.plot(
            ph, df_f["dist_channel_axis_m"].to_numpy(dtype=float) / 1000.0,
            color=P["teal_mid"], ls="-.", lw=1.80,
            label=r"$|y_{\min} - 1{,}5\ \mathrm{km}|$ (afastamento do eixo)", zorder=4,
        )

        _crisp_text(ax_mig, 5.1, 6.45, "Estágio I: Quina oeste\n($x \\approx 0{,}03\\ \\mathrm{km}$, interface)", color=P["ink_secondary"], fontsize=7.65, ha="center", va="top")
        _crisp_text(ax_mig, 8.89, 5.55, "II\nInterface\nleste", color=P["terracotta"], fontsize=7.5, fontweight="bold", ha="center", va="top")
        _crisp_text(ax_mig, 10.52, 5.55, "III: Plataforma\nleste externa", color=P["teal_mid"], fontsize=7.55, fontweight="bold", ha="center", va="top")

        leg_b = ax_mig.legend(
            loc="center", bbox_to_anchor=(0.43, 0.50),
            frameon=True, fancybox=False,
            facecolor=P["legend_bg"], edgecolor=P["ink_secondary"], fontsize=7.65, handlelength=2.3,
        )
        leg_b.get_frame().set_linewidth(0.70)

        # ------------------------------------------------------------------
        # PAINEL (c): Perfil longitudinal H(x) ao longo da interface na baixa-mar
        # ------------------------------------------------------------------
        set_crisp_title(ax_lon, rf"(c) Perfil longitudinal na baixa-mar ($\tau_{{\phi}} = {_fmt_pt_tex(ph_g, 2)}\ \mathrm{{h}}$, $\eta_{{\mathrm{{oeste}}}} = -0{{,}}40\ \mathrm{{m}}$)", fontsize=9.85)
        x_km_1d = grid_fine["Xc"][0, :] / 1000.0
        y_1d = grid_fine["Yc"][:, 0]
        j_interface_south = int(np.argmin(np.abs(y_1d - 1325.0)))
        j_outer_south = 0
        j_channel_mid = grid_fine["Ny"] // 2

        dep_min_2d = snap_min["depth"]
        eta_ch_shifted = 0.50 + snap_min["eta"][j_channel_mid, :]

        ax_lon.set_xlim(0.0, 6.0)
        ax_lon.set_ylim(0.064, 0.168)
        ax_lon.xaxis.set_major_formatter(_pt_tick(1))
        ax_lon.yaxis.set_major_formatter(_pt_tick(3))
        ax_lon.set_xlabel("Posição longitudinal $x$ desde a fronteira aberta até a parede leste (km)", fontsize=9.1, color=P["ink_secondary"])
        ax_lon.set_ylabel("Profundidade na plataforma $H$ (m)", fontsize=9.3, color=P["ink_secondary"])

        ax_lon.axhline(0.100, color=P["amber_acc"], ls=":", lw=1.1, zorder=1)
        _crisp_text(ax_lon, 0.15, 0.1018, r"Limite hidrostático da fronteira ($0{,}50 - 0{,}40 = 0{,}100\ \mathrm{m}$)", color=P["amber_acc"], fontsize=7.5, ha="left", va="bottom")

        ax_lon.plot(
            x_km_1d, dep_min_2d[j_outer_south, :],
            color=P["teal_mid"], ls="-.", lw=1.80,
            label=r"Borda externa da plataforma ($y = 25\ \mathrm{m}$)", zorder=3,
        )
        ax_lon.plot(
            x_km_1d, dep_min_2d[j_interface_south, :],
            color=P["terracotta"], ls="-", lw=2.55,
            label=r"Interface canal-plataforma ($y = 1.325\ \mathrm{m}$)", zorder=4,
        )
        ax_lon.plot(
            x_km_1d, eta_ch_shifted,
            color=P["navy_deep"], ls="--", lw=1.25, dashes=(4, 3.5),
            label=r"Cota equivalente do canal ($0{,}50 + \eta_{\mathrm{canal}}$)", zorder=5,
        )

        h_west_pt = float(dep_min_2d[j_interface_south, 0])
        h_east_pt = float(dep_min_2d[j_interface_south, -1])
        ax_lon.plot(x_km_1d[0], h_west_pt, marker="o", ms=5.8, mfc=P["panel_bg"], mec=P["terracotta"], mew=1.6, clip_on=False, zorder=6)
        ax_lon.plot(x_km_1d[-1], h_east_pt, marker="o", ms=6.2, mfc=P["terracotta"], mec=P["panel_bg"], mew=1.1, clip_on=False, zorder=6)

        ax_lon.annotate(
            f"Boca oeste: {_fmt_pt(h_west_pt, 3)} m",
            xy=(x_km_1d[0], h_west_pt),
            xytext=(0.55, 0.076),
            fontsize=7.75,
            color=P["terracotta"],
            ha="left",
            va="center",
            arrowprops=dict(arrowstyle="->", color=P["terracotta"], lw=0.80, connectionstyle="arc3,rad=-0.12"),
        )
        ax_lon.annotate(
            f"Parede leste (reflexão): {_fmt_pt(h_east_pt, 4)} m\n(mínimo global da bacia)",
            xy=(x_km_1d[-1], h_east_pt),
            xytext=(2.55, 0.124),
            fontsize=7.75,
            fontweight="bold",
            color=P["terracotta"],
            ha="left",
            va="bottom",
            arrowprops=dict(arrowstyle="->", color=P["terracotta"], lw=0.80, connectionstyle="arc3,rad=-0.16"),
        )

        leg_c = ax_lon.legend(
            loc="upper right", frameon=True, fancybox=False,
            facecolor=P["legend_bg"], edgecolor=P["ink_secondary"], fontsize=7.6, handlelength=2.3,
        )
        leg_c.get_frame().set_linewidth(0.70)

        # ------------------------------------------------------------------
        # PAINEL (d): Corte transversal H(y) na cabeceira leste (x = 5,975 km)
        # ------------------------------------------------------------------
        set_crisp_title(ax_lat, r"(d) Corte transversal na cabeceira leste ($x = 5{,}975\ \mathrm{km}$): interface vs. interior", fontsize=9.85)
        mask_south_shelf = y_1d < 1350.0
        y_shelf_km = y_1d[mask_south_shelf] / 1000.0
        h_lat_897 = snap_min["depth"][mask_south_shelf, -1]
        h_lat_975 = snap_del["depth"][mask_south_shelf, -1]

        ax_lat.set_xlim(0.0, 1.40)
        ax_lat.set_ylim(0.068, 0.182)
        ax_lat.xaxis.set_major_formatter(_pt_tick(2))
        ax_lat.yaxis.set_major_formatter(_pt_tick(3))
        ax_lat.set_xlabel("Posição transversal $y$ na plataforma sul (km — canal inicia em $1{,}35\\ \\mathrm{km}$)", fontsize=9.1, color=P["ink_secondary"])
        ax_lat.set_ylabel("Profundidade $H(x_{\\mathrm{leste}}, y)$ (m)", fontsize=9.3, color=P["ink_secondary"])

        ax_lat.axvline(1.35, color=P["navy_deep"], ls="--", lw=1.1, zorder=2)
        _crisp_text(ax_lat, 1.335, 0.176, "Degrau do canal\n($y = 1{,}35\\ \\mathrm{km}$)", color=P["navy_deep"], fontsize=7.55, ha="right", va="top")

        ax_lat.plot(
            y_shelf_km, h_lat_897,
            color=P["terracotta"], ls="-", lw=2.15,
            label=rf"Baixa-mar ($\tau_{{\phi}} = {_fmt_pt_tex(ph_g, 2)}\ \mathrm{{h}}$): mín. na interface", zorder=5,
        )
        ax_lat.plot(
            y_shelf_km, h_lat_975,
            color=P["teal_mid"], ls="-.", lw=2.05,
            label=r"Início da enchente ($\tau_{\phi} = 9{,}75\ \mathrm{h}$): mín. na borda externa", zorder=4,
        )

        ax_lat.plot(y_shelf_km[-1], h_lat_897[-1], marker="o", ms=6.2, mfc=P["terracotta"], mec=P["panel_bg"], mew=1.1, zorder=6)
        ax_lat.plot(y_shelf_km[0], h_lat_975[0], marker="^", ms=6.4, mfc=P["teal_mid"], mec=P["panel_bg"], mew=1.1, clip_on=False, zorder=6)

        ax_lat.annotate(
            f"Interface: {_fmt_pt(h_lat_897[-1], 4)} m",
            xy=(y_shelf_km[-1], float(h_lat_897[-1])),
            xytext=(0.82, 0.073),
            fontsize=7.8,
            fontweight="bold",
            color=P["terracotta"],
            ha="left",
            va="center",
            arrowprops=dict(arrowstyle="->", color=P["terracotta"], lw=0.80),
        )
        _crisp_text(
            ax_lat, 0.06, float(h_lat_975[0]) - 0.004,
            f"Borda externa: {_fmt_pt(h_lat_975[0], 4)} m (canal já iniciou recarga)",
            color=P["teal_mid"], fontsize=7.7, fontweight="bold", ha="left", va="top",
        )

        leg_d = ax_lat.legend(
            loc="upper left", frameon=True, fancybox=False,
            facecolor=P["legend_bg"], edgecolor=P["ink_secondary"], fontsize=7.6, handlelength=2.3,
        )
        leg_d.get_frame().set_linewidth(0.70)

        saved = save_result_figure(fig, output_stem=output_stem, save_formats=save_formats, dpi=300)
        if show:
            plt.show()
        plt.close(fig)
        return saved
