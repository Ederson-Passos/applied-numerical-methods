"""
Visualização hidrográfica centrada nas células da magnitude da velocidade no
primeiro passo temporal (Seção 3.3.5 — Recuperação das velocidades u^(k+1) e
v^(k+1) na malha escalonada da Bacia de Casulli).

Corrige o artefato visual de desalinhamento da malha escalonada interpolando
previamente as componentes das faces para os centros das células:
    u_center[j, i] = 0.5 * (u[j, i] + u[j, i + 1])
    v_center[j, i] = 0.5 * (v[j, i] + v[j + 1, i])
    speed[j, i]    = sqrt(u_center[j, i]^2 + v_center[j, i]^2)

Restaura a simetria física exata Norte-Sul em torno de y = 1500 m (erro ~10^-16)
e distingue claramente artefatos de pós-processamento dos efeitos físicos reais
da transição batimétrica abrupta entre o canal (5,0 m) e a planície (0,5 m).

Salva e sobrescreve automaticamente a cada execução em
`docs/computational_work/figures/results/`:
  - `swe_velocity_first_step_coarse.{png,svg,pdf}` (para 40 x 20)
  - `swe_velocity_first_step_fine.{png,svg,pdf}`   (para 120 x 60)
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Rectangle, FancyArrowPatch

from .style import (
    PALETTE_RESULTS as P,
    rc_tufte_context,
    style_tufte_axes,
    set_crisp_title,
    save_result_figure,
)


def _build_water_speed_cmap():
    """
    Escala hidrográfica contínua inspirada na Figura 1:
      0 m/s = água clara em repouso (#EEF5F9) -> azul-cerúleo -> azul-prussiano
      profundo nas regiões de maior velocidade (#0A2538).
    """
    return LinearSegmentedColormap.from_list(
        "casulli_water_speed",
        [
            (0.00, "#EEF5F9"),   # Água calma em repouso (0 m/s)
            (0.18, "#CFE4F2"),   # Perturbação inicial muito leve
            (0.42, "#8BBEDE"),   # Corrente suave de propagação
            (0.68, "#3B82AE"),   # Corrente moderada no canal
            (0.88, "#145075"),   # Aceleração intensa na embocadura / degrau
            (1.00, "#0A2538"),   # Pico máximo simétrico
        ],
        N=256,
    )


def _draw_coastal_basin_rim(ax, Lx, Ly, y_ch_min, y_ch_max, wall_thick=110.0, is_zoom=False):
    """
    Desenha a moldura costeira/sedimentar hachurada (estética da Figura 1) nas
    fronteiras impermeáveis, preservando aberta a boca Oeste do canal central.
    """
    wt = wall_thick
    bed_fc = P["bed_fill"]
    bed_ec = P["bed_edge"]

    if not is_zoom:
        patches_spec = [
            (-wt, -wt, Lx + 2 * wt, wt),
            (-wt, Ly, Lx + 2 * wt, wt),
            (Lx, 0.0, wt, Ly),
            (-wt, 0.0, wt, y_ch_min),
            (-wt, y_ch_max, wt, Ly - y_ch_max),
        ]
        for rx, ry, rw, rh in patches_spec:
            ax.add_patch(Rectangle(
                (rx, ry), rw, rh,
                facecolor=bed_fc, edgecolor="none", zorder=5, clip_on=True
            ))

        wall_kw = dict(color=bed_ec, linewidth=1.40, zorder=7)
        ax.plot([0.0, Lx], [0.0, 0.0], **wall_kw)
        ax.plot([0.0, Lx], [Ly, Ly], **wall_kw)
        ax.plot([Lx, Lx], [0.0, Ly], **wall_kw)
        ax.plot([0.0, 0.0], [0.0, y_ch_min], **wall_kw)
        ax.plot([0.0, 0.0], [y_ch_max, Ly], **wall_kw)

        for xh in np.linspace(180.0, Lx - 180.0, 22):
            ax.plot([xh, xh - 55.0], [0.0, -wt * 0.85], color=P["bed_hatch"], lw=0.58, zorder=6)
            ax.plot([xh, xh + 55.0], [Ly, Ly + wt * 0.85], color=P["bed_hatch"], lw=0.58, zorder=6)
        for yh in np.linspace(160.0, Ly - 160.0, 11):
            ax.plot([Lx, Lx + wt * 0.85], [yh, yh + 55.0], color=P["bed_hatch"], lw=0.58, zorder=6)
        for yh in np.concatenate([
            np.linspace(150.0, y_ch_min - 120.0, 5),
            np.linspace(y_ch_max + 120.0, Ly - 150.0, 5),
        ]):
            ax.plot([0.0, -wt * 0.85], [yh, yh - 55.0], color=P["bed_hatch"], lw=0.58, zorder=6)
    else:
        ax.add_patch(Rectangle((-wt, 900.0), wt, y_ch_min - 900.0, facecolor=bed_fc, edgecolor="none", zorder=5))
        ax.add_patch(Rectangle((-wt, y_ch_max), wt, 2100.0 - y_ch_max, facecolor=bed_fc, edgecolor="none", zorder=5))
        ax.plot([0.0, 0.0], [900.0, y_ch_min], color=bed_ec, lw=1.50, zorder=7)
        ax.plot([0.0, 0.0], [y_ch_max, 2100.0], color=bed_ec, lw=1.50, zorder=7)
        for yh in [980.0, 1100.0, 1220.0, 1760.0, 1880.0, 2000.0]:
            ax.plot([0.0, -wt * 0.80], [yh, yh - 36.0], color=P["bed_hatch"], lw=0.62, zorder=6)

    x_end_ch = 1200.0 if is_zoom else Lx
    for y_ch in (y_ch_min, y_ch_max):
        ax.plot(
            [0.0, x_end_ch], [y_ch, y_ch],
            color=P["cerulean"], linewidth=0.80, linestyle=(0, (4, 3)),
            alpha=0.58, zorder=4
        )


def compute_cell_centered_velocity(velocity_result):
    """
    Interpola as velocidades das faces da malha escalonada para os centros das
    células:
        u_c[j, i] = (u[j, i] + u[j, i+1]) / 2
        v_c[j, i] = (v[j, i] + v[j+1, i]) / 2
        speed[j, i] = sqrt(u_c[j, i]^2 + v_c[j, i]^2)
    """
    u_key = "u_new" if "u_new" in velocity_result else "u"
    v_key = "v_new" if "v_new" in velocity_result else "v"

    u_faces = np.asarray(velocity_result[u_key], dtype=np.float64)
    v_faces = np.asarray(velocity_result[v_key], dtype=np.float64)

    u_center = 0.5 * (u_faces[:, :-1] + u_faces[:, 1:])
    v_center = 0.5 * (v_faces[:-1, :] + v_faces[1:, :])
    speed = np.sqrt(u_center ** 2 + v_center ** 2)
    return u_center, v_center, speed


def _infer_mesh_metadata(nx, ny):
    """Identifica automaticamente rótulo e sufixo de arquivo pela resolução."""
    if (nx, ny) == (40, 20):
        return f"Malha grossa ({nx} × {ny})", "swe_velocity_first_step_coarse", 1
    if (nx, ny) == (120, 60):
        return f"Malha fina ({nx} × {ny})", "swe_velocity_first_step_fine", 2
    stride = max(1, nx // 50)
    return f"Malha ({nx} × {ny})", f"swe_velocity_first_step_{nx}x{ny}", stride


def plot_velocity_cell_centered(
    grid,
    velocity_result,
    title=None,
    y_channel_min=None,
    y_channel_max=None,
    vmax=None,
    output_stem=None,
    save_formats=("png", "svg", "pdf"),
    show=True,
):
    """
    Interpola (u, v) das faces para os centros das células, renderiza em largura
    plena a bacia completa (pcolormesh + vetores centrados) e o detalhe da
    embocadura, salva/sobrescreve a figura em `figures/results/` e retorna
    `{"u_center": u_center, "v_center": v_center, "speed": speed}`.
    """
    Nx = int(grid["Nx"])
    Ny = int(grid["Ny"])
    dx = float(grid["dx"])
    dy = float(grid["dy"])
    Lx = Nx * dx
    Ly = Ny * dy

    if y_channel_min is None or y_channel_max is None:
        if "channel_mask" in grid and np.any(grid["channel_mask"]):
            yf_all = np.arange(Ny + 1) * dy
            ch_rows = np.where(grid["channel_mask"][:, 0])[0]
            y_channel_min = float(yf_all[ch_rows[0]])
            y_channel_max = float(yf_all[ch_rows[-1] + 1])
        else:
            y_channel_min = 1350.0
            y_channel_max = 1650.0

    # 1. Interpolação exata para os centros das células
    u_center, v_center, speed = compute_cell_centered_velocity(velocity_result)
    assert speed.shape == (Ny, Nx)
    assert np.all(np.isfinite(speed))

    # Coordenadas dos centros das células
    x = (np.arange(Nx) + 0.5) * dx
    y = (np.arange(Ny) + 0.5) * dy
    X, Y = np.meshgrid(x, y)

    auto_label, auto_stem, zoom_stride = _infer_mesh_metadata(Nx, Ny)
    if title is None:
        title = f"Magnitude da velocidade nos centros — primeiro passo temporal ({auto_label})"
    if output_stem is None:
        output_stem = auto_stem

    spd_max = float(np.max(speed))
    vmax_plot = float(spd_max if vmax is None else vmax)
    if vmax_plot <= 0.0:
        vmax_plot = 1.0

    norm_hydro = PowerNorm(gamma=0.45, vmin=0.0, vmax=vmax_plot)
    water_cmap = _build_water_speed_cmap()

    x_zoom_max = 1200.0
    y_zoom_min, y_zoom_max = 900.0, 2100.0
    yc_mid = 0.5 * (y_channel_min + y_channel_max)

    with plt.rc_context(rc_tufte_context()):
        fig = plt.figure(figsize=(12.4, 4.55), dpi=180)
        gs = fig.add_gridspec(
            1, 3,
            width_ratios=[1.932, 1.040, 0.052],
            wspace=0.14,
        )

        ax_full = fig.add_subplot(gs[0, 0])
        ax_zm = fig.add_subplot(gs[0, 1])
        cax = fig.add_subplot(gs[0, 2])

        # ===================================================================
        # Esquerda: Bacia Completa (pcolormesh nos centros + vetores centrados)
        # ===================================================================
        style_tufte_axes(ax_full, grid=False)
        mesh = ax_full.pcolormesh(
            X, Y, speed,
            shading="nearest",
            cmap=water_cmap,
            norm=norm_hydro,
            zorder=2,
        )
        _draw_coastal_basin_rim(
            ax_full, Lx, Ly, y_channel_min, y_channel_max,
            wall_thick=110.0, is_zoom=False
        )

        arr_in = FancyArrowPatch(
            (-320.0, yc_mid), (-15.0, yc_mid),
            arrowstyle="-|>", mutation_scale=12.0,
            color=P["cerulean"], linewidth=2.0, zorder=9, clip_on=False
        )
        ax_full.add_patch(arr_in)

        ax_full.add_patch(Rectangle(
            (0.0, y_zoom_min), x_zoom_max, y_zoom_max - y_zoom_min,
            facecolor="none", edgecolor=P["amber_acc"],
            linewidth=1.15, linestyle="--", zorder=8
        ))

        s_max_tex = f"{spd_max:.4f}".replace(".", "{,}")
        ax_full.text(
            Lx - 140.0, Ly - 165.0,
            rf"$|\mathbf{{u}}|_{{\max}} = {s_max_tex}\;\mathrm{{m/s}}$",
            fontsize=9.2, fontweight="bold", color=P["navy_deep"],
            ha="right", va="top",
            bbox=dict(
                boxstyle="square,pad=0.18",
                facecolor=P["panel_bg"],
                edgecolor=P["ink_muted"],
                lw=0.60,
                alpha=0.94,
            ),
            zorder=9,
        )

        ax_full.text(
            4250.0, yc_mid,
            r"canal ($h = 5{,}0\,\mathrm{m}$)",
            fontsize=8.6, fontstyle="italic", color=P["cerulean"],
            ha="center", va="center", zorder=6,
        )
        ax_full.text(
            4250.0, 540.0,
            r"planície ($h = 0{,}5\,\mathrm{m}$)",
            fontsize=8.6, fontstyle="italic", color=P["ink_muted"],
            ha="center", va="center", zorder=6,
        )

        ax_full.set_aspect("equal")
        ax_full.set_xlim(-110.0, Lx + 110.0)
        ax_full.set_ylim(-110.0, Ly + 110.0)
        ax_full.set_xticks([0, 1000, 2000, 3000, 4000, 5000, 6000])
        ax_full.set_yticks([0, 1000, 2000, 3000])
        ax_full.tick_params(axis="both", labelsize=9.3)
        ax_full.set_xlabel(r"$x\;(\mathrm{m})$", fontsize=10.4, color=P["ink_primary"], labelpad=5)
        ax_full.set_ylabel(r"$y\;(\mathrm{m})$", fontsize=10.4, color=P["ink_primary"], labelpad=5)
        set_crisp_title(ax_full, f"{auto_label} — bacia completa", loc="left", pad=7, fontsize=10.8)

        # ===================================================================
        # Direita: Detalhe da Embocadura (evidenciando a simetria Norte-Sul!)
        # ===================================================================
        style_tufte_axes(ax_zm, grid=False)
        ax_zm.pcolormesh(
            X, Y, speed,
            shading="nearest",
            cmap=water_cmap,
            norm=norm_hydro,
            zorder=2,
        )

        for xf_l in np.arange(0.0, x_zoom_max + 0.5 * dx, dx):
            ax_zm.plot([xf_l, xf_l], [y_zoom_min, y_zoom_max], color="#8AA6BA", lw=0.35, alpha=0.45, zorder=3)
        for yf_l in np.arange(y_zoom_min, y_zoom_max + 0.5 * dy, dy):
            ax_zm.plot([0.0, x_zoom_max], [yf_l, yf_l], color="#8AA6BA", lw=0.35, alpha=0.45, zorder=3)

        _draw_coastal_basin_rim(
            ax_zm, Lx, Ly, y_channel_min, y_channel_max,
            wall_thick=48.0, is_zoom=True
        )

        sl = (slice(None, None, zoom_stride), slice(None, None, zoom_stride))
        Xs, Ys = X[sl], Y[sl]
        Us, Vs = u_center[sl], v_center[sl]
        Sp_s = speed[sl]
        vis = (Xs <= x_zoom_max) & (Ys >= y_zoom_min) & (Ys <= y_zoom_max) & (Sp_s > 0.035 * vmax_plot)
        if np.any(vis):
            mag_vis = (Sp_s[vis] / vmax_plot) ** 0.45
            dir_u = (Us[vis] / Sp_s[vis]) * mag_vis
            dir_v = (Vs[vis] / Sp_s[vis]) * mag_vis
            ax_zm.quiver(
                Xs[vis], Ys[vis], dir_u, dir_v,
                color="#FFFDF8", edgecolor=P["navy_deep"], linewidth=0.50,
                scale=7.0, width=0.0105, headwidth=3.9, headlength=4.6,
                zorder=8,
            )

        for sp_obj in ax_zm.spines.values():
            sp_obj.set_edgecolor(P["amber_acc"])
            sp_obj.set_linewidth(1.15)

        ax_zm.set_aspect("equal")
        ax_zm.set_xlim(-48.0, x_zoom_max)
        ax_zm.set_ylim(y_zoom_min, y_zoom_max)
        ax_zm.set_xticks([0, 400, 800, 1200])
        ax_zm.set_yticks([1000, 1350, 1650, 2000])
        ax_zm.tick_params(axis="both", labelsize=9.2)
        ax_zm.set_xlabel(r"$x\;(\mathrm{m})$", fontsize=10.4, color=P["ink_primary"], labelpad=5)
        set_crisp_title(ax_zm, "Detalhe da embocadura (centros)", loc="left", pad=7, fontsize=10.5, color=P["amber_acc"])

        # Barra de cores hidrográfica à direita
        cbar = fig.colorbar(mesh, cax=cax)
        cbar.set_label(r"Velocidade ($\mathrm{m/s}$)", fontsize=10.4, color=P["ink_primary"], labelpad=8)
        tick_vals = np.array([0.0, 0.05, 0.18, 0.40, 0.70, 1.00]) * vmax_plot
        cbar.set_ticks(tick_vals)
        cbar.set_ticklabels([f"{tv:.4f}".replace(".", ",") for tv in tick_vals])
        cbar.ax.tick_params(labelsize=9.1, colors=P["ink_secondary"], length=3.4)
        cbar.outline.set_edgecolor(P["ink_secondary"])
        cbar.outline.set_linewidth(0.85)

        fig.suptitle(
            title,
            x=0.062, y=0.965, ha="left",
            fontsize=12.1, fontweight="bold", color=P["navy_deep"],
        )

        fig.subplots_adjust(left=0.062, right=0.915, top=0.83, bottom=0.14)

        save_result_figure(
            fig,
            output_stem=output_stem,
            save_formats=save_formats,
            dpi=300,
        )

        if show:
            plt.show()
        plt.close(fig)

    return {
        "u_center": u_center,
        "v_center": v_center,
        "speed": speed,
    }


def plot_first_step_velocity(
    result_velocity,
    grid=None,
    Lx=6000.0,
    Ly=3000.0,
    **kwargs,
):
    """Wrapper retrocompatível que constrói a grade mínima caso omitida."""
    if grid is None:
        u_key = "u_new" if "u_new" in result_velocity else "u"
        ny, nx_p1 = np.asarray(result_velocity[u_key]).shape
        nx = nx_p1 - 1
        grid = {"Nx": nx, "Ny": ny, "dx": Lx / nx, "dy": Ly / ny}
    plot_velocity_cell_centered(grid=grid, velocity_result=result_velocity, **kwargs)
