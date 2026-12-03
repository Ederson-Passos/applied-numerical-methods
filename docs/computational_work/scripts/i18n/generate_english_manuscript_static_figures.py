"""Export English variants of manuscript figures that need no simulation data."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.text import Text

from generate_english_notebook_figures import (
    FIGURES_DIR,
    SCRIPTS_DIR,
    _has_portuguese,
    _route_output_path,
    normalize_artist_text,
)


TIDAL_TRANSLATIONS = {
    "Amplitude\n$A = 0{,}4\\,\\mathrm{m}$": "Amplitude\n$A = 0.4\\,\\mathrm{m}$",
    "Excursão\n$2A = 0{,}8\\,\\mathrm{m}$": "Range\n$2A = 0.8\\,\\mathrm{m}$",
    "$t = 0\\,\\mathrm{h}$\nInício ($0{,}0\\,\\mathrm{m}$)": "$t = 0\\,\\mathrm{h}$\nStart ($0.0\\,\\mathrm{m}$)",
    "$t = 3\\,\\mathrm{h}\\;(T/4)$ — Preamar ($+0{,}4\\,\\mathrm{m}$)": "$t = 3\\,\\mathrm{h}\\;(T/4)$ — High tide ($+0.4\\,\\mathrm{m}$)",
    "$t = 6\\,\\mathrm{h}\\;(T/2)$\nMeia-maré ($0{,}0\\,\\mathrm{m}$)": "$t = 6\\,\\mathrm{h}\\;(T/2)$\nMid-tide ($0.0\\,\\mathrm{m}$)",
    "$t = 9\\,\\mathrm{h}\\;(3T/4)$ — Baixa-mar ($-0{,}4\\,\\mathrm{m}$)": "$t = 9\\,\\mathrm{h}\\;(3T/4)$ — Low tide ($-0.4\\,\\mathrm{m}$)",
    "$t = 12\\,\\mathrm{h}\\;(T)$\nFim do ciclo": "$t = 12\\,\\mathrm{h}\\;(T)$\nEnd of cycle",
    "Tempo $t$ ao longo de um período semidiurno ($T = 12\\,\\mathrm{h} = 43\\,200\\,\\mathrm{s}$)": "Time $t$ over one semidiurnal period ($T = 12\\,\\mathrm{h} = 43\\,200\\,\\mathrm{s}$)",
    "Elevação prescrita $z(0, y, t)\\;(\\mathrm{m})$": "Prescribed elevation $z(0, y, t)\\;(\\mathrm{m})$",
    "(a) Evolução Temporal na Entrada Aberta ($x = 0$, $y \\in [1350, 1650]\\,\\mathrm{m}$)": "(a) Time Evolution at the Open Boundary ($x = 0$, $y \\in [1350, 1650]\\,\\mathrm{m}$)",
    "Cota positiva ($z > 0$, lâmina acima do nível médio)": "Positive elevation ($z > 0$, water level above mean level)",
    "Cota negativa ($z < 0$, lâmina abaixo do nível médio)": "Negative elevation ($z < 0$, water level below mean level)",
    "Parede fechada (Sul)\n$u = 0\\;\\;(h = 0{,}5\\,\\mathrm{m})$": "Closed wall (South)\n$u = 0\\;\\;(h = 0.5\\,\\mathrm{m})$",
    "Parede fechada (Norte)\n$u = 0\\;\\;(h = 0{,}5\\,\\mathrm{m})$": "Closed wall (North)\n$u = 0\\;\\;(h = 0.5\\,\\mathrm{m})$",
    "Coordenada transversal $y\\;(\\mathrm{m})$ na fronteira Oeste ($x = 0$)": "Transverse coordinate $y\\;(\\mathrm{m})$ at the western boundary ($x = 0$)",
    "Cota $z\\;(\\mathrm{m})$": "Elevation $z\\;(\\mathrm{m})$",
    "(b) Corte Global em $x = 0$ ($L_y = 3000\\,\\mathrm{m}$): Paredes vs. Canal": "(b) Global Cross-section at $x = 0$ ($L_y = 3000\\,\\mathrm{m}$): Walls vs. Channel",
    "Preamar ($t = 3\\,\\mathrm{h}$): $z = +0{,}4\\,\\mathrm{m}$  ($\\partial z / \\partial y = 0$)": "High tide ($t = 3\\,\\mathrm{h}$): $z = +0.4\\,\\mathrm{m}$  ($\\partial z / \\partial y = 0$)",
    "Baixa-mar ($t = 9\\,\\mathrm{h}$): $z = -0{,}4\\,\\mathrm{m}$\n($\\downarrow$ canal segue até $z = -5{,}0\\,\\mathrm{m}$)": "Low tide ($t = 9\\,\\mathrm{h}$): $z = -0.4\\,\\mathrm{m}$\n($\\downarrow$ channel continues to $z = -5.0\\,\\mathrm{m}$)",
    "Parede\nfechada\n($u = 0$)": "Closed\nwall\n($u = 0$)",
    "$z = -0{,}5\\,\\mathrm{m}$": "$z = -0.5\\,\\mathrm{m}$",
    "$+0{,}4\\,\\mathrm{m}$ (Preamar)": "$+0.4\\,\\mathrm{m}$ (High tide)",
    "$0{,}0\\,\\mathrm{m}$ (Nível médio)": "$0.0\\,\\mathrm{m}$ (Mean level)",
    "$-0{,}4\\,\\mathrm{m}$ (Baixa-mar)": "$-0.4\\,\\mathrm{m}$ (Low tide)",
    " Detalhe na abertura do canal $y\\;(\\mathrm{m})$  ($1350 \\leq y \\leq 1650\\,\\mathrm{m}$)": " Channel opening detail $y\\;(\\mathrm{m})$  ($1350 \\leq y \\leq 1650\\,\\mathrm{m}$)",
    "(c) Detalhe da Boca Aberta: Movimento Uniforme em $y$ ($\\partial z / \\partial y = 0$)": "(c) Open Channel Detail: Uniform Variation in $y$ ($\\partial z / \\partial y = 0$)",
    "−0,8": "−0.8",
    "−0,6": "−0.6",
    "−0,4": "−0.4",
    "−0,2": "−0.2",
    "0,0": "0.0",
    "+0,2": "+0.2",
    "+0,4": "+0.4",
    "+0,6": "+0.6",
    "+0,8": "+0.8",
    "−5,0": "−5.0",
    "−2,5": "−2.5",
}

BOUNDARY_TRANSLATIONS = {
    "Fronteira Norte ($y = L_y$): parede impermeável ($v = 0$, $u$ livre)": "Northern boundary ($y = L_y$): impermeable wall ($v = 0$, free $u$)",
    "Fronteira Sul ($y = 0$): parede impermeável ($v = 0$, $u$ livre)": "Southern boundary ($y = 0$): impermeable wall ($v = 0$, free $u$)",
    "Fronteira Leste ($x = L_x$): parede impermeável ($u = 0$, $v$ livre)": "Eastern boundary ($x = L_x$): impermeable wall ($u = 0$, free $v$)",
    "Oeste fechado: parede impermeável ($u = 0$, $v$ livre)": "Closed western boundary: impermeable wall ($u = 0$, free $v$)",
    "Entrada aberta ($\\Gamma_{\\mathrm{aberta}}$): $z(0,y,t) = A\\sin(2\\pi t / T)$": "Open boundary ($\\Gamma_{\\mathrm{open}}$): $z(0,y,t) = A\\sin(2\\pi t / T)$",
    "Planície rasa ($h = 0{,}5\\,\\mathrm{m}$)": "Shallow shelf ($h = 0.5\\,\\mathrm{m}$)",
    "Canal central ($h = 5{,}0\\,\\mathrm{m}$, $300\\,\\mathrm{m}$)": "Central channel ($h = 5.0\\,\\mathrm{m}$, $300\\,\\mathrm{m}$)",
    "Condições de Contorno — Bacia de Casulli (Malha $120 \\times 60$, $\\Delta x = \\Delta y = 50\\,\\mathrm{m}$)": "Boundary Conditions — Casulli Basin (Grid $120 \\times 60$, $\\Delta x = \\Delta y = 50\\,\\mathrm{m}$)",
    "Entrada aberta — Maré $M_2$ ($x = 0$, $1350 \\leq y \\leq 1650\\,\\mathrm{m}$)": "Open boundary — $M_2$ tide ($x = 0$, $1350 \\leq y \\leq 1650\\,\\mathrm{m}$)",
    "Fronteiras fechadas — Parede impermeável ($\\mathbf{u}\\cdot\\mathbf{n} = 0$)": "Closed boundaries — impermeable wall ($\\mathbf{u}\\cdot\\mathbf{n} = 0$)",
    "Transição batimétrica do canal ($h: 0{,}5\\,\\mathrm{m} \\leftrightarrow 5{,}0\\,\\mathrm{m}$)": "Channel bathymetric transition ($h: 0.5\\,\\mathrm{m} \\leftrightarrow 5.0\\,\\mathrm{m}$)",
}


def _import_boundary_map_module():
    path = SCRIPTS_DIR / "tests" / "test_boundary_conditions_map.py"
    spec = importlib.util.spec_from_file_location("boundary_conditions_map_source", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import boundary map figure builder: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render_all():
    untranslated = []
    active = [""]
    original_set_text = Text.set_text
    original_savefig = Figure.savefig
    dictionaries = {
        "tidal": {normalize_artist_text(k): normalize_artist_text(v) for k, v in TIDAL_TRANSLATIONS.items()},
        "boundary": {normalize_artist_text(k): normalize_artist_text(v) for k, v in BOUNDARY_TRANSLATIONS.items()},
    }

    def localize_text(artist, value):
        if isinstance(value, str):
            value = normalize_artist_text(value)
            value = dictionaries[active[0]].get(value, value)
            value = value.replace("{,}", ".")
            if _has_portuguese(value):
                untranslated.append((active[0], value))
        return original_set_text(artist, value)

    def route_save(figure, filename, *args, **kwargs):
        return original_savefig(figure, _route_output_path(filename), *args, **kwargs)

    Text.set_text = localize_text
    Figure.savefig = route_save
    import matplotlib.pyplot as plt

    plt.show = lambda *args, **kwargs: None
    try:
        from analysis.tidal_forcing import plot_tidal_boundary_forcing

        active[0] = "tidal"
        plot_tidal_boundary_forcing(save_formats=("svg", "pdf", "png"), show=False)

        active[0] = "boundary"
        module = _import_boundary_map_module()
        nx, ny, dx, dy = 120, 60, 50.0, 50.0
        rows = (np.arange(ny) >= 27) & (np.arange(ny) < 33)
        h = np.where(rows[:, None], 5.0, 0.5) * np.ones((1, nx))
        grid_fine = {
            "Nx": nx,
            "Ny": ny,
            "dx": dx,
            "dy": dy,
            "h": h,
            "channel_mask": np.tile(rows[:, None], (1, nx)),
        }
        module.plot_boundary_conditions_map(
            grid_fine,
            output_stem="swe_boundary_conditions_map",
            save_formats=("svg", "pdf", "png"),
            show=False,
        )
    finally:
        Text.set_text = original_set_text
        Figure.savefig = original_savefig

    if untranslated:
        remaining = "\n".join(f"{name}: {text!r}" for name, text in dict.fromkeys(untranslated))
        raise RuntimeError(f"Untranslated labels remain:\n{remaining}")
    print(f"Rendered English static manuscript figures in { _route_output_path(FIGURES_DIR / 'results') }")


if __name__ == "__main__":
    render_all()
