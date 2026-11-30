"""
Pacote `analysis` — Análises estatísticas e visualizações de resultados do
trabalho computacional de Águas Rasas 2D (Casulli, 1990).
"""

import importlib
from . import style as _style
from . import tidal_forcing as _tidal_forcing
from . import cg_convergence as _cg_convergence
from . import velocity_field as _velocity_field
from . import spectral_analysis as _spectral_analysis
from . import solver_synthesis as _solver_synthesis
from . import casulli_stage5 as _casulli_stage5
from .style import RESULTS_FIGURES_DIR, PALETTE_RESULTS, save_result_figure


def plot_tidal_boundary_forcing(*args, **kwargs):
    """Recarrega e executa `tidal_forcing.plot_tidal_boundary_forcing`."""
    importlib.reload(_style)
    importlib.reload(_tidal_forcing)
    return _tidal_forcing.plot_tidal_forcing(*args, **kwargs) if hasattr(_tidal_forcing, "plot_tidal_forcing") else _tidal_forcing.plot_tidal_boundary_forcing(*args, **kwargs)


def plot_cg_convergence(*args, **kwargs):
    """Recarrega e executa `cg_convergence.plot_cg_convergence`."""
    importlib.reload(_style)
    importlib.reload(_cg_convergence)
    return _cg_convergence.plot_cg_convergence(*args, **kwargs)


def plot_velocity_cell_centered(*args, **kwargs):
    """Recarrega e executa `velocity_field.plot_velocity_cell_centered`."""
    importlib.reload(_style)
    importlib.reload(_velocity_field)
    return _velocity_field.plot_velocity_cell_centered(*args, **kwargs)


def plot_first_step_velocity(*args, **kwargs):
    """Recarrega e executa `velocity_field.plot_first_step_velocity`."""
    importlib.reload(_style)
    importlib.reload(_velocity_field)
    return _velocity_field.plot_first_step_velocity(*args, **kwargs)


def plot_power_method_convergence(*args, **kwargs):
    """Recarrega e executa `spectral_analysis.plot_power_method_convergence`."""
    importlib.reload(_style)
    importlib.reload(_spectral_analysis)
    return _spectral_analysis.plot_power_method_convergence(*args, **kwargs)


def plot_inverse_power_convergence(*args, **kwargs):
    """Recarrega e executa `spectral_analysis.plot_inverse_power_convergence`."""
    importlib.reload(_style)
    importlib.reload(_spectral_analysis)
    return _spectral_analysis.plot_inverse_power_convergence(*args, **kwargs)


def plot_lanczos_convergence(*args, **kwargs):
    """Recarrega e executa `spectral_analysis.plot_lanczos_convergence`."""
    importlib.reload(_style)
    importlib.reload(_spectral_analysis)
    return _spectral_analysis.plot_lanczos_convergence(*args, **kwargs)


def plot_lanczos_dimension_comparison(*args, **kwargs):
    """Recarrega e executa `spectral_analysis.plot_lanczos_dimension_comparison`."""
    importlib.reload(_style)
    importlib.reload(_spectral_analysis)
    return _spectral_analysis.plot_lanczos_dimension_comparison(*args, **kwargs)


def plot_spectral_sensitivity_courant_bathymetry(*args, **kwargs):
    """Recarrega e executa `solver_synthesis.plot_spectral_sensitivity_courant_bathymetry`."""
    importlib.reload(_style)
    importlib.reload(_solver_synthesis)
    return _solver_synthesis.plot_spectral_sensitivity_courant_bathymetry(*args, **kwargs)


def plot_cg_vs_pcg_jacobi_convergence(*args, **kwargs):
    """Recarrega e executa `solver_synthesis.plot_cg_vs_pcg_jacobi_convergence`."""
    importlib.reload(_style)
    importlib.reload(_solver_synthesis)
    return _solver_synthesis.plot_cg_vs_pcg_jacobi_convergence(*args, **kwargs)


def plot_cg_jacobi_ssor_convergence(*args, **kwargs):
    """Recarrega e executa `solver_synthesis.plot_cg_jacobi_ssor_convergence`."""
    importlib.reload(_style)
    importlib.reload(_solver_synthesis)
    return _solver_synthesis.plot_cg_jacobi_ssor_convergence(*args, **kwargs)


def plot_ssor_omega_sensitivity(*args, **kwargs):
    """Recarrega e executa `solver_synthesis.plot_ssor_omega_sensitivity`."""
    importlib.reload(_style)
    importlib.reload(_solver_synthesis)
    return _solver_synthesis.plot_ssor_omega_sensitivity(*args, **kwargs)


def plot_final_solvers_benchmark_bars(*args, **kwargs):
    """Recarrega e executa `solver_synthesis.plot_final_solvers_benchmark_bars`."""
    importlib.reload(_style)
    importlib.reload(_solver_synthesis)
    return _solver_synthesis.plot_final_solvers_benchmark_bars(*args, **kwargs)


def plot_final_solvers_isotime_tradeoff(*args, **kwargs):
    """Recarrega e executa `solver_synthesis.plot_final_solvers_isotime_tradeoff`."""
    importlib.reload(_style)
    importlib.reload(_solver_synthesis)
    return _solver_synthesis.plot_final_solvers_isotime_tradeoff(*args, **kwargs)


def plot_final_solvers_convergence_duality(*args, **kwargs):
    """Recarrega e executa `solver_synthesis.plot_final_solvers_convergence_duality`."""
    importlib.reload(_style)
    importlib.reload(_solver_synthesis)
    return _solver_synthesis.plot_final_solvers_convergence_duality(*args, **kwargs)


__all__ = [
    "RESULTS_FIGURES_DIR",
    "PALETTE_RESULTS",
    "save_result_figure",
    "plot_tidal_boundary_forcing",
    "plot_cg_convergence",
    "plot_velocity_cell_centered",
    "plot_first_step_velocity",
    "plot_power_method_convergence",
    "plot_inverse_power_convergence",
    "plot_lanczos_convergence",
    "plot_lanczos_dimension_comparison",
    "plot_spectral_sensitivity_courant_bathymetry",
    "plot_cg_vs_pcg_jacobi_convergence",
    "plot_cg_jacobi_ssor_convergence",
    "plot_ssor_omega_sensitivity",
    "plot_final_solvers_benchmark_bars",
    "plot_final_solvers_isotime_tradeoff",
    "plot_final_solvers_convergence_duality",
    "spectral_analysis",
    "solver_synthesis",
    "casulli_stage5",
]

spectral_analysis = _spectral_analysis
solver_synthesis = _solver_synthesis
casulli_stage5 = _casulli_stage5
