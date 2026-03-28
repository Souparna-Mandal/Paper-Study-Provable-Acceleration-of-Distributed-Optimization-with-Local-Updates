"""Linear regression experiment utilities for the DIGing paper (Fig 3).

Provides:
    grid_search_alpha                find alpha* for a given (graph, τ) pair
    run_linear_regression_experiment  full Fig-3 computation, returns results
                                       dict ready for plot.plot_fig_reg()
"""

from typing import Dict, List, Optional

import numpy as np

from data_gen import generate_linear_regression_data
from digging import DIGing_with_local_updates
from graph_gen import (
    generate_graph_all_to_all,
    generate_graph_ring,
    generate_graph_erdos_renyl,
)


def grid_search_alpha(
    W: np.ndarray,
    A_list: List[np.ndarray],
    b_list: List[np.ndarray],
    x_star: np.ndarray,
    tau: int,
    T_grid: int,
    alpha_min: float = 0.01,
    alpha_max: float = 0.80,
    alpha_step: float = 0.01,
) -> tuple:
    """Find the step size that minimises the final-round error via grid search.

    Sweeps α ∈ [alpha_min, alpha_max] with resolution alpha_step, runs DIGing
    for T_grid communication rounds at each candidate, and returns the α that
    achieves the lowest error at round T_grid.  Matches the paper's procedure
    (Sec. IV-B and V-A: grid over [0.01, 0.80] with Δ=0.01).

    Args:
        W:          (N, N) doubly-stochastic mixing matrix.
        A_list:     local data matrices Ai, each (m, d).
        b_list:     local label vectors bi, each (m,).
        x_star:     global optimum, shape (d,).
        tau:        number of local updates per communication round.
        T_grid:     communication rounds run per candidate α.
        alpha_min:  grid lower bound.
        alpha_max:  grid upper bound.
        alpha_step: grid resolution.

    Returns:
        (alpha_star, best_final_error)
    """
    best_alpha = alpha_min
    best_error = np.inf

    for alpha in np.arange(alpha_min, alpha_max + alpha_step / 2, alpha_step):
        errors = DIGing_with_local_updates(
            W, A_list, b_list, x_star, tau=tau, T=T_grid, alpha=alpha
        )
        if errors[-1] < best_error:
            best_error = errors[-1]
            best_alpha = float(alpha)

    return best_alpha, best_error


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_linear_regression_experiment(
    N: int = 4,
    m: int = 50,
    d: int = 50,
    mu: float = 0.1,
    L: float = 1.0,
    seed: int = 42,
    tau_list: Optional[List[int]] = None,
    T_plot: int = 80,
    T_grid: int = 30,
    verbose: bool = True,
) -> Dict:
    """Run the Fig-3 linear regression experiment and return raw results.

    For every combination of graph topology and τ ∈ tau_list:
      1. Grid-searches the optimal step size α* (using T_grid rounds).
      2. Runs DIGing for T_plot communication rounds with α*.
      3. Records the per-round optimisation error (1/N) Σ||xᵢ − x*||².

    Results are returned as a nested dict so that plot.plot_fig_reg() can
    render them independently.

    Args:
        N:        agents  (paper: 4).
        m:        local samples per agent  (paper: 50).
        d:        parameter dimension      (paper: 50).
        mu:       strong-convexity constant (paper: 0.1).
        L:        Lipschitz constant        (paper: 1.0).
        seed:     random seed.
        tau_list: τ values to compare (default [1, 2, 4, 8]).
        T_plot:   communication rounds on x-axis.
        T_grid:   communication rounds used for the grid search.
        verbose:  print progress.

    Returns:
        results dict with structure::

            {
                "meta": {"N": N, "m": m, "d": d, "mu": mu, "L": L,
                         "T_plot": T_plot, "tau_list": tau_list},
                "topologies": {
                    topology_label: {
                        "W": np.ndarray,          # (N, N) mixing matrix
                        tau: {
                            "alpha_star": float,
                            "errors":     np.ndarray  # shape (T_plot+1,)
                        },
                        ...
                    },
                    ...
                },
                "A_list": [...],   # kept for reference / further analysis
                "b_list": [...],
                "x_star": np.ndarray,
            }
    """
    if tau_list is None:
        tau_list = [1, 2, 4, 8]

    if verbose:
        print(f"Generating data  (N={N}, m={m}, d={d}, μ={mu}, L={L}, seed={seed})")
    A_list, b_list, _, x_star = generate_linear_regression_data(
        N, m, d, mu=mu, L=L, seed=seed
    )

    topology_builders = {
        "(a) All-to-All":        lambda: generate_graph_all_to_all(N)[1],
        "(b) Ring":              lambda: generate_graph_ring(N)[1],
        "(c) Erdős–Rényi p=0.6": lambda: generate_graph_erdos_renyl(0.6, N)[1],
    }

    topologies: Dict = {}
    for label, build_W in topology_builders.items():
        W = build_W()
        entry: Dict = {"W": W}

        for tau in tau_list:
            if verbose:
                print(f"  {label}  τ={tau}: grid search …", end="", flush=True)
            alpha_star, _ = grid_search_alpha(
                W, A_list, b_list, x_star, tau=tau, T_grid=T_grid
            )
            if verbose:
                print(f" α*={alpha_star:.3f}")

            errors = DIGing_with_local_updates(
                W, A_list, b_list, x_star, tau=tau, T=T_plot, alpha=alpha_star
            )
            entry[tau] = {"alpha_star": alpha_star, "errors": errors}

        topologies[label] = entry

    return {
        "meta": {
            "N": N, "m": m, "d": d, "mu": mu, "L": L,
            "T_plot": T_plot, "tau_list": tau_list,
        },
        "topologies": topologies,
        "A_list": A_list,
        "b_list": b_list,
        "x_star": x_star,
    }
