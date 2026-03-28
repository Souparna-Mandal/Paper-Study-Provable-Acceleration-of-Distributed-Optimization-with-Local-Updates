"""Plotting utilities for the DIGing paper experiments."""

from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np


def plot_fig_reg( results: Dict, save_path: Optional[str] = None,) -> plt.Figure:
    """Render Fig 3: optimisation error vs communication rounds.

    Expects the results dict produced by regression.run_linear_regression_experiment().

    Args:
        results:   output of run_linear_regression_experiment().
        save_path: optional file path; if given the figure is saved there.

    Returns:
        fig: the matplotlib Figure.
    """
    meta       = results["meta"]
    topologies = results["topologies"]
    tau_list   = meta["tau_list"]
    T_plot     = meta["T_plot"]
    N, m, d    = meta["N"], meta["m"], meta["d"]
    mu, L      = meta["mu"], meta["L"]

    comm_rounds = np.arange(T_plot + 1)
    colours     = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig, axes = plt.subplots(1, len(topologies), figsize=(5 * len(topologies), 5),
                             sharey=False)
    if len(topologies) == 1:
        axes = [axes]

    for ax, (title, topo) in zip(axes, topologies.items()):
        for idx, tau in enumerate(tau_list):
            run      = topo[tau]
            errors   = run["errors"]
            alpha_star = run["alpha_star"]

            ax.semilogy(
                comm_rounds,
                np.maximum(errors, 1e-16),
                label=f"τ={tau},  α*={alpha_star:.2f}",
                color=colours[idx % len(colours)],
            )

        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Communication Rounds")
        ax.set_ylabel("Optimisation Error  (1/N Σ||xᵢ − x*||²)")
        ax.legend(fontsize=8)
        ax.grid(True, which="both", linestyle="--", alpha=0.4)

    fig.suptitle(
        "Fig 3 – DIGing with Local Updates: Linear Regression\n"
        f"N={N} agents,  m={m},  d={d},  μ={mu},  L={L}",
        fontsize=12,
    )
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved → {save_path}")

    return fig
