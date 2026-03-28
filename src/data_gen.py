import numpy as np
from typing import List, Tuple


def grad_linear(x_i: np.ndarray, A_i: np.ndarray, b_i: np.ndarray) -> np.ndarray:
    """Exact gradient of the local linear regression loss.

    fi(x) = ||Ai x - bi||^2_2
    ∇fi(x) = 2 Ai^T (Ai x - bi)

    Args:
        x_i: parameter vector for agent i, shape (d,)
        A_i: local data matrix, shape (m, d)
        b_i: local label vector, shape (m,)

    Returns:
        gradient, shape (d,)
    """
    return 2.0 * A_i.T @ (A_i @ x_i - b_i)


def generate_linear_regression_data(
    N: int,
    m: int = 50,
    d: int = 50,
    mu: float = 0.1,
    L: float = 1.0,
    seed: int = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], np.ndarray]:
    """Generate synthetic distributed linear regression data.

    Each agent i holds:
        fi(w) = ||Ai w - bi||^2_2

    The Hessian is constant: ∇²fi = 2 Ai^T Ai.  To prescribe the per-agent
    strong-convexity and smoothness constants we fix the singular values of Ai:

        μ = λmin(2 Ai^T Ai) = 2 sigma min(Ai)^2  ⟹  sigma min(Ai) = √(μ/2)
        L = λmax(2 Ai^T Ai) = 2 sigma max(Ai)^2  ⟹  sigma max(Ai) = √(L/2)

    All intermediate singular values are sampled uniformly in [sigma min, sigma max],
    giving each agent a different (but bounded) condition number - reproducing
    the data-heterogeneity regime in [34] of the paper.

    The per-agent local optima w*_i are chosen randomly, and the corresponding
    labels are set to bi = Ai w*_i so that ∇fi(w*_i) = 0.

    The global optimum x* satisfies Σ_i ∇fi(x*) = 0, i.e.
        (Σ_i Ai^T Ai) x* = Σ_i Ai^T bi

    Args:
        N:    number of agents.
        m:    local data samples per agent   (default m = 50).
        d:    parameter dimension            (default d = 50).
        mu:   strong-convexity constant      (default μ = 0.1).
        L:    Lipschitz-smoothness constant  (default L = 1.0).
        seed: optional random seed for reproducibility.

    Returns:
        A_list:       length-N list of matrices Ai, each shape (m, d).
        b_list:       length-N list of label vectors bi, each shape (m,).
        w_star_list:  length-N list of local optima w*_i, each shape (d,).
        x_star:       global optimum, shape (d,).
    """
    rng = np.random.default_rng(seed)

    sigma_min = np.sqrt(mu / 2.0)
    sigma_max = np.sqrt(L  / 2.0)
    k = min(m, d)  # number of non-zero singular values

    A_list: List[np.ndarray] = []
    b_list: List[np.ndarray] = []
    w_star_list: List[np.ndarray] = []

    for _ in range(N):
        # left factor U  (m × k) 
        # QR of a tall random Gaussian gives well-distributed orthonormal cols
        Z_m = rng.standard_normal((m, k))
        U, _ = np.linalg.qr(Z_m)          # (m, k) orthonormal columns

        # right factor V^T  (k × d) 
        Z_d = rng.standard_normal((d, k))
        V, _ = np.linalg.qr(Z_d)          # (d, k) orthonormal columns
        Vh = V.T                           # (k, d)

        # singular values in [sigma_min, sigma_max] 
        # fix first/last to guarantee the prescribed extremes are achieved
        sigmas = rng.uniform(sigma_min, sigma_max, k)
        sigmas[0]  = sigma_max
        sigmas[-1] = sigma_min

        Ai = U @ np.diag(sigmas) @ Vh      # (m, d)

        # local optimum and labels generation
        w_i_star = rng.standard_normal(d)
        bi = Ai @ w_i_star                 # ∇fi(w*_i) = 0 by construction

        A_list.append(Ai)
        b_list.append(bi)
        w_star_list.append(w_i_star)

    # ── global optimum ───────────────────────────────────────────────────────
    # Solve (Σ_i Ai^T Ai) x* = Σ_i Ai^T bi  (optimisation of the average)
    H = sum(A.T @ A for A in A_list)             # (d, d)
    c = sum(A.T @ b for A, b in zip(A_list, b_list))  # (d,)
    x_star = np.linalg.solve(H, c)

    return A_list, b_list, w_star_list, x_star
