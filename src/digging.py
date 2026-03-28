import numpy as np
from typing import Callable, List, Optional

from data_gen import grad_linear 


# ---------------------------------------------------------------------------
# DIGing with local updates  (Algorithm 1 from the paper)
# ---------------------------------------------------------------------------

def DIGing_with_local_updates(
    W: np.ndarray,
    A_list: List[np.ndarray],
    b_list: List[np.ndarray],
    x_star: np.ndarray,
    tau: int,
    T: int,
    alpha: float,
    grad_fn: Optional[Callable] = None,
) -> np.ndarray:
    """DIGing algorithm with local updates (Algorithm 1).

    Performs K = T * tau total gradient steps.  Every tau-th step is a
    *communication* step (mixing matrix W applied); the remaining steps are
    *local* (identity mixing).  Gradient tracking (y variable) corrects for
    data heterogeneity and ensures exact convergence to x*.

    Algorithm update rules at iteration k (0-indexed):

        Communication step  (k+1 is a multiple of tau):
            x^{k+1} = W x^k - α y^k
            y^{k+1} = W y^k + g^{k+1} - g^k

        Local update step   (otherwise):
            x^{k+1} = x^k - α y^k
            y^{k+1} = y^k  + g^{k+1} - g^k

    where g^k_i = ∇fi(x^k_i) and the state matrices X, Y ∈ R^{d×N}
    store each agent's vector as a column.

    Initialisation: x^0_i = 0,  y^0_i = g^0_i = ∇fi(0)

    Args:
        W:        (N, N) doubly-stochastic symmetric mixing matrix.
        A_list:   length-N list of local data matrices Ai, each (m, d).
        b_list:   length-N list of local label vectors bi, each (m,).
        x_star:   global optimum, shape (d,).  Used only for error tracking.
        tau:      number of local gradient steps per communication round.
        T:        number of communication rounds (x-axis in Fig 3).
        alpha:    fixed step size α > 0.
        grad_fn:  optional callable ``grad_fn(x_i, i) -> (d,)`` that returns
                  the gradient of fi at x_i.  Defaults to the linear regression
                  gradient using A_list and b_list.

    Returns:
        errors: np.ndarray of shape (T+1,).
                errors[t] = (1/N) Σ_i ||x_i^{t*tau} - x*||^2,
                i.e. the mean squared optimisation error recorded after each
                communication round (and at initialisation).
    """
    N = W.shape[0]
    d = x_star.shape[0]
    K = T * tau

    if grad_fn is None:
        def grad_fn(x_i: np.ndarray, i: int) -> np.ndarray:
            return grad_linear(x_i, A_list[i], b_list[i])

    # Initialise 
    # x^0_i = 0,  y^0_i = g^0_i = ∇fi(0)
    X = np.zeros((d, N))                                          # (d, N)
    G = np.column_stack([grad_fn(X[:, i], i) for i in range(N)]) # (d, N)
    Y = G.copy()

    errors = np.empty(T + 1)
    errors[0] = _mean_sq_error(X, x_star)

    comm_round = 0
    for k in range(K):
        is_comm = ((k + 1) % tau == 0)

        #x update
        if is_comm:
            X_new = X @ W - alpha * Y   # consensus + gradient step
        else:
            X_new = X - alpha * Y       # pure local gradient step

        # gradient at new x 
        G_new = np.column_stack([grad_fn(X_new[:, i], i) for i in range(N)])

        # y (gradient tracker) update
        if is_comm:
            Y_new = Y @ W + G_new - G
        else:
            Y_new = Y + G_new - G

        X, G, Y = X_new, G_new, Y_new

        if is_comm:
            comm_round += 1
            errors[comm_round] = _mean_sq_error(X, x_star)

    return errors

def _mean_sq_error(X: np.ndarray, x_star: np.ndarray) -> float:
    """(1/N) Σ_i ||x_i - x*||^2  where X is (d, N)."""
    diff = X - x_star[:, None]   # broadcast x_star over agents
    return float(np.mean(np.sum(diff ** 2, axis=0)))
