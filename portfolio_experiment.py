"""
Markowitz Mean-Variance Portfolio Optimization via CVXPY
======================================================
Solves the long-only, exact-budget Convex QP across five ETF asset classes:

    min_{w}   gamma * (w^T Sigma w) - mu^T w
    s.t.      sum(w) == 1,  w >= 0
"""

from pathlib import Path
import numpy as np
import cvxpy as cp

from plotting import save_markowitz_figures


FIG_DIR = Path(__file__).resolve().parent / "figures"

ASSETS = ["SPY (US Equity)", "EFA (Intl Equity)", "AGG (US Bonds)", "TLT (Treasuries)", "GLD (Gold)"]

# Annualized expected return vector (mu) and covariance matrix (Sigma)
MU = np.array([0.095, 0.082, 0.045, 0.038, 0.056])

SIGMA = np.array([
    [ 0.02560,  0.02090,  0.00192, -0.00440,  0.00112],
    [ 0.02090,  0.03240,  0.00216, -0.00336,  0.00252],
    [ 0.00192,  0.00216,  0.00360,  0.00420,  0.00168],
    [-0.00440, -0.00336,  0.00420,  0.01960,  0.00490],
    [ 0.00112,  0.00252,  0.00168,  0.00490,  0.01960],
])


def solve_portfolio(gamma: float):
    w = cp.Variable(len(ASSETS))
    prob = cp.Problem(
        cp.Minimize(gamma * cp.quad_form(w, SIGMA) - MU @ w),
        [cp.sum(w) == 1.0, w >= 0.0],
    )
    prob.solve(solver=cp.CLARABEL)

    weights = np.maximum(0.0, np.asarray(w.value, dtype=float))
    ret = float(MU @ weights)
    vol = float(np.sqrt(weights @ SIGMA @ weights))
    return {
        "gamma": gamma,
        "status": prob.status,
        "solver": prob.solver_stats.solver_name,
        "weights": weights,
        "return": ret,
        "volatility": vol,
        "sharpe": (ret - 0.02) / vol,
        "budget_err": float(abs(np.sum(w.value) - 1.0)),
        "min_w": float(np.min(w.value)),
    }


def main():
    eigvals = np.linalg.eigvalsh(SIGMA)
    assert np.all(eigvals > 0), "Covariance matrix must be positive definite"
    print(f"Covariance min eigenvalue: {eigvals.min():.6f} (> 0 confirms convex QP)\n")

    # Risk-return trade-off sweep across risk aversion gamma
    gammas = np.geomspace(0.1, 60.0, 50)
    frontier = [solve_portfolio(float(g)) for g in gammas]
    assert all(r["status"] == cp.OPTIMAL for r in frontier)

    max_sharpe = max(frontier, key=lambda r: r["sharpe"])
    min_var = frontier[-1]
    balanced = solve_portfolio(gamma=2.5)

    for name, port in [("Balanced (gamma=2.5)", balanced), ("Max Sharpe", max_sharpe), ("Defensive (gamma=60)", min_var)]:
        print(f"--- {name} | status={port['status']} ({port['solver']}) | budget_err={port['budget_err']:.2e} | min_w={port['min_w']:.2e} ---")
        print(f"Return={port['return']:.2%}, Volatility={port['volatility']:.2%}, Sharpe={port['sharpe']:.3f}")
        for asset, wt in zip(ASSETS, port["weights"]):
            print(f"  {asset:<18s}: {wt:6.2%}")
        print()

    print("--- Risk-Return Trade-Off Summary ---")
    for idx in np.linspace(0, len(frontier) - 1, 6, dtype=int):
        r = frontier[idx]
        print(f"gamma={r['gamma']:6.2f} | Return={r['return']:6.2%} | Risk(Vol)={r['volatility']:6.2%} | Sharpe={r['sharpe']:.3f} | {r['status']}")
    print()

    save_markowitz_figures(ASSETS, MU, SIGMA, frontier, balanced, max_sharpe, min_var, FIG_DIR)
    print(f"Saved plots to {FIG_DIR}")


if __name__ == "__main__":
    main()
