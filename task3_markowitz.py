"""
Task 3: Markowitz Mean-Variance Portfolio Optimization in CVXPY
================================================================
Formulates and solves the long-only, fully-invested Markowitz Mean-Variance QP:

    min_{w}      gamma * (w^T Sigma w) - mu^T w
    subject to   sum(w) == 1        (exact budget allocation)
                 w >= 0             (long-only constraint)

Displays solver execution status, outputs optimal allocation weights across
key portfolios (Global Minimum Variance, Balanced Risk-Aversion, Max Sharpe),
and performs a full risk-return trade-off (Efficient Frontier) analysis.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt


OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_market_data():
    """Define a realistic 6-asset universe with expected returns mu and covariance Sigma."""
    assets = [
        "US Large Cap",
        "Tech Growth",
        "Intl Equities",
        "Corp Bonds",
        "US Treasuries",
        "Gold",
    ]
    # Annualized expected returns
    mu = np.array([0.095, 0.135, 0.088, 0.052, 0.036, 0.058], dtype=float)

    # Annualized volatilities
    vol = np.array([0.16, 0.24, 0.18, 0.075, 0.055, 0.14], dtype=float)

    # Symmetric positive-definite correlation matrix
    corr = np.array([
        [ 1.00,  0.82,  0.76,  0.22, -0.18,  0.05],
        [ 0.82,  1.00,  0.68,  0.15, -0.22,  0.02],
        [ 0.76,  0.68,  1.00,  0.25, -0.12,  0.12],
        [ 0.22,  0.15,  0.25,  1.00,  0.62,  0.18],
        [-0.18, -0.22, -0.12,  0.62,  1.00,  0.25],
        [ 0.05,  0.02,  0.12,  0.18,  0.25,  1.00],
    ], dtype=float)

    Sigma = np.outer(vol, vol) * corr
    # Verify convexity condition: Sigma must be positive semidefinite
    eigvals = np.linalg.eigvalsh(Sigma)
    assert np.all(eigvals > 0), f"Covariance matrix is not positive definite: min eig={eigvals.min()}"
    return assets, mu, Sigma, eigvals


def solve_markowitz_qp(mu: np.ndarray, Sigma: np.ndarray, gamma: float):
    """Solve Markowitz Mean-Variance QP in CVXPY with exact budget & long-only constraints."""
    n = len(mu)
    w = cp.Variable(n, name="weights")

    portfolio_return = mu @ w
    portfolio_variance = cp.quad_form(w, cp.psd_wrap(Sigma))

    objective = cp.Minimize(gamma * portfolio_variance - portfolio_return)
    constraints = [
        cp.sum(w) == 1.0,  # Exact budget allocation
        w >= 0.0,          # Long-only constraint
    ]
    problem = cp.Problem(objective, constraints)
    solver_used = cp.CLARABEL if cp.CLARABEL in cp.installed_solvers() else cp.OSQP
    problem.solve(solver=solver_used)

    w_opt = np.maximum(0.0, np.asarray(w.value, dtype=float).ravel())
    # Keep raw solver residuals before rounding for accurate verification
    raw_sum_err = float(abs(np.sum(w.value) - 1.0))
    raw_min_w = float(np.min(w.value))

    exp_ret = float(mu @ w_opt)
    exp_vol = float(np.sqrt(w_opt @ Sigma @ w_opt))

    return {
        "gamma": gamma,
        "status": problem.status,
        "solver": str(solver_used),
        "solve_time_s": problem.solver_stats.solve_time,
        "obj_value": float(problem.value),
        "weights": w_opt,
        "expected_return": exp_ret,
        "volatility": exp_vol,
        "budget_residual": raw_sum_err,
        "min_weight": raw_min_w,
    }


def solve_min_variance(mu: np.ndarray, Sigma: np.ndarray):
    """Solve the Global Minimum Variance (GMV) portfolio."""
    n = len(mu)
    w = cp.Variable(n)
    problem = cp.Problem(
        cp.Minimize(cp.quad_form(w, cp.psd_wrap(Sigma))),
        [cp.sum(w) == 1.0, w >= 0.0],
    )
    solver_used = cp.CLARABEL if cp.CLARABEL in cp.installed_solvers() else cp.OSQP
    problem.solve(solver=solver_used)
    w_opt = np.maximum(0.0, np.asarray(w.value, dtype=float).ravel())
    return {
        "gamma": float("inf"),
        "status": problem.status,
        "solver": str(solver_used),
        "solve_time_s": problem.solver_stats.solve_time,
        "obj_value": float(problem.value),
        "weights": w_opt,
        "expected_return": float(mu @ w_opt),
        "volatility": float(np.sqrt(w_opt @ Sigma @ w_opt)),
        "budget_residual": float(abs(np.sum(w.value) - 1.0)),
        "min_weight": float(np.min(w.value)),
    }


def plot_efficient_frontier(assets, mu, Sigma, frontier_runs, gmv, balanced, max_sharpe, rf, save_path: Path):
    """Plot Efficient Frontier, Monte Carlo feasible cloud, and key optimal portfolios."""
    rng = np.random.default_rng(42)
    mc_weights = rng.dirichlet(np.ones(len(assets)), size=4000)
    mc_rets = mc_weights @ mu
    mc_vols = np.sqrt(np.einsum("ij,jk,ik->i", mc_weights, Sigma, mc_weights))
    mc_sharpe = (mc_rets - rf) / mc_vols

    f_vols = [r["volatility"] * 100 for r in frontier_runs]
    f_rets = [r["expected_return"] * 100 for r in frontier_runs]
    f_sharpe = [(r["expected_return"] - rf) / r["volatility"] for r in frontier_runs]

    fig, ax = plt.subplots(figsize=(10.5, 6.5))

    sc_mc = ax.scatter(mc_vols * 100, mc_rets * 100, c=mc_sharpe, cmap="Greys", alpha=0.28, s=12, label="Random Feasible Portfolios")
    sc_ef = ax.scatter(f_vols, f_rets, c=f_sharpe, cmap="viridis", s=45, zorder=4, label="Efficient Frontier (CVXPY)")
    ax.plot(f_vols, f_rets, color="#1f4e78", lw=2.0, alpha=0.75, zorder=3)
    cbar = fig.colorbar(sc_ef, ax=ax)
    cbar.set_label(f"Sharpe Ratio (rf = {rf:.1%})", fontsize=10)

    # Individual assets
    asset_vols = np.sqrt(np.diag(Sigma)) * 100
    asset_rets = mu * 100
    ax.scatter(asset_vols, asset_rets, marker="^", s=90, c="#d62728", edgecolors="white", zorder=5, label="Individual Assets")
    for name, v, r in zip(assets, asset_vols, asset_rets):
        ax.annotate(name, (v, r), xytext=(6, 4), textcoords="offset points", fontsize=8.5, color="#333333")

    # Highlight special portfolios
    highlights = [
        ("Min Variance (GMV)", gmv, "D", "#1b9e77"),
        ("Balanced (gamma=2.0)", balanced, "s", "#ff7f0e"),
        ("Max Sharpe (Tangency)", max_sharpe, "*", "#e7298a"),
    ]
    for label, port, marker, color in highlights:
        ms = 220 if marker == "*" else 110
        ax.scatter(
            port["volatility"] * 100, port["expected_return"] * 100,
            marker=marker, s=ms, c=color, edgecolors="black", linewidths=1.0, zorder=6,
            label=f"{label}: E[R]={port['expected_return']:.2%}, Vol={port['volatility']:.2%}"
        )

    # Capital Allocation Line (CAL) through Max Sharpe
    sharpe_max = (max_sharpe["expected_return"] - rf) / max_sharpe["volatility"]
    x_cal = np.linspace(0, max(asset_vols) * 1.05, 100)
    y_cal = rf * 100 + sharpe_max * x_cal
    ax.plot(x_cal, y_cal, ls="--", lw=1.4, color="#e7298a", alpha=0.85, label=f"Capital Allocation Line (Sharpe={sharpe_max:.2f})")

    ax.set_title("Task 3: Markowitz Mean-Variance Efficient Frontier (Long-Only, Sum(w)=1)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Annualized Portfolio Volatility / Risk (%)", fontsize=11)
    ax.set_ylabel("Annualized Expected Return (%)", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_allocation_tradeoff(assets, frontier_runs, save_path: Path):
    """Plot how optimal portfolio weights shift along the risk-return spectrum."""
    vols = [r["volatility"] * 100 for r in frontier_runs]
    rets = [r["expected_return"] * 100 for r in frontier_runs]
    weights = np.array([r["weights"] * 100 for r in frontier_runs]).T  # shape (n_assets, n_points)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))

    # Stacked area chart of weights vs volatility
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#17becf", "#e377c2"]
    ax1.stackplot(vols, weights, labels=assets, colors=colors, alpha=0.88)
    ax1.set_title("Optimal Asset Allocation vs. Portfolio Risk", fontweight="bold")
    ax1.set_xlabel("Annualized Portfolio Volatility (%)")
    ax1.set_ylabel("Portfolio Weight (%)")
    ax1.set_xlim(min(vols), max(vols))
    ax1.set_ylim(0, 100)
    ax1.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    ax1.grid(alpha=0.2)

    # Risk-return and Sharpe curve vs log(gamma)
    gammas = [r["gamma"] for r in frontier_runs]
    sharpes = [(r["expected_return"] - 0.02) / r["volatility"] for r in frontier_runs]
    ax2.semilogx(gammas, rets, "o-", ms=3.5, lw=2, color="#1f77b4", label="Expected Return (%)")
    ax2.semilogx(gammas, vols, "s-", ms=3.5, lw=2, color="#d62728", label="Volatility (%)")
    ax2_r = ax2.twinx()
    l_s = ax2_r.semilogx(gammas, sharpes, "^--", ms=3.5, lw=1.8, color="#2ca02c", label="Sharpe Ratio")
    ax2.set_title("Risk-Return Trade-Off Across Risk Aversion (gamma)", fontweight="bold")
    ax2.set_xlabel("Risk Aversion Parameter gamma (log scale)")
    ax2.set_ylabel("Annualized Rate (%)")
    ax2_r.set_ylabel("Sharpe Ratio (rf = 2.0%)", color="#2ca02c")
    ax2.grid(alpha=0.25)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)

    fig.suptitle("Task 3: Markowitz Allocation Dynamics & Risk-Return Trade-Off", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def print_portfolio_table(title: str, assets: list[str], port: dict, rf: float = 0.02):
    sharpe = (port["expected_return"] - rf) / port["volatility"]
    print(f"\n--- {title} ---")
    print(f"  Solver Status    : {port['status']} (solver={port['solver']}, time={port['solve_time_s']:.5f}s)")
    print(f"  Objective Value  : {port['obj_value']:.6f}")
    print(f"  Budget Residual  : |sum(w) - 1| = {port['budget_residual']:.3e} | min(w_i) = {port['min_weight']:.3e}")
    print(f"  Expected Return  : {port['expected_return']:.4%} | Volatility: {port['volatility']:.4%} | Sharpe (rf=2%): {sharpe:.4f}")
    print("  Optimal Weights  :")
    for name, wt in zip(assets, port["weights"]):
        bar = "#" * int(round(wt * 30))
        print(f"    {name:<15s}: {wt:8.4%}  {bar}")


def main():
    rf = 0.02
    assets, mu, Sigma, eigvals = get_market_data()

    print("=" * 85)
    print("TASK 3: MARKOWITZ MEAN-VARIANCE OPTIMIZATION IN CVXPY")
    print("=" * 85)
    print(f"Covariance eigenvalues (all > 0 confirms convexity): {np.round(eigvals, 6)}")

    # 1. Solve key reference portfolios
    gmv = solve_min_variance(mu, Sigma)
    balanced = solve_markowitz_qp(mu, Sigma, gamma=2.0)

    # 2. Trace Efficient Frontier across risk-aversion gamma
    gammas = np.geomspace(0.05, 80.0, 60)
    frontier_runs = [solve_markowitz_qp(mu, Sigma, float(g)) for g in gammas]
    # Verify every single run solved cleanly
    assert all(r["status"] == cp.OPTIMAL for r in frontier_runs), "Some frontier solves did not reach OPTIMAL status!"

    max_sharpe = max(frontier_runs, key=lambda r: (r["expected_return"] - rf) / r["volatility"])

    print_portfolio_table("1. Balanced Risk-Aversion Portfolio (gamma = 2.0)", assets, balanced, rf)
    print_portfolio_table("2. Global Minimum Variance Portfolio (GMV)", assets, gmv, rf)
    print_portfolio_table(f"3. Maximum Sharpe Ratio Portfolio (gamma = {max_sharpe['gamma']:.3f})", assets, max_sharpe, rf)

    print("\n--- Risk-Return Trade-Off Sweep (Selected gamma points) ---")
    print(f"{'gamma':>8s} | {'Return':>8s} | {'Risk(Vol)':>9s} | {'Sharpe':>7s} | {'Top Holding':<24s} | {'Status'}")
    print("-" * 80)
    for idx in np.linspace(0, len(frontier_runs) - 1, 10, dtype=int):
        r = frontier_runs[idx]
        sharpe = (r["expected_return"] - rf) / r["volatility"]
        top_i = int(np.argmax(r["weights"]))
        top_str = f"{assets[top_i]} ({r['weights'][top_i]:.1%})"
        print(f"{r['gamma']:8.3f} | {r['expected_return']:7.2%} | {r['volatility']:8.2%} | {sharpe:7.3f} | {top_str:<24s} | {r['status']}")

    plot_efficient_frontier(assets, mu, Sigma, frontier_runs, gmv, balanced, max_sharpe, rf, OUT_DIR / "task3_efficient_frontier.png")
    plot_allocation_tradeoff(assets, frontier_runs, OUT_DIR / "task3_allocation_tradeoff.png")
    print(f"\nSaved plots:\n  - {OUT_DIR / 'task3_efficient_frontier.png'}\n  - {OUT_DIR / 'task3_allocation_tradeoff.png'}")


if __name__ == "__main__":
    main()
