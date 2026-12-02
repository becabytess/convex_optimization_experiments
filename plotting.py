"""Dedicated plotting utilities for SVM and Markowitz experiments."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def save_svm_figures(X_tr: np.ndarray, y_tr: np.ndarray, runs: list[dict], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    _plot_svm_boundaries(X_tr, y_tr, runs, out_dir / "svm_boundaries.png")
    _plot_svm_sensitivity(runs, out_dir / "svm_c_sensitivity.png")


def _plot_svm_boundaries(X_tr, y_tr, runs, save_path: Path):
    pick = [runs[0], runs[1], runs[2], runs[4]]  # C = 0.1, 0.5, 1.0, 100.0
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5), sharex=True, sharey=True)

    x0_min, x0_max = X_tr[:, 0].min() - 0.5, X_tr[:, 0].max() + 0.5
    x1_min, x1_max = X_tr[:, 1].min() - 0.5, X_tr[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x0_min, x0_max, 220), np.linspace(x1_min, x1_max, 220))
    grid = np.c_[xx.ravel(), yy.ravel()]
    xs = np.linspace(x0_min, x0_max, 200)

    for ax, r in zip(axes.ravel(), pick):
        w_q, b_q = r["w_qp"], r["b_qp"]
        w_s, b_s = r["w_svc"], r["b_svc"]
        Z = (grid @ w_q + b_q).reshape(xx.shape)

        ax.contourf(xx, yy, Z, levels=[-1e9, 0, 1e9], colors=["#fde8e8", "#e8f2fc"], alpha=0.75)
        ax.scatter(X_tr[y_tr == -1, 0], X_tr[y_tr == -1, 1], c="#c0392b", s=24, alpha=0.85, label="Malignant (-1)")
        ax.scatter(X_tr[y_tr == 1, 0], X_tr[y_tr == 1, 1], c="#2980b9", s=24, alpha=0.85, label="Benign (+1)")

        sv = r["alpha"] > 1e-4
        ax.scatter(X_tr[sv, 0], X_tr[sv, 1], s=85, facecolors="none", edgecolors="#111111", lw=0.9, label=f"SVs ({sv.sum()})")

        ax.plot(xs, -(w_q[0] * xs + b_q) / w_q[1], color="#111111", lw=2.2, label="CVXPY QP")
        ax.plot(xs, -(w_q[0] * xs + b_q - 1) / w_q[1], color="#111111", lw=0.9, ls=":")
        ax.plot(xs, -(w_q[0] * xs + b_q + 1) / w_q[1], color="#111111", lw=0.9, ls=":")
        ax.plot(xs, -(w_s[0] * xs + b_s) / w_s[1], color="#27ae60", lw=1.9, ls="--", label="LinearSVC")

        ax.set_xlim(x0_min, x0_max)
        ax.set_ylim(x1_min, x1_max)
        ax.set_title(f"C = {r['C']:g} | Margin = {r['margin']:.3f} | Test Acc = {r['test_acc_qp']:.1%}", fontweight="bold", fontsize=10.5)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=7.8, framealpha=0.9)

    fig.suptitle("Soft-Margin SVM (Breast Cancer): CVXPY QP vs. LinearSVC", fontsize=13, fontweight="bold", y=0.98)
    fig.supxlabel("Mean Radius (standardized)")
    fig.supylabel("Mean Concave Points (standardized)")
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.95])
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def _plot_svm_sensitivity(runs, save_path: Path):
    cs = [r["C"] for r in runs]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    axes[0].semilogx(cs, [r["train_acc"] * 100 for r in runs], "o-", lw=2, label="CVXPY Train")
    axes[0].semilogx(cs, [r["test_acc_qp"] * 100 for r in runs], "s-", lw=2, label="CVXPY Test")
    axes[0].semilogx(cs, [r["test_acc_svc"] * 100 for r in runs], "x--", ms=8, lw=1.8, label="LinearSVC Test")
    axes[0].set_title("Accuracy vs. Penalty C", fontweight="bold")
    axes[0].set_xlabel("C (log scale)")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(85, 98)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    ax1_r = axes[1].twinx()
    l1 = axes[1].semilogx(cs, [r["margin"] for r in runs], "o-", color="#2980b9", lw=2, label="Margin (2/||w||)")
    l2 = ax1_r.semilogx(cs, [r["w_norm"] for r in runs], "s--", color="#c0392b", lw=2, label="||w||_2")
    axes[1].set_title("Margin Width & ||w||_2 vs. C", fontweight="bold")
    axes[1].set_xlabel("C (log scale)")
    axes[1].set_ylabel("Margin", color="#2980b9")
    ax1_r.set_ylabel("||w||_2", color="#c0392b")
    axes[1].grid(alpha=0.3)
    axes[1].legend(l1 + l2, [x.get_label() for x in l1 + l2], loc="center right", fontsize=8.5)

    axes[2].semilogx(cs, [r["n_sv"] for r in runs], "o-", color="#27ae60", lw=2, label="Support Vectors")
    axes[2].semilogx(cs, [r["n_slack"] for r in runs], "d--", color="#e67e22", lw=2, label="Margin Violators (xi > 0)")
    axes[2].set_title("Support Vectors & Violations vs. C", fontweight="bold")
    axes[2].set_xlabel("C (log scale)")
    axes[2].set_ylabel("Training Sample Count")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8.5)

    fig.suptitle("Hyperparameter Analysis Across Error Penalties (C)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_markowitz_figures(assets, mu, sigma, frontier, balanced, max_sharpe, min_var, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    _plot_frontier(assets, mu, sigma, frontier, balanced, max_sharpe, min_var, out_dir / "markowitz_frontier.png")
    _plot_weights(assets, frontier, out_dir / "markowitz_weights.png")


def _plot_frontier(assets, mu, sigma, frontier, balanced, max_sharpe, min_var, save_path: Path):
    rng = np.random.default_rng(7)
    mc_w = rng.dirichlet(np.ones(len(assets)), size=3000)
    mc_r = mc_w @ mu * 100
    mc_v = np.sqrt(np.einsum("ij,jk,ik->i", mc_w, sigma, mc_w)) * 100

    f_v = [r["volatility"] * 100 for r in frontier]
    f_r = [r["return"] * 100 for r in frontier]
    f_s = [r["sharpe"] for r in frontier]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(mc_v, mc_r, c="#94a3b8", alpha=0.25, s=10, label="Random Feasible Portfolios")
    sc = ax.scatter(f_v, f_r, c=f_s, cmap="viridis", s=45, zorder=4, label="Efficient Frontier (CVXPY)")
    ax.plot(f_v, f_r, color="#1e3a8a", lw=1.8, alpha=0.7, zorder=3)
    fig.colorbar(sc, ax=ax, label="Sharpe Ratio (rf = 2.0%)")

    a_v = np.sqrt(np.diag(sigma)) * 100
    a_r = mu * 100
    ax.scatter(a_v, a_r, marker="^", s=85, c="#dc2626", edgecolors="white", zorder=5, label="Individual ETFs")
    for name, v, r in zip(assets, a_v, a_r):
        ax.annotate(name.split()[0], (v, r), xytext=(5, 4), textcoords="offset points", fontsize=8.5)

    for lbl, p, mk, col in [
        ("Defensive (gamma=60)", min_var, "D", "#10b981"),
        ("Balanced (gamma=2.5)", balanced, "s", "#f59e0b"),
        ("Max Sharpe", max_sharpe, "*", "#ec4899"),
    ]:
        ax.scatter(p["volatility"] * 100, p["return"] * 100, marker=mk, s=190 if mk == "*" else 100,
                   c=col, edgecolors="black", zorder=6, label=f"{lbl}: {p['return']:.2%} / {p['volatility']:.2%}")

    ax.set_title("Markowitz Efficient Frontier (Long-Only, Exact Budget)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Annualized Volatility (%)")
    ax.set_ylabel("Annualized Expected Return (%)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def _plot_weights(assets, frontier, save_path: Path):
    vols = [r["volatility"] * 100 for r in frontier]
    gammas = [r["gamma"] for r in frontier]
    weights = np.array([r["weights"] * 100 for r in frontier]).T

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    ax1.stackplot(vols, weights, labels=assets, alpha=0.88)
    ax1.set_title("Portfolio Allocation vs. Risk", fontweight="bold")
    ax1.set_xlabel("Portfolio Volatility (%)")
    ax1.set_ylabel("Weight (%)")
    ax1.set_xlim(min(vols), max(vols))
    ax1.set_ylim(0, 100)
    ax1.legend(loc="upper right", fontsize=8.2)
    ax1.grid(alpha=0.2)

    ax2.semilogx(gammas, [r["return"] * 100 for r in frontier], "o-", ms=3.5, lw=2, label="Expected Return (%)")
    ax2.semilogx(gammas, vols, "s-", ms=3.5, lw=2, label="Volatility (%)")
    ax2_r = ax2.twinx()
    l_s = ax2_r.semilogx(gammas, [r["sharpe"] for r in frontier], "^--", ms=3.5, lw=1.8, color="#16a34a", label="Sharpe Ratio")
    ax2.set_title("Risk-Return Trade-Off vs. Risk Aversion (gamma)", fontweight="bold")
    ax2.set_xlabel("gamma (log scale)")
    ax2.set_ylabel("Annualized Rate (%)")
    ax2_r.set_ylabel("Sharpe Ratio", color="#16a34a")
    ax2.grid(alpha=0.25)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)
