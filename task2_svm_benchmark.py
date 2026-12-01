"""
Task 2: Primal Soft-Margin SVM via CVXPY vs. scikit-learn LinearSVC
===================================================================
Formulates and solves the exact Primal Soft-Margin SVM Convex Quadratic Program:

    min_{w, b, xi}   0.5 * ||w||_2^2 + C * sum(xi_i)
    subject to       y_i * (w^T x_i + b) >= 1 - xi_i,   i = 1..n
                     xi_i >= 0,                          i = 1..n

Benchmarks learned weights, bias, objective value, and classification accuracy
against sklearn.svm.LinearSVC(loss='hinge') on the same standardized dataset,
verifies solver convergence & KKT optimality, sweeps error penalty C, and
generates comparison plots.
"""

from __future__ import annotations

import warnings
from pathlib import Path
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score


OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_dataset(seed: int = 42):
    """Create a 2D binary classification dataset with mild class overlap."""
    X, y_raw = make_blobs(
        n_samples=220,
        centers=[(-1.4, -1.1), (1.4, 1.1)],
        cluster_std=1.05,
        random_state=seed,
    )
    # Convert labels from {0, 1} to {-1, +1} for canonical SVM formulation
    y = np.where(y_raw == 0, -1.0, 1.0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_test_s, y_train, y_test


def primal_svm_objective(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, C: float) -> float:
    """Compute exact primal objective: 0.5 * ||w||^2 + C * sum(max(0, 1 - y*(Xw + b)))."""
    margins = y * (X @ w + b)
    hinge = np.maximum(0.0, 1.0 - margins)
    return float(0.5 * np.dot(w, w) + C * np.sum(hinge))


def solve_cvxpy_primal_svm(X: np.ndarray, y: np.ndarray, C: float):
    """Formulate and solve Primal Soft-Margin SVM as a Convex QP in CVXPY."""
    n, d = X.shape
    w = cp.Variable(d, name="w")
    b = cp.Variable(name="b")
    xi = cp.Variable(n, nonneg=True, name="xi")

    # Margin constraints: y_i * (w^T x_i + b) >= 1 - xi_i
    margin_constraints = cp.multiply(y, X @ w + b) >= 1.0 - xi
    objective = cp.Minimize(0.5 * cp.sum_squares(w) + C * cp.sum(xi))
    problem = cp.Problem(objective, [margin_constraints])

    # CLARABEL is a high-precision interior-point conic/QP solver bundled with CVXPY
    solver_used = cp.CLARABEL if cp.CLARABEL in cp.installed_solvers() else cp.OSQP
    problem.solve(solver=solver_used)

    w_val = np.asarray(w.value, dtype=float).ravel()
    b_val = float(b.value)
    xi_val = np.asarray(xi.value, dtype=float).ravel()

    # Dual variables (alpha_i) on margin constraints -> support vectors via KKT!
    alpha_val = np.asarray(margin_constraints.dual_value, dtype=float).ravel()

    # Convergence & KKT diagnostics
    primal_feas_margin = float(np.min(y * (X @ w_val + b_val) - (1.0 - xi_val)))
    primal_feas_xi = float(np.min(xi_val))
    comp_slackness = float(np.max(np.abs(alpha_val * (y * (X @ w_val + b_val) - 1.0 + xi_val))))
    dual_obj = float(np.sum(alpha_val) - 0.5 * np.sum((alpha_val * y)[:, None] * (alpha_val * y)[None, :] * (X @ X.T)))
    duality_gap = float(problem.value - dual_obj)

    diagnostics = {
        "status": problem.status,
        "solver": str(solver_used),
        "solve_time_s": problem.solver_stats.solve_time,
        "num_iters": problem.solver_stats.num_iters,
        "primal_obj": float(problem.value),
        "dual_obj": dual_obj,
        "duality_gap": duality_gap,
        "min_margin_residual": primal_feas_margin,
        "min_xi": primal_feas_xi,
        "max_comp_slackness": comp_slackness,
        "n_support_vectors": int(np.sum(alpha_val > 1e-4)),
        "n_margin_violators": int(np.sum(xi_val > 1e-4)),
    }
    return w_val, b_val, xi_val, alpha_val, diagnostics


def solve_sklearn_linear_svc(X: np.ndarray, y: np.ndarray, C: float):
    """Fit scikit-learn LinearSVC with exact hinge loss to match Soft-Margin SVM."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clf = LinearSVC(
            C=C,
            loss="hinge",
            penalty="l2",
            dual=True,
            tol=1e-10,
            max_iter=500000,
            random_state=42,
        )
        clf.fit(X, y)

    converged = len([w for w in caught if issubclass(w.category, Warning)]) == 0
    w_val = clf.coef_.ravel().astype(float)
    b_val = float(clf.intercept_[0])
    return w_val, b_val, clf.n_iter_, converged


def predict_linear(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return np.where(X @ w + b >= 0.0, 1.0, -1.0)


def plot_decision_boundaries(X_train, y_train, results_by_c: dict, save_path: Path):
    """Compare CVXPY vs LinearSVC decision boundaries & margins across C values."""
    c_show = [0.01, 0.1, 1.0, 100.0]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True, sharey=True)
    axes = axes.ravel()

    x_min, x_max = X_train[:, 0].min() - 0.6, X_train[:, 0].max() + 0.6
    y_min, y_max = X_train[:, 1].min() - 0.6, X_train[:, 1].max() + 0.6
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))
    grid = np.c_[xx.ravel(), yy.ravel()]

    for ax, C in zip(axes, c_show):
        res = results_by_c[C]
        w_c, b_c = res["w_cvx"], res["b_cvx"]
        w_s, b_s = res["w_svc"], res["b_svc"]
        alpha = res["alpha"]

        # Background shading from CVXPY decision function
        Z = (grid @ w_c + b_c).reshape(xx.shape)
        ax.contourf(xx, yy, Z, levels=[-1e9, 0, 1e9], colors=["#e8f1fa", "#fdece8"], alpha=0.75)

        # Data points
        neg = y_train == -1
        pos = y_train == 1
        ax.scatter(X_train[neg, 0], X_train[neg, 1], c="#1f77b4", s=34, edgecolors="white", linewidth=0.6, label="Class -1")
        ax.scatter(X_train[pos, 0], X_train[pos, 1], c="#d62728", s=34, edgecolors="white", linewidth=0.6, label="Class +1")

        # Highlight CVXPY Support Vectors (alpha > 1e-4)
        sv_mask = alpha > 1e-4
        ax.scatter(
            X_train[sv_mask, 0], X_train[sv_mask, 1],
            s=110, facecolors="none", edgecolors="#222222", linewidths=1.1,
            label=f"Support Vectors ({np.sum(sv_mask)})"
        )

        # CVXPY boundary & margins: w^T x + b = 0, +1, -1
        xs = np.linspace(x_min, x_max, 200)
        if abs(w_c[1]) > 1e-8:
            ax.plot(xs, -(w_c[0] * xs + b_c) / w_c[1], color="#111111", lw=2.3, label="CVXPY Boundary")
            ax.plot(xs, -(w_c[0] * xs + b_c - 1) / w_c[1], color="#111111", lw=1.0, ls=":", alpha=0.8)
            ax.plot(xs, -(w_c[0] * xs + b_c + 1) / w_c[1], color="#111111", lw=1.0, ls=":", alpha=0.8)
        if abs(w_s[1]) > 1e-8:
            ax.plot(xs, -(w_s[0] * xs + b_s) / w_s[1], color="#2ca02c", lw=2.0, ls="--", label="LinearSVC Boundary")

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_title(
            f"C = {C:g}  |  Margin = {res['margin']:.3f}  |  Test Acc: {res['test_acc_cvx']:.1%} vs {res['test_acc_svc']:.1%}",
            fontsize=10.5, fontweight="bold"
        )
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=7.8, framealpha=0.9)

    fig.suptitle(
        "Task 2: Primal Soft-Margin SVM (CVXPY) vs. scikit-learn LinearSVC (hinge loss)",
        fontsize=13.5, fontweight="bold", y=0.98
    )
    fig.supxlabel("Standardized Feature 1", fontsize=11)
    fig.supylabel("Standardized Feature 2", fontsize=11)
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.95])
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_hyperparameter_analysis(records: list[dict], save_path: Path):
    """Plot sensitivity of margin, accuracy, SVs, and solver agreement across C."""
    Cs = [r["C"] for r in records]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # Panel 1: Train & Test Accuracy
    ax = axes[0]
    ax.semilogx(Cs, [r["train_acc_cvx"] * 100 for r in records], "o-", lw=2, label="CVXPY Train")
    ax.semilogx(Cs, [r["test_acc_cvx"] * 100 for r in records], "s-", lw=2, label="CVXPY Test")
    ax.semilogx(Cs, [r["test_acc_svc"] * 100 for r in records], "x--", ms=8, lw=1.8, label="LinearSVC Test")
    ax.set_title("Classification Accuracy vs. C", fontweight="bold")
    ax.set_xlabel("Penalty Parameter C (log scale)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(75, 101)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 2: Margin Width & Weight Norm
    ax = axes[1]
    ax2 = ax.twinx()
    l1 = ax.semilogx(Cs, [r["margin"] for r in records], "o-", color="#1f77b4", lw=2, label="Margin (2/||w||)")
    l2 = ax2.semilogx(Cs, [r["w_norm"] for r in records], "s--", color="#d62728", lw=2, label="||w||_2")
    ax.set_title("Margin Width & Weight Norm vs. C", fontweight="bold")
    ax.set_xlabel("Penalty Parameter C (log scale)")
    ax.set_ylabel("Geometric Margin 2 / ||w||_2", color="#1f77b4")
    ax2.set_ylabel("Weight Norm ||w||_2", color="#d62728")
    ax.grid(alpha=0.3)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.5)

    # Panel 3: Support Vectors, Margin Violators & Weight Discrepancy
    ax = axes[2]
    ax.semilogx(Cs, [r["n_sv"] for r in records], "o-", color="#2ca02c", lw=2, label="Support Vectors (alpha > 0)")
    ax.semilogx(Cs, [r["n_violators"] for r in records], "d--", color="#ff7f0e", lw=2, label="Margin Violators (xi > 0)")
    ax.set_title("Support Vectors & Violations vs. C", fontweight="bold")
    ax.set_xlabel("Penalty Parameter C (log scale)")
    ax.set_ylabel("Count of Training Points")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.suptitle("Task 2: Soft-Margin SVM Hyperparameter Analysis Across Error Penalties (C)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    X_train, X_test, y_train, y_test = generate_dataset(seed=42)
    C_values = [0.01, 0.1, 1.0, 10.0, 100.0]

    print("=" * 95)
    print("TASK 2: PRIMAL SOFT-MARGIN SVM (CVXPY QP) VS. SCIKIT-LEARN LINEARSVC")
    print("=" * 95)
    print(f"Dataset: n_train={len(X_train)}, n_test={len(X_test)}, features={X_train.shape[1]}\n")

    records = []
    results_by_c = {}

    for C in C_values:
        w_cvx, b_cvx, xi_cvx, alpha_cvx, diag = solve_cvxpy_primal_svm(X_train, y_train, C)
        w_svc, b_svc, svc_iters, svc_conv = solve_sklearn_linear_svc(X_train, y_train, C)

        obj_cvx = primal_svm_objective(X_train, y_train, w_cvx, b_cvx, C)
        obj_svc = primal_svm_objective(X_train, y_train, w_svc, b_svc, C)

        train_acc_cvx = accuracy_score(y_train, predict_linear(X_train, w_cvx, b_cvx))
        test_acc_cvx = accuracy_score(y_test, predict_linear(X_test, w_cvx, b_cvx))
        train_acc_svc = accuracy_score(y_train, predict_linear(X_train, w_svc, b_svc))
        test_acc_svc = accuracy_score(y_test, predict_linear(X_test, w_svc, b_svc))

        w_diff = float(np.linalg.norm(w_cvx - w_svc))
        b_diff = float(abs(b_cvx - b_svc))
        cos_sim = float(np.dot(w_cvx, w_svc) / (np.linalg.norm(w_cvx) * np.linalg.norm(w_svc)))
        margin = float(2.0 / np.linalg.norm(w_cvx))

        rec = {
            "C": C,
            "w_cvx": w_cvx,
            "b_cvx": b_cvx,
            "w_svc": w_svc,
            "b_svc": b_svc,
            "alpha": alpha_cvx,
            "w_norm": float(np.linalg.norm(w_cvx)),
            "margin": margin,
            "obj_cvx": obj_cvx,
            "obj_svc": obj_svc,
            "w_diff": w_diff,
            "b_diff": b_diff,
            "cos_sim": cos_sim,
            "train_acc_cvx": train_acc_cvx,
            "test_acc_cvx": test_acc_cvx,
            "train_acc_svc": train_acc_svc,
            "test_acc_svc": test_acc_svc,
            "n_sv": diag["n_support_vectors"],
            "n_violators": diag["n_margin_violators"],
            "diag": diag,
            "svc_iters": svc_iters,
            "svc_conv": svc_conv,
        }
        records.append(rec)
        results_by_c[C] = rec

        print(f"--- C = {C:<6g} ---")
        print(f"  [CVXPY Convergence] status={diag['status']} ({diag['solver']}), iters={diag['num_iters']}, "
              f"duality_gap={diag['duality_gap']:.2e}, min_margin_res={diag['min_margin_residual']:.2e}, "
              f"max_comp_slack={diag['max_comp_slackness']:.2e}")
        print(f"  [LinearSVC Conv]    converged={svc_conv}, n_iter={svc_iters}")
        print(f"  [Weights & Bias]    CVXPY w={np.round(w_cvx, 5)}, b={b_cvx:.5f} | "
              f"LinearSVC w={np.round(w_svc, 5)}, b={b_svc:.5f}")
        print(f"  [Benchmark Diff]    ||dw||_2={w_diff:.3e}, |db|={b_diff:.3e}, cos_sim={cos_sim:.8f}, "
              f"Obj(CVXPY)={obj_cvx:.6f} vs Obj(SVC)={obj_svc:.6f}")
        print(f"  [Accuracy & Margin] Margin={margin:.4f}, SVs={diag['n_support_vectors']}, "
              f"Violators={diag['n_margin_violators']} | "
              f"Train Acc: {train_acc_cvx:.4f} vs {train_acc_svc:.4f} | "
              f"Test Acc: {test_acc_cvx:.4f} vs {test_acc_svc:.4f}\n")

    plot_decision_boundaries(X_train, y_train, results_by_c, OUT_DIR / "task2_decision_boundaries.png")
    plot_hyperparameter_analysis(records, OUT_DIR / "task2_hyperparameter_analysis.png")
    print(f"Saved plots:\n  - {OUT_DIR / 'task2_decision_boundaries.png'}\n  - {OUT_DIR / 'task2_hyperparameter_analysis.png'}")


if __name__ == "__main__":
    main()
