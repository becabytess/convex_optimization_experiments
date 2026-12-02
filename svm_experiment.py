"""
Soft-Margin SVM Benchmark: CVXPY Primal QP vs. scikit-learn LinearSVC
====================================================================
Dataset: Wisconsin Breast Cancer (sklearn.datasets.load_breast_cancer),
using two clinical tumor measurements ('mean radius', 'mean concave points').
"""

from pathlib import Path
import warnings
import numpy as np
import cvxpy as cp
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

from plotting import save_svm_figures


FIG_DIR = Path(__file__).resolve().parent / "figures"


def load_data(seed: int = 7):
    raw = load_breast_cancer()
    X = raw.data[:, [0, 7]]  # 'mean radius', 'mean concave points'
    y = np.where(raw.target == 0, -1.0, 1.0)  # malignant=-1, benign=+1

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )
    scaler = StandardScaler()
    return scaler.fit_transform(X_tr), scaler.transform(X_te), y_tr, y_te


def solve_primal_svm(X: np.ndarray, y: np.ndarray, C: float):
    n, d = X.shape
    w = cp.Variable(d)
    b = cp.Variable()
    xi = cp.Variable(n, nonneg=True)

    margin_con = cp.multiply(y, X @ w + b) >= 1.0 - xi
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(w) + C * cp.sum(xi)), [margin_con])
    prob.solve(solver=cp.CLARABEL)

    w_val = np.asarray(w.value, dtype=float)
    b_val = float(b.value)
    xi_val = np.asarray(xi.value, dtype=float)
    alpha = np.asarray(margin_con.dual_value, dtype=float)

    dual_obj = float(
        np.sum(alpha)
        - 0.5 * np.sum((alpha * y)[:, None] * (alpha * y)[None, :] * (X @ X.T))
    )
    return {
        "w": w_val,
        "b": b_val,
        "xi": xi_val,
        "alpha": alpha,
        "status": prob.status,
        "iters": prob.solver_stats.num_iters,
        "primal_obj": float(prob.value),
        "duality_gap": float(prob.value - dual_obj),
        "max_viol": float(max(0.0, np.max(1.0 - xi_val - y * (X @ w_val + b_val)))),
    }


def main():
    X_tr, X_te, y_tr, y_te = load_data()
    penalties = [0.1, 0.5, 1.0, 10.0, 100.0]
    runs = []

    print(f"Breast Cancer Dataset (2 features) | train={len(X_tr)}, test={len(X_te)}")
    print("-" * 102)
    print(f"{'C':>6} | {'CVXPY Status':<12} | {'Gap':>9} | {'SVC Conv':<9} | {'||dw||_2':>9} | {'|db|':>9} | {'Margin':>7} | {'Test Acc (QP / SVC)'}")
    print("-" * 102)

    for C in penalties:
        qp = solve_primal_svm(X_tr, y_tr, C)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            svc = LinearSVC(
                C=C, loss="hinge", dual=True, tol=1e-9, max_iter=500000, random_state=7
            ).fit(X_tr, y_tr)
        svc_ok = len(caught) == 0

        w_svc = svc.coef_.ravel()
        b_svc = float(svc.intercept_[0])

        acc_tr_qp = accuracy_score(y_tr, np.where(X_tr @ qp["w"] + qp["b"] >= 0, 1.0, -1.0))
        acc_te_qp = accuracy_score(y_te, np.where(X_te @ qp["w"] + qp["b"] >= 0, 1.0, -1.0))
        acc_te_svc = accuracy_score(y_te, svc.predict(X_te))
        margin = float(2.0 / np.linalg.norm(qp["w"]))

        runs.append({
            "C": C, "w_qp": qp["w"], "b_qp": qp["b"], "alpha": qp["alpha"],
            "w_svc": w_svc, "b_svc": b_svc, "margin": margin,
            "w_norm": float(np.linalg.norm(qp["w"])),
            "n_sv": int(np.sum(qp["alpha"] > 1e-4)),
            "n_slack": int(np.sum(qp["xi"] > 1e-4)),
            "train_acc": acc_tr_qp, "test_acc_qp": acc_te_qp, "test_acc_svc": acc_te_svc,
        })

        print(
            f"{C:6g} | {qp['status']:<12} | {qp['duality_gap']:9.2e} | "
            f"{str(svc_ok):<9} | {np.linalg.norm(qp['w'] - w_svc):9.2e} | "
            f"{abs(qp['b'] - b_svc):9.2e} | {margin:7.4f} | "
            f"{acc_te_qp:6.2%} vs {acc_te_svc:6.2%}"
        )
        print(
            f"       weights/bias -> CVXPY: w={np.round(qp['w'], 4)}, b={qp['b']:.4f} | "
            f"LinearSVC: w={np.round(w_svc, 4)}, b={b_svc:.4f} | "
            f"Train Acc={acc_tr_qp:.2%}, iters={qp['iters']}, max_viol={qp['max_viol']:.1e}"
        )

    save_svm_figures(X_tr, y_tr, runs, FIG_DIR)
    print(f"\nSaved plots to {FIG_DIR}")


if __name__ == "__main__":
    main()
