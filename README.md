# Convex Optimization Experiments (SVM & Markowitz)

Clean `CVXPY` implementations of two Convex Quadratic Programs:

1. **Primal Soft-Margin SVM (`svm_experiment.py`)** on the Wisconsin Breast Cancer dataset (`mean radius` & `mean concave points`), benchmarked directly against scikit-learn's `LinearSVC`.
2. **Markowitz Mean-Variance Portfolio (`portfolio_experiment.py`)** across five ETF asset classes (`SPY`, `EFA`, `AGG`, `TLT`, `GLD`), enforcing exact budget allocation (`sum(w) == 1`) and long-only (`w >= 0`) constraints.

All plotting code is isolated in `plotting.py` so the core optimization scripts remain concise and readable.

## Project Layout

```text
├── svm_experiment.py        # Core Soft-Margin SVM QP & LinearSVC benchmark
├── portfolio_experiment.py  # Core Markowitz Mean-Variance QP & frontier sweep
├── plotting.py              # Figure generation helpers
├── figures/                 # Generated comparison & trade-off plots
└── requirements.txt
```

## Run

```bash
pip install -r requirements.txt
python svm_experiment.py
python portfolio_experiment.py
```

---

## 1. Soft-Margin SVM Benchmark

Trained on standardized Breast Cancer features (`train=426`, `test=143`) across penalties $C \in \{0.1, 0.5, 1, 10, 100\}$:

| $C$ | CVXPY Status | Duality Gap | `LinearSVC` Converged | $\|\Delta w\|_2$ | $|\Delta b|$ | Margin | Test Acc (CVXPY / SVC) |
|---:|---|---:|:---:|---:|---:|---:|---:|
| `0.1` | `optimal` | `4.80e-09` | `True` | `1.22e-02` | `1.51e-02` | `1.3178` | `92.31%` / `92.31%` |
| `0.5` | `optimal` | `1.20e-07` | `True` | `3.27e-02` | `2.90e-03` | `1.0108` | `92.31%` / `92.31%` |
| `1`   | `optimal` | `1.17e-07` | `True` | `1.39e-09` | `3.92e-10` | `0.9754` | `92.31%` / `92.31%` |
| `10`  | `optimal` | `2.56e-08` | `True` | `2.46e-10` | `2.66e-10` | `0.9080` | `92.31%` / `92.31%` |
| `100` | `optimal` | `9.03e-06` | `True` | `5.73e-09` | `1.19e-09` | `0.9069` | `92.31%` / `92.31%` |

![SVM Decision Boundaries](figures/svm_boundaries.png)
![SVM C Sensitivity](figures/svm_c_sensitivity.png)

---

## 2. Markowitz Mean-Variance Portfolio

* **Convexity Check:** Minimum covariance eigenvalue $\lambda_{\min}(\Sigma) = 0.002180 > 0$.
* **Solver Status:** `optimal` (`CLARABEL`) across all 50 risk-aversion steps ($\gamma \in [0.1, 60]$).
* **Constraint Residuals:** $|\sum w_i - 1| \le 8.88 \times 10^{-16}$, $w_i \ge 0$.

| Profile | Return | Volatility | Sharpe ($r_f=2\%$) | Weights (`SPY / EFA / AGG / TLT / GLD`) |
|---|---:|---:|---:|---|
| **Balanced ($\gamma=2.5$)** | `6.99%` | `8.66%` | `0.577` | `46.7% / 0.0% / 30.6% / 5.2% / 17.4%` |
| **Max Sharpe** | `6.08%` | `6.82%` | `0.599` | `28.8% / 0.0% / 55.5% / 1.5% / 14.1%` |
| **Defensive ($\gamma=60$)** | `5.00%` | `5.77%` | `0.520` | `7.8% / 0.0% / 82.5% / 0.0% / 9.7%` |

![Markowitz Frontier](figures/markowitz_frontier.png)
![Markowitz Weights](figures/markowitz_weights.png)
