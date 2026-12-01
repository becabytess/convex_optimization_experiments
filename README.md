# Group 3 Training Task — Convex Optimization, SVM & Portfolio Allocation

This repository contains the implementation and experimental results for **Task 2** and **Task 3** of the Group 3 Convex Optimization training assignment.

## Repository Structure

```text
.
├── task2_svm_benchmark.py              # Primal Soft-Margin SVM (CVXPY) vs. scikit-learn LinearSVC
├── task3_markowitz.py                  # Long-Only Markowitz Mean-Variance QP (CVXPY)
├── results/
│   ├── task2_decision_boundaries.png
│   ├── task2_hyperparameter_analysis.png
│   ├── task3_efficient_frontier.png
│   └── task3_allocation_tradeoff.png
└── requirements.txt
```

## Setup & Execution

```bash
pip install -r requirements.txt
python task2_svm_benchmark.py
python task3_markowitz.py
```

---

## Task 2: Primal Soft-Margin SVM (CVXPY vs. `LinearSVC`)

Formulates the Primal Soft-Margin SVM as a Convex Quadratic Program:

$$\min_{w, b, \xi} \frac{1}{2}\|w\|_2^2 + C \sum_{i=1}^n \xi_i \quad \text{s.t.} \quad y_i(w^T x_i + b) \ge 1 - \xi_i,\ \xi_i \ge 0$$

and benchmarks against `sklearn.svm.LinearSVC(loss='hinge')` on a standardized 2D classification dataset ($n_{\text{train}}=165$, $n_{\text{test}}=55$).

### Convergence & Hyperparameter Sweep Summary

| $C$ | CVXPY Status (`CLARABEL`) | Duality Gap | `LinearSVC` Converged | $\|\Delta w\|_2$ | Test Acc (CVXPY vs. SVC) |
|---:|---|---:|:---:|---:|---:|
| `0.01` | `optimal` (8 iters) | `1.82e-10` | `True` (17 iters) | `1.103e-02` | `92.73%` vs. `92.73%` |
| `0.1`  | `optimal` (9 iters) | `1.35e-10` | `True` (25 iters) | `8.953e-04` | `94.55%` vs. `94.55%` |
| `1.0`  | `optimal` (10 iters) | `9.47e-09` | `True` (555 iters) | `1.100e-09` | `92.73%` vs. `92.73%` |
| `10.0` | `optimal` (11 iters) | `1.02e-07` | `True` (613 iters) | `2.479e-10` | `94.55%` vs. `94.55%` |
| `100.0`| `optimal` (13 iters) | `5.38e-06` | `True` (940 iters) | `2.742e-09` | `92.73%` vs. `92.73%` |

![Decision Boundaries](results/task2_decision_boundaries.png)
![Hyperparameter Analysis](results/task2_hyperparameter_analysis.png)

---

## Task 3: Markowitz Mean-Variance Optimization (CVXPY)

Solves the long-only, exact-budget Markowitz QP across a 6-asset universe ($\lambda_{\min}(\Sigma) = 0.001097 > 0$):

$$\min_{w} \ \gamma \, w^T \Sigma w - \mu^T w \quad \text{s.t.} \quad \sum_{i=1}^6 w_i = 1,\quad w_i \ge 0$$

### Solver Status & Key Portfolios

* **Solver:** `CLARABEL` (`status = optimal` across all 60 frontier sweeps + Global Minimum Variance)
* **Constraint Verification:** $|\sum w_i - 1| \le 5.77 \times 10^{-15}$, $\min(w_i) \ge 1.07 \times 10^{-8}$

| Portfolio | Expected Return | Volatility | Sharpe ($r_f=2\%$) | Top Allocations |
|---|---:|---:|---:|---|
| **Global Min Variance** | `4.54%` | `4.83%` | `0.5247` | US Treasuries `83.2%`, US Large Cap `11.8%` |
| **Max Sharpe ($\gamma=5.109$)** | `6.22%` | `6.34%` | `0.6657` | US Treasuries `47.0%`, Corp Bonds `16.4%`, Tech `15.2%` |
| **Balanced ($\gamma=2.0$)** | `8.66%` | `11.06%` | `0.6019` | Tech Growth `37.3%`, Corp Bonds `36.4%`, Gold `20.9%` |

![Efficient Frontier](results/task3_efficient_frontier.png)
![Allocation Trade-Off](results/task3_allocation_tradeoff.png)
