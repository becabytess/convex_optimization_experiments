# Convex Optimization: Duality, Soft-Margin SVM & Markowitz Portfolio
**Beka Alemu** (`beka.alemuu@gmail.com`) — Group 3 Training Presentation

---

## Part 1: The Principle of Duality

### 1.1 The Primal Problem (Direct Formulation)
Consider a constrained optimization problem where we minimize an objective $f(x)$ directly over our decision variable $x$, subject to inequality and equality constraints:

$$\min_{x} \quad f(x) \qquad \text{subject to} \quad g_i(x) \le 0 \;\;(i = 1,\dots,m), \qquad h_j(x) = 0 \;\;(j = 1,\dots,p)$$

* Optimizing $x$ directly over $f(x)$ inside the feasible region is called the **Primal Formulation**.
* Call the true optimal primal value **$p^* = f(x^*)$**.

---

### 1.2 The Lagrangian & Why the Dual Is Always a Lower Bound
Instead of keeping the constraints separate, we **join the objective and constraints together** into a single function called the **Lagrangian**, using multipliers $\lambda_i \ge 0$ and $\nu_j \in \mathbb{R}$:

$$\mathcal{L}(x, \lambda, \nu) = f(x) + \sum_{i=1}^{m} \lambda_i g_i(x) + \sum_{j=1}^{p} \nu_j h_j(x)$$

**Why this gives a lower bound on $f(x^*)$:**
1. For any **feasible ("valid") point** $x$, every constraint is satisfied: $g_i(x) \le 0$ and $h_j(x) = 0$.
2. Because we restrict **$\lambda_i \ge 0$**, each penalty term $\lambda_i g_i(x) \le 0$ (and $\nu_j h_j(x) = 0$), which guarantees:
   $$\mathcal{L}(x, \lambda, \nu) \le f(x) \quad \text{for all feasible } x$$
3. Now define the **Dual Function $D(\lambda, \nu)$** by taking the minimum of the Lagrangian over all $x$:
   $$D(\lambda, \nu) = \min_{x} \mathcal{L}(x, \lambda, \nu)$$
4. By definition, the minimum over all $x$ is $\le$ the Lagrangian evaluated at any point — including the true primal optimum $x^*$:
   $$D(\lambda, \nu) \le \mathcal{L}(x^*, \lambda, \nu) \le f(x^*) = p^*$$

So **$D(\lambda, \nu)$ is ALWAYS a lower bound on the true primal optimum $p^*$!**

---

### 1.3 Weak Duality vs. Strong Duality
Since $D(\lambda, \nu)$ is a lower bound on $p^*$, we **maximize $D(\lambda, \nu)$** over its multipliers $(\lambda \ge 0, \nu)$ to push that lower bound up as close as possible to $p^*$:

$$\text{Dual Problem:} \qquad d^* = \max_{\lambda \ge 0,\; \nu} D(\lambda, \nu)$$

| Property | Meaning | When Does It Hold? |
|---|---|---|
| **Weak Duality** ($d^* \le p^*$) | The Dual maximum is always a valid lower bound below the Primal minimum, leaving a **duality gap** $p^* - d^* \ge 0$. | **Always** — for any optimization problem (even non-convex). |
| **Strong Duality** ($d^* = p^*$) | The duality gap vanishes to **zero** — the Dual converges to the **exact** primal optimum, so solving the Dual solves the Primal. | **Convex** primal problems satisfying **Slater's condition** (a strictly feasible interior point). |

---

## Part 2: Role in Machine Learning — Soft-Margin SVM (Task 2)

### 2.1 Why Margin Maximization Leads to a Convex QP
* Out of infinitely many lines separating two classes, SVM picks the **best line** — the one that maximizes its distance from both classes so it isn't biased toward either side.
* **Geometry:**
  * Decision boundary: $w^T x + b = 0$
  * Positive & negative margin boundaries: $w^T x + b = +1$ and $w^T x + b = -1$
  * Margin width $= \dfrac{2}{\|w\|_2} \implies$ maximizing margin is equivalent to minimizing $\|w\|_2$, or smoothly minimizing $\frac{1}{2}\|w\|_2^2$.
* **Hard-Margin Constraints:** Every point must stay on the right side of its margin:
  $$y_i(w^T x_i + b) \ge 1 \quad \Longleftrightarrow \quad 1 - y_i(w^T x_i + b) \le 0$$

### 2.2 From Hard-Margin to Soft-Margin SVM
* **Problem with Hard-Margin:** Real data is rarely cleanly separable. A single noisy point crossing the margin disqualifies every line (making the problem **infeasible**).
* **Soft-Margin Solution:** Add a non-negative slack variable $\xi_i \ge 0$ to relax each constraint, and charge a penalty $C$ in the objective:

$$\min_{w, b, \xi} \quad \frac{1}{2}\|w\|_2^2 + C \sum_{i=1}^{n} \xi_i \qquad \text{subject to} \quad y_i(w^T x_i + b) \ge 1 - \xi_i, \quad \xi_i \ge 0$$

* Violating points are **no longer disqualified** — they simply pay higher loss ($C\xi_i$), so the optimizer prefers zero slack and only uses $\xi_i > 0$ when forced to.

### 2.3 Why Duality Matters in SVM
Passing to the Dual assigns one multiplier $\alpha_i \ge 0$ to each training point:
* **Support Vectors (Sparsity):** Points safely outside the margin get $\alpha_i = 0$ and drop out; only boundary and violating points ($\alpha_i > 0$) determine $w^* = \sum_i \alpha_i y_i x_i$.
* **The Kernel Trick:** Data appears exclusively as dot products $x_i^T x_j$, allowing kernels $K(x_i, x_j)$ to learn curved, non-linear boundaries without explicitly computing high-dimensional features.

### 2.4 Benchmark Results: `CVXPY` Primal QP vs. `LinearSVC` (`svm_experiment.py`)
* **Dataset:** Wisconsin Breast Cancer (`mean radius`, `mean concave points`; `train=426`, `test=143`, standardized).
* **Convergence:** `CVXPY` (`CLARABEL`) hit `optimal` across all $C$ values with duality gaps $\le 9.03 \times 10^{-6}$, matching `LinearSVC(loss="hinge")` at **`92.31%` test accuracy** across every $C$.

| $C$ | CVXPY Status (Duality Gap) | `LinearSVC` Converged | Weight Diff | Margin Width | Test Acc (CVXPY / SVC) |
|---:|---|:---:|---:|---:|---:|
| `0.1` | `optimal` (`4.80e-09`) | `True` | `1.22e-02` | `1.3178` | `92.31%` / `92.31%` |
| `0.5` | `optimal` (`1.20e-07`) | `True` | `3.27e-02` | `1.0108` | `92.31%` / `92.31%` |
| `1`   | `optimal` (`1.17e-07`) | `True` | `1.39e-09` | `0.9754` | `92.31%` / `92.31%` |
| `10`  | `optimal` (`2.56e-08`) | `True` | `2.46e-10` | `0.9080` | `92.31%` / `92.31%` |
| `100` | `optimal` (`9.03e-06`) | `True` | `5.73e-09` | `0.9069` | `92.31%` / `92.31%` |

![SVM Decision Boundaries](figures/svm_boundaries.png)
![SVM Hyperparameter Analysis](figures/svm_c_sensitivity.png)

---

## Part 3: Markowitz Mean-Variance Portfolio Optimization (Task 3)

### 3.1 Core Idea & Convex QP Formulation
Given 5 ETF asset classes (`SPY`, `EFA`, `AGG`, `TLT`, `GLD`) with expected return vector $\mu$ and covariance matrix $\Sigma$, we want to split **100% of our budget** to balance **high return** ($\mu^T w$) against **low risk** ($w^T \Sigma w$):

$$\min_{w} \quad \gamma \, w^T \Sigma w - \mu^T w \qquad \text{subject to} \quad \sum_{i=1}^{5} w_i = 1 \;\;(\text{exact budget}), \qquad w_i \ge 0 \;\;(\text{long-only})$$

* **Why Convex?** $\Sigma$ is positive definite ($\lambda_{\min}(\Sigma) = 0.002180 > 0$), so variance $w^T \Sigma w$ is convex, and both constraints are linear.
* **Role of $\gamma$ (Risk Aversion):** Low $\gamma$ chases high return (more stocks); high $\gamma$ minimizes risk (more bonds/gold).

### 3.2 Solver Status, Optimal Weights & Risk-Return Trade-Off (`portfolio_experiment.py`)
* **Solver Status:** `optimal` (`CLARABEL`) across all 50 risk-aversion points ($\gamma \in [0.1, 60]$).
* **Constraint Verification:** Budget residual $|\sum w_i - 1| \le 8.88 \times 10^{-16}$, long-only $w_i \ge 0$.

| Profile | Expected Return | Risk (Volatility) | Sharpe ($r_f=2\%$) | Allocation (`SPY / EFA / AGG / TLT / GLD`) |
|---|---:|---:|---:|---|
| **Balanced ($\gamma = 2.5$)** | `6.99%` | `8.66%` | `0.577` | `46.7% / 0.0% / 30.6% / 5.2% / 17.4%` |
| **Max Sharpe ($\gamma = 4.41$)** | `6.08%` | `6.82%` | `0.599` | `28.8% / 0.0% / 55.5% / 1.5% / 14.1%` |
| **Defensive ($\gamma = 60$)** | `5.00%` | `5.77%` | `0.520` | `7.8% / 0.0% / 82.5% / 0.0% / 9.7%` |

![Markowitz Efficient Frontier](figures/markowitz_frontier.png)
![Markowitz Allocation Trade-Off](figures/markowitz_weights.png)
