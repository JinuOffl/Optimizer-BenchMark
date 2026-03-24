# Optimizer Comparison: Second-Order vs First-Order Methods

A complete, **pure-NumPy** implementation and benchmarking suite comparing:

| Optimizer | Order | Key idea |
|---|---|---|
| SGD | 1st | vanilla gradient descent |
| SGD + Momentum | 1st | Polyak heavy-ball |
| RMSProp | 1st | per-parameter adaptive LR |
| Adam | 1st | momentum + RMSProp + bias-correction |
| **L-BFGS** | **2nd** | limited-memory inverse-Hessian approximation |
| **Newton-CG** | **2nd** | inexact Newton via CG Hessian-vector products |

---

## Quick Start

```bash
# 1. install dependencies
pip install -r requirements.txt

# 2. run full experiment (generates plots + report)
python main.py

# 3. run tests
python tests.py

# 4. open the interactive notebook
jupyter notebook notebooks/exploration.ipynb
```

All outputs land in `results/`.

---

## Project Structure

```
optimizer_comparison/
├── main.py                   # entry point
├── tests.py                  # unit & integration tests
├── requirements.txt
├── notebooks/
│   └── exploration.ipynb     # interactive exploration
├── results/                  # generated outputs (plots, CSV, report)
└── src/
    ├── optimizers.py         # SGD, Momentum, RMSProp, Adam, L-BFGS, Newton-CG
    ├── tasks.py              # 5 benchmark tasks
    ├── experiment.py         # run loop + result collection
    ├── plots.py              # 6 publication-quality figures
    └── report.py             # auto-generated Markdown report
```

---

## Benchmark Tasks

1. **Linear Regression (MSE)** – convex quadratic, 21 params  
2. **Ridge Regression (MSE + L2)** – convex quadratic with regularisation, 51 params  
3. **Logistic Regression (BCE)** – smooth convex classification, 21 params  
4. **MLP Regression (2-layer)** – non-convex neural network, ~200 params  
5. **Rosenbrock** – classic non-convex stress-test, 10 params  

---

## Algorithm Details

### L-BFGS (Two-Loop Recursion)

Stores the last *m* parameter differences **s** = Δθ and gradient differences
**y** = Δg to implicitly approximate H⁻¹:

```
r ← H₀ · q          (scaled identity initialisation)
for i = 1..k:
    β  = ρᵢ (yᵢ · r)
    r ← r + sᵢ (αᵢ − β)
search direction p = −r
```

A **strong Wolfe line-search** ensures both sufficient decrease (Armijo) and
the curvature condition.

### Newton-CG

Solves the Newton system **H p = −g** approximately with CG, using
finite-difference Hessian-vector products:

```
Hv ≈ [∇f(θ + εv) − ∇f(θ − εv)] / (2ε)
```

Early termination when ‖r‖ < η ‖g‖ (Eisenstat–Walker forcing term).

---

## Generated Outputs (`results/`)

| File | Description |
|---|---|
| `summary.csv` | numeric results for all runs |
| `report.md` | auto-generated analysis report |
| `01_convergence_curves.png` | loss & grad-norm vs iteration |
| `02_final_loss_bars.png` | final loss per optimizer per task |
| `03_time_heatmap.png` | wall-clock time heatmap |
| `04_iterations_bar.png` | iterations to convergence |
| `05_radar_chart.png` | normalised performance radar |
| `06_efficiency_scatter.png` | function evaluations vs final loss |

---

## Key Observations

* **L-BFGS** converges in far fewer iterations than Adam on smooth convex
  problems (linear/logistic regression) while achieving lower final loss.
* **Newton-CG** is competitive on small problems but scales poorly due to
  finite-difference overhead.
* **Adam** wins on wall-clock time for non-convex tasks (MLP) where the
  curvature is noisy and second-order methods lose their advantage.
* **SGD** requires careful learning-rate tuning and is consistently the
  slowest to converge in terms of iterations.

---

## Extending

* Add a new task: subclass any object with `.loss(params)`, `.grad(params)`,
  `.initial_params()`, `.n_params`, `.name` and register it in `build_tasks()`.
* Add a new optimizer: subclass `Optimizer`, implement `.step()`, register in
  `build_optimizers()`.

---

## License

MIT
