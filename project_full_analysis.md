# Complete Project Analysis: Optimizer Comparison Workflow

**From Setup → Execution → Analysis → Demo**  
Pure NumPy benchmark: 1st vs 2nd-order optimizers across 5 tasks.

## 1. Prerequisites & Setup (2 min)

### Requirements (`requirements.txt`)
```
numpy>=1.24.0          # Core arrays/math
matplotlib>=3.7.0      # Static plots (6 PNGs)
pandas>=2.0.0          # CSV handling
seaborn>=0.12.0        # Heatmaps/radar
scipy>=1.11.0          # Utils (datasets)
tqdm>=4.65.0           # Progress bars
scikit-learn>=1.3.0    # Toy datasets
```
**No GPU/DL frameworks** — CPU math only.

### Environment
```bash
cd "d:/dl project/optimizer_comparison_new"
python -m venv venv
venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

## 2. Project Structure
```
.
├── main.py             # 🚀 Entry: run_all → results + open dashboard
├── tests.py            # pytest unit/integration
├── README.md           # Docs
├── requirements.txt
├── src/                # Core logic
│   ├── __init__.py
│   ├── optimizers.py   # DemoSGD → DemoNewtonCG (6 classes)
│   ├── tasks.py        # LinearReg → Rosenbrock (5 problems)
│   ├── experiment.py   # Orchestrate 30 runs (6×5)
│   ├── plots.py        # generate_all() → 6 PNGs
│   └── report.py       # summary.csv + report.md + web/data.js
├── web/                # Static dashboard (no server)
│   ├── index.html      # Embedded charts (base64)
│   ├── demo.js         # Live JS optimizer race
│   ├── app.js          # Interactive table/filter
│   └── *.css
├── notebooks/          # Optional exploration
└── results/            # Generated outputs
```

## 3. Execution Flow (`python main.py`)

```
main.py (CLI args: --iters 300 --tol 1e-6 --out results)
    ↓
src/experiment.py#run_all()
    ↓ 30 runs: 6 optimizers × 5 tasks
    for opt in [SGD, Adam, LBFGS, ...]:
        for task in [LinearReg, Rosenbrock, ...]:
            results = benchmark(opt, task, max_iter=300)
    ↓ results dict → DataFrame
src/report.py#results_to_dataframe() → results/summary.csv
    ↓
src/plots.py#generate_all() → 6 PNGs:
    01_convergence_curves.png
    02_final_loss_bars.png
    ...
    06_efficiency_scatter.png
    ↓
src/report.py#generate_report() → results/report.md + web/data.js (base64 embeds)
    ↓
webbrowser.open(web/index.html)  # Static dashboard
```

**Runtime:** ~30s CPU (300×30=9K total steps).

## 4. Core Components Deep-Dive

### Optimizers (`src/optimizers.py`)
All inherit `Optimizer(.step(params) → new_params)`:
- **1st-order:** SGD/Momentum/RMSProp/Adam (adaptive LR/momentum)
- **2nd-order:**
  - L-BFGS: Two-loop H⁻¹ (s/y pairs, m=8), Wolfe LS
  - Newton-CG: CG solver on HΔθ=-g (finite-diff Hv)

### Tasks (`src/tasks.py`)
All implement: `.loss(params)`, `.grad(params)`, `.n_params`, `.name`:
1. **LinearReg:** XᵀX θ = Xᵀy (21 params)
2. **Ridge:** +λ||θ||² (51 params)
3. **Logistic:** sigmoid cross-entropy classification
4. **MLP:** 2-layer ReLU (input→16→1, ~200 params)
5. **Rosenbrock:** 100(1-x)² + (x²-y)² valley

### Experiment Loop (`src/experiment.py`)
```python
def benchmark(opt, task, max_iter=300, tol=1e-6):
    params = task.initial_params()
    for i in range(max_iter):
        loss = task.loss(params)
        grad = task.grad(params)
        if norm(grad) < tol: break
        params = opt.step(params, loss, grad)
    return {
        'final_loss': loss, 'iterations': i,
        'wall_time': time(), 'converged': norm(grad) < tol
    }
```

## 5. Outputs Generated

### Data (`results/summary.csv`)
```
optimizer,task,final_loss,iterations,wall_time_ms,converged
L-BFGS,LinearReg,0.002239,11,1.8,True
Adam,MLP,0.001663,300,123.0,False
...
```

### Plots (`results/*.png`, publication-ready):
1. Convergence curves (loss vs iter)
2. Final loss bars (per task)
3. Time heatmap (opt × task)
4. Iterations bars
5. Radar (normalized metrics)
6. Efficiency scatter (evals vs loss)

### Dashboard (`web/index.html`)
Static HTML/JS/CSS:
- Embedded charts (base64 from PNGs)
- Filterable results table (DataTables.js)
- **Live Demo:** Image upload → pixel MSE race (6 JS optimizers)

## 6. Live Demo (`web/demo.js`)
**Browser-based race:**
1. Upload image → 48×48 pixels → MSE loss/grad
2. 6 JS optimizers (DemoLBFGS etc.) compete real-time
3. Canvases update + live loss chart + PSNR/SSIM scoreboard
4. Pure vanilla JS + Chart.js — instant, no server

## 7. Key Results Summary (from `results/report.md`)
| Task | #1 Optimizer | Iterations | Time(ms) |
|------|--------------|------------|----------|
| Linear | L-BFGS | 11 | 1.8 |
| Ridge | L-BFGS | 16 | 23.4 |
| Logistic | L-BFGS | 18 | 14.2 |
| MLP | Newton-CG | 300 | 2147 |
| Rosenbrock | L-BFGS | 47 | 10.7 |

**Takeaway:** L-BFGS crushes convex (10-30x fewer iters), Adam practical non-convex.

## 8. Testing & Validation (`tests.py`)
```bash
python tests.py
```
• Unit: `.step()` math correctness  
• Integration: Known convergence (Rosenbrock → 0 loss)

## 9. Extending the Project
1. **New Optimizer:** subclass `Optimizer`, add to `build_optimizers()`
2. **New Task:** subclass with `.loss/.grad`, add to `build_tasks()`
3. **Tune:** Edit hyperparams in `main.py` args
4. **Notebook:** `notebooks/exploration.ipynb` for custom analysis

## 10. Reproducibility
```
git clone <repo>
pip install -r requirements.txt
python main.py --out my_results
```
**~100% deterministic** (fixed seeds, no rand).

---

**Full cycle:** Setup (2min) → Run (30s) → Analysis (instant dashboard) → Live demo. Pure NumPy research prototype complete.
