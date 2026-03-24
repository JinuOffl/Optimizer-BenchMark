# Optimizer Comparison Presentation - Content Only (4 Members, 3 Slides Each)

**Total: 12 slides. No images — focus on text/architecture. Demo project live for visuals.**  
**Copy to PPT. Demo: Open `web/index.html` during presentation.**

## Member 1: Introduction (Slides 1-3)

### Slide 1: Title & Project Overview
**Second-Order vs First-Order Optimizers**  
Pure NumPy benchmark (no PyTorch/TF)  
• 6 optimizers: SGD family (4) + L-BFGS/Newton-CG (2)  
• 5 tasks: 3 convex, 2 non-convex  
• Metrics: loss, iterations, wall-time, convergence  

### Slide 2: Benchmark Problems
**5 Test Cases:**  
1. Linear Regression (MSE, 21 params) — convex quadratic  
2. Ridge Regression (MSE+L2, 51 params) — regularized convex  
3. Logistic Regression (BCE, 21 params) — smooth classification  
4. MLP Regression (2-layer, ~200 params) — non-convex NN  
5. Rosenbrock (10 params) — narrow valley stress-test  

### Slide 3: First-Order Methods
**Gradient-Only Updates:**  
**SGD:** θ ← θ - α∇f  
**SGD+M:** v ← βv - α∇f, θ ← θ + v  
**RMSProp:** E[g²] ← ρE[g²] + (1-ρ)g², θ ← θ - αg/√E[g²]  
**Adam:** m̂ ← β₁m̂ + (1-β₁)g, v̂ ← β₂v̂ + (1-β₂)g²  
θ ← θ - α m̂ / (√v̂ + ε)  

## Member 2: Second-Order & Architecture (Slides 4-6)

### Slide 4: Second-Order Methods  
**Curvature-Aware:**  
**L-BFGS (m=8):** H⁻¹ approx from recent s=Δθ, y=Δ∇f  
Two-loop recursion + Wolfe line-search (Armijo+curvature)  
**Newton-CG:** Solve HΔθ=-∇f via CG, Hv via finite-diff  

### Slide 5: Tech Stack & Architecture  
**Tech Stack:**  
• Python 3.10+, NumPy (core), Matplotlib/Seaborn (plots)  
• Pandas (data), SciPy (utils), scikit-learn (datasets)  
• No deep learning frameworks — pure math  

**Architecture:**  
```
main.py → src/
├── experiment.py     # run_all() → results dict
├── optimizers.py     # 6 classes (.step(), .reset())
├── tasks.py          # 5 classes (.loss(), .grad(), .n_params)
├── plots.py          # 6 figures (matplotlib → PNG)
└── report.py         # CSV + analysis.md
```
Data flow: Experiments → CSV → Plots → Embedded web dashboard

### Slide 6: Implementation Details  
**Convergence:** tol=1e-6, max_iter=300  
**L-BFGS:** Wolfe LS (20 iters max), γ=1 precondition  
**Newton-CG:** maxCG=20, Hv ε=1e-4, forcing η=0.5  
**Pure NumPy:** vector ops (dot, axpy), no autodiff  

## Member 3: Methodology & Setup (Slides 7-9)

### Slide 7: Experiment Protocol  
**30 total runs** (6 opts × 5 tasks)  
Fixed hyperparams: α=0.01-3.0, β₁=0.9, β₂=0.999  
Metrics per run:  
• Final loss  
• Iterations to tol  
• Wall-clock ms  
• Converged? (||∇f|| < tol)  

### Slide 8: Dependencies & Reproducibility  
**requirements.txt:**  
numpy, matplotlib, pandas, seaborn, scipy, tqdm, scikit-learn  
**venv setup:** `python -m venv venv && pip install -r requirements.txt`  
**Run:** `python main.py` → results/ + auto-open dashboard  

### Slide 9: Output Structure  
```
results/
├── summary.csv          # 30 rows × 6 metrics
├── report.md           # auto-analysis
├── 01_convergence.png  # Loss/grad-norm curves
├── 02_final_loss.png   # Bar chart per task
├── 03_time.png         # Heatmap
├── 04_iters.png        # Iterations bars
├── 05_radar.png        # Multi-metric
└── 06_efficiency.png   # F-evals vs loss
```

## Member 4: Key Insights & Demo (Slides 10-12)

### Slide 10: High-Level Findings  
**Winners:**  
• **Iterations:** L-BFGS (convex: ~15 vs 300)  
• **Final Loss:** Newton-CG (precise curvature)  
• **Speed:** L-BFGS (few steps × fast Hv approx)  
**Surprises:** Adam competitive non-convex  

### Slide 11: Live Demo Overview  
**Real-Time Race:** `web/index.html`  
1. Upload image → flatten to pixels  
2. MSE loss/grad → 6 optimizers compete  
3. Live: canvases, loss chart, PSNR/SSIM, scoreboard  
**Pure JS:** DemoSGD, DemoLBFGS, etc. — browser CPU  

### Slide 12: Conclusions  
**Takeaways:**  
1. 2nd-order 10-20x faster *iterations* on convex  
2. 1st-order (Adam) wins noisy/non-convex *wall-time*  
3. Pure NumPy perfect for optimizer research  
**Next:** Hyperparam sweeps, larger NNs  
**Q&A** — Demo live: `python main.py`

