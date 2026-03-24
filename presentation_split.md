# DEPRECATED: Use presentation_content_only.md instead

**Updated version:** Content-focused (no image refs), emphasizes architecture/demo for visuals.

## Member 1: Introduction & Optimizers (Slides 1-3)

### Slide 1: Title & Motivation
- **Title:** Second-Order vs First-Order Optimizer Comparison
- **Subtitle:** Pure NumPy Benchmark Suite
- **Content:**
  - Compare 6 optimizers: SGD, Momentum, RMSProp, Adam (1st-order) vs L-BFGS, Newton-CG (2nd-order)
  - Pure NumPy, no frameworks
  - 5 benchmark tasks (convex + non-convex)
- **Visual:** Project logo or convergence plot thumbnail (`results/01_convergence_curves.png`)
- **Footer:** Member 1

### Slide 2: Benchmark Tasks
- **Title:** 5 Diverse Test Problems
- **Content (table):**
  | Task | Type | Params | Difficulty |
  |------|------|--------|------------|
  | Linear Regression | Convex MSE | 21 | Easy quadratic |
  | Ridge Regression | Convex + L2 | 51 | Regularized quadratic |
  | Logistic Regression | Convex BCE | 21 | Classification |
  | MLP (2-layer) | Non-convex | ~200 | Neural net |
  | Rosenbrock | Non-convex | 10 | Classic stress-test |
- **Visual:** Task icons or simple equations
- **Footer:** Member 1

### Slide 3: First-Order Optimizers
- **Title:** 1st-Order Methods (Gradient-Only)
- **Content:**
  - **SGD**: Vanilla gradient descent (fixed LR)
  - **SGD + Momentum**: Polyak heavy-ball (velocity)
  - **RMSProp**: Per-parameter adaptive LR (RMS gradients)
  - **Adam**: Momentum + RMSProp + bias correction
- **Visual:** Simple update equations or flow diagram
- **Footer:** Member 1

## Member 2: Second-Order Optimizers & Implementation (Slides 4-6)

### Slide 4: Second-Order Optimizers
- **Title:** 2nd-Order Methods (Curvature Exploitation)
- **Content:**
  - **L-BFGS**: Limited-memory BFGS (two-loop recursion + Wolfe line-search)
    ```
    r ← H₀·q; for i=k..1: r ← r + sᵢ(αᵢ-βᵢ)
    ```
  - **Newton-CG**: Inexact Newton (CG solver + finite-diff Hv)
- **Visual:** Hessian approximation concept
- **Footer:** Member 2

### Slide 5: Project Architecture
- **Title:** Pure NumPy Implementation
- **Content (structure):**
  ```
  src/
  ├── optimizers.py    # 6 classes
  ├── tasks.py         # 5 benchmark problems
  ├── experiment.py    # Run loop + metrics
  ├── plots.py         # 6 publication plots
  └── report.py        # Auto-generate analysis
  main.py → results/ (CSV + PNGs + dashboard)
  ```
- **Visual:** Code flow diagram
- **Footer:** Member 2

### Slide 6: Key Implementation Details
- **Title:** Technical Highlights
- **Content:**
  - L-BFGS: m=8 memory vectors, strong Wolfe line-search (20 max iters)
  - Newton-CG: maxCG=20, finite-diff Hv (ε=1e-4), Eisenstat-Walker termination
  - Metrics: Final loss, iterations, wall-time, convergence (tol=1e-6)
  - 300 max iterations per run
- **Visual:** Code snippet (L-BFGS two-loop)
- **Footer:** Member 2

## Member 3: Results (Slides 7-9)

### Slide 7: Overall Rankings
- **Title:** Key Findings
- **Content:**
  | Metric | Winner | 2nd Place |
  |--------|--------|-----------|
  | Final Loss | Newton-CG | L-BFGS |
  | Fewest Iterations | L-BFGS | Newton-CG |
  | Fastest Wall-Time | L-BFGS | Adam |
- **Visual:** `results/05_radar_chart.png` or podium graphic
- **Footer:** Member 3

### Slide 8: Convergence Speed
- **Title:** Iterations to Convergence
- **Content:** L-BFGS dominates convex tasks (<20 iters vs 300 for 1st-order)
- **Visual:** `results/04_iterations_bar.png` + `results/01_convergence_curves.png`
- **Footer:** Member 3

### Slide 9: Wall-Clock Performance
- **Title:** Real-World Speed (ms)
- **Content:**
  - Convex: L-BFGS << Adam (1.8ms vs 19.9ms Linear Reg)
  - Non-convex: Adam fastest (MLP: 123ms vs Newton-CG 2147ms)
- **Visual:** `results/03_time_heatmap.png`
- **Footer:** Member 3

## Member 4: Analysis, Live Demo & Conclusions (Slides 10-12)

### Slide 10: Task-Specific Winners
- **Title:** When 2nd-Order Wins
- **Content:**
  | Task | Best Optimizer | Why |
  |------|----------------|-----|
  | Linear/Ridge/Logistic | L-BFGS | Smooth convex → curvature golden |
  | MLP (non-convex) | Adam | Noisy landscape kills 2nd-order |
  | Rosenbrock | L-BFGS/Newton-CG | Perfect for narrow valley |
- **Visual:** `results/02_final_loss_bars.png`
- **Footer:** Member 4

### Slide 11: Live Interactive Demo
- **Title:** Real-Time Image Reconstruction Race
- **Content:**
  - Upload image → 48x48 MSE reconstruction
  - Watch 6 optimizers compete live
  - Live loss chart, PSNR/SSIM, wall-time scoreboard
  - Pure browser JS (no server)
- **Visual:** Screenshot of demo UI or `web/index.html` QR
- **Demo:** Show live if time
- **Footer:** Member 4

### Slide 12: Conclusions & Takeaways
- **Title:** Key Takeaways
- **Content:**
  1. **L-BFGS unbeatable on smooth/convex** (~10x fewer iterations)
  2. **Adam reliable for non-convex** (best speed/quality balance)
  3. **Curvature = fewer steps, but expensive Hv/line-search**
  4. **Pure NumPy viable for research prototyping**
- **Visual:** `results/06_efficiency_scatter.png` + GitHub repo link
- **Call to action:** Try the live demo! `python main.py`
- **Footer:** Member 4 - Thank you! Q&A
