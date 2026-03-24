"""
tests.py – basic correctness tests for optimizers and tasks.
Run with:  python tests.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import math
from src.optimizers import SGD, SGDMomentum, RMSProp, Adam, LBFGS, NewtonCG
from src.tasks import (LinearRegression, RidgeRegression,
                       LogisticRegression, NeuralNetRegression,
                       RosenbrockTask)
from src.experiment import run_optimizer


PASS = "✓"
FAIL = "✗"
_results = []

def check(name, cond):
    status = PASS if cond else FAIL
    _results.append((name, cond))
    print(f"  [{status}] {name}")

# ─────────────────────────────────────────────────────────────────────────────

def test_gradient_finite_diff():
    """Numerical gradient check for all tasks."""
    print("\n── Gradient checks (finite-difference) ──")
    eps = 1e-5
    tasks = [LinearRegression(), RidgeRegression(),
             LogisticRegression(), NeuralNetRegression(),
             RosenbrockTask(dim=4)]
    for task in tasks:
        params = task.initial_params()
        analytic = task.grad(params)
        numeric = np.zeros_like(params)
        for i in range(len(params)):
            p_plus = params.copy(); p_plus[i] += eps
            p_minus = params.copy(); p_minus[i] -= eps
            numeric[i] = (task.loss(p_plus) - task.loss(p_minus)) / (2 * eps)
        rel_err = np.linalg.norm(analytic - numeric) / (np.linalg.norm(numeric) + 1e-12)
        check(f"  {task.name[:30]}  rel_err={rel_err:.2e}", rel_err < 1e-4)


def test_sgd_descends():
    print("\n── SGD descends on linear regression ──")
    task = LinearRegression()
    opt = SGD(lr=0.05)
    r = run_optimizer(opt, task, max_iter=100)
    check("loss decreases", r.final_loss < r.loss_history[0])


def test_adam_descends():
    print("\n── Adam descends on logistic regression ──")
    task = LogisticRegression()
    opt = Adam(lr=0.01)
    r = run_optimizer(opt, task, max_iter=100)
    check("loss decreases", r.final_loss < r.loss_history[0])


def test_lbfgs_convex():
    print("\n── L-BFGS converges on convex tasks ──")
    for task in [LinearRegression(), RidgeRegression(), LogisticRegression()]:
        opt = LBFGS(lr=1.0, history_size=10)
        r = run_optimizer(opt, task, max_iter=200, tol=1e-6)
        # Logistic regression on this dataset has an irreducible loss ~0.4
        threshold = 0.5 if "Logistic" in task.name else 0.1
        check(f"  {task.name[:35]}  final_loss={r.final_loss:.6f}",
              r.final_loss < threshold)


def test_lbfgs_vs_sgd_final_loss():
    print("\n── L-BFGS ≤ SGD final loss (linear regression) ──")
    task = LinearRegression()
    r_sgd   = run_optimizer(SGD(lr=0.05), task, max_iter=300)
    r_lbfgs = run_optimizer(LBFGS(lr=1.0), task, max_iter=300)
    check(f"  L-BFGS ({r_lbfgs.final_loss:.6f}) ≤ SGD ({r_sgd.final_loss:.6f})",
          r_lbfgs.final_loss <= r_sgd.final_loss + 1e-4)


def test_newton_cg():
    print("\n── Newton-CG descends ──")
    task = RidgeRegression()
    r = run_optimizer(NewtonCG(lr=1.0), task, max_iter=50)
    check("loss decreases", r.final_loss < r.loss_history[0])


def test_rosenbrock():
    print("\n── Rosenbrock: L-BFGS reaches low loss ──")
    task = RosenbrockTask(dim=4)
    opt = LBFGS(lr=1.0, history_size=15)
    r = run_optimizer(opt, task, max_iter=500, tol=1e-8)
    check(f"  final_loss={r.final_loss:.4e} < 0.01", r.final_loss < 0.01)


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_gradient_finite_diff()
    test_sgd_descends()
    test_adam_descends()
    test_lbfgs_convex()
    test_lbfgs_vs_sgd_final_loss()
    test_newton_cg()
    test_rosenbrock()

    total  = len(_results)
    passed = sum(1 for _, c in _results if c)
    print(f"\n{'='*40}")
    print(f"  {passed}/{total} tests passed")
    print('='*40)
    sys.exit(0 if passed == total else 1)
