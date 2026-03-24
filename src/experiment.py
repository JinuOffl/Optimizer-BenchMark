"""
experiment.py  –  run all optimizers on all tasks and collect results.
"""

import time
import numpy as np
import pandas as pd
from typing import List, Dict, Any
from dataclasses import dataclass, field

from src.optimizers import SGD, SGDMomentum, RMSProp, Adam, LBFGS, NewtonCG
from src.tasks import (LinearRegression, RidgeRegression,
                       LogisticRegression, NeuralNetRegression,
                       RosenbrockTask)


# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RunResult:
    optimizer: str
    task: str
    loss_history: List[float]
    grad_norm_history: List[float]
    final_loss: float
    wall_time: float          # seconds
    n_iterations: int
    converged: bool
    loss_calls: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────

class FuncCounter:
    """Wraps loss / grad functions and counts calls."""
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def __call__(self, params):
        self.calls += 1
        return self.fn(params)


def run_optimizer(optimizer, task, max_iter: int = 200,
                  tol: float = 1e-6) -> RunResult:
    optimizer.reset()
    params = task.initial_params().copy()

    loss_counter = FuncCounter(task.loss)
    grad_counter = FuncCounter(task.grad)

    t0 = time.perf_counter()
    converged = False

    for _ in range(max_iter):
        params = optimizer.step(params, loss_counter, grad_counter)
        if optimizer.grad_norm_history and optimizer.grad_norm_history[-1] < tol:
            converged = True
            break

    wall = time.perf_counter() - t0

    return RunResult(
        optimizer=optimizer.name,
        task=task.name,
        loss_history=optimizer.loss_history,
        grad_norm_history=optimizer.grad_norm_history,
        final_loss=optimizer.loss_history[-1] if optimizer.loss_history else float('nan'),
        wall_time=wall,
        n_iterations=optimizer.iteration,
        converged=converged,
        loss_calls=loss_counter.calls,
    )


# ─────────────────────────────────────────────────────────────────────────────

def build_optimizers():
    return [
        SGD(lr=0.05),
        SGDMomentum(lr=0.05, momentum=0.9),
        RMSProp(lr=0.01),
        Adam(lr=0.01),
        LBFGS(lr=1.0, history_size=10),
        NewtonCG(lr=1.0),
    ]


def build_tasks():
    return [
        LinearRegression(),
        RidgeRegression(),
        LogisticRegression(),
        NeuralNetRegression(),
        RosenbrockTask(dim=10),
    ]


def run_all(max_iter: int = 300, tol: float = 1e-6) -> List[RunResult]:
    tasks = build_tasks()
    results = []
    for task in tasks:
        print(f"\n{'─'*55}")
        print(f"  Task: {task.name}  ({task.n_params} params)")
        print(f"{'─'*55}")
        for opt in build_optimizers():
            r = run_optimizer(opt, task, max_iter=max_iter, tol=tol)
            tag = "✓" if r.converged else "·"
            print(f"  [{tag}] {opt.name:<20}  "
                  f"loss={r.final_loss:.6f}  "
                  f"iters={r.n_iterations:3d}  "
                  f"t={r.wall_time*1000:.1f}ms")
            results.append(r)
    return results


def results_to_dataframe(results: List[RunResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({
            "optimizer": r.optimizer,
            "task": r.task,
            "final_loss": r.final_loss,
            "n_iterations": r.n_iterations,
            "wall_time_ms": r.wall_time * 1000,
            "converged": r.converged,
            "loss_calls": r.loss_calls,
            "final_grad_norm": (r.grad_norm_history[-1]
                                if r.grad_norm_history else float('nan')),
        })
    return pd.DataFrame(rows)
