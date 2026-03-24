"""
plots.py  –  generate all result figures.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pandas as pd
from typing import List
from src.experiment import RunResult

# ── palette ──────────────────────────────────────────────────────────────────
COLORS = {
    "SGD":           "#E74C3C",
    "SGD+Momentum":  "#E67E22",
    "RMSProp":       "#F1C40F",
    "Adam":          "#2ECC71",
    "L-BFGS":        "#3498DB",
    "Newton-CG":     "#9B59B6",
}
STYLES = {
    "SGD":           ("--",  "o"),
    "SGD+Momentum":  ("--",  "s"),
    "RMSProp":       ("--",  "^"),
    "Adam":          ("--",  "D"),
    "L-BFGS":        ("-",   "P"),
    "Newton-CG":     ("-",   "X"),
}

sns.set_theme(style="whitegrid", font_scale=1.05)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False})

ORDER = ["SGD", "SGD+Momentum", "RMSProp", "Adam", "L-BFGS", "Newton-CG"]


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Convergence curves (loss vs iteration) per task
# ─────────────────────────────────────────────────────────────────────────────

def plot_convergence(results: List[RunResult], save_path: str):
    tasks = list(dict.fromkeys(r.task for r in results))
    n_tasks = len(tasks)
    fig, axes = plt.subplots(2, n_tasks,
                             figsize=(4.5 * n_tasks, 9),
                             squeeze=False)
    fig.suptitle("Convergence: Loss & Gradient Norm vs Iteration",
                 fontsize=14, fontweight="bold", y=1.01)

    for col, task in enumerate(tasks):
        ax_loss = axes[0][col]
        ax_gnorm = axes[1][col]
        task_results = [r for r in results if r.task == task]

        for opt_name in ORDER:
            r = next((x for x in task_results if x.optimizer == opt_name), None)
            if r is None:
                continue
            ls, mk = STYLES[opt_name]
            c = COLORS[opt_name]

            # --- loss curve ---
            loss_arr = np.array(r.loss_history, dtype=float)
            valid = np.isfinite(loss_arr) & (loss_arr > 0)
            if valid.sum() >= 2:
                iters = np.arange(1, len(loss_arr) + 1)
                ax_loss.plot(iters[valid], loss_arr[valid],
                             ls=ls, color=c, lw=1.8, label=opt_name,
                             marker=mk,
                             markevery=max(1, int(valid.sum() // 8)),
                             markersize=5)

            # --- grad norm curve ---
            if r.grad_norm_history:
                gnorm_arr = np.array(r.grad_norm_history, dtype=float)
                gvalid = np.isfinite(gnorm_arr) & (gnorm_arr > 0)
                if gvalid.sum() >= 2:
                    giters = np.arange(1, len(gnorm_arr) + 1)
                    ax_gnorm.plot(giters[gvalid], gnorm_arr[gvalid],
                                  ls=ls, color=c, lw=1.8,
                                  marker=mk,
                                  markevery=max(1, int(gvalid.sum() // 8)),
                                  markersize=5)

        # Apply log scale AFTER plotting so mpl knows the data range
        for _ax in (ax_loss, ax_gnorm):
            if _ax.has_data():
                _ax.set_yscale("log")
                # Clamp to a sane range to prevent OverflowError in tick formatter
                y0, y1 = _ax.get_ylim()
                y0 = max(float(y0), 1e-20)
                y1 = min(float(y1), 1e20)
                if np.isfinite(y0) and np.isfinite(y1) and y0 < y1:
                    _ax.set_ylim(y0, y1)
                else:
                    _ax.set_ylim(1e-10, 1e4)
            else:
                _ax.set_ylim(1e-10, 1e2)

        title = task if len(task) < 35 else task[:33] + "\u2026"
        ax_loss.set_title(title, fontsize=9.5, fontweight="bold")
        ax_loss.set_ylabel("Loss (log scale)")
        ax_gnorm.set_xlabel("Iteration")
        ax_gnorm.set_ylabel("\u2016\u2207f\u2016 (log scale)")
        if col == 0:
            ax_loss.legend(fontsize=8, loc="upper right")

    fig.subplots_adjust(hspace=0.45, wspace=0.35, top=0.93)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  \u2713  {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Summary bar chart: final loss per optimizer per task
# ─────────────────────────────────────────────────────────────────────────────

def plot_final_loss_bar(df: pd.DataFrame, save_path: str):
    tasks = df["task"].unique()
    n_tasks = len(tasks)
    fig, axes = plt.subplots(1, n_tasks, figsize=(4.5 * n_tasks, 5),
                             sharey=False)
    if n_tasks == 1:
        axes = [axes]

    fig.suptitle("Final Loss by Optimizer & Task",
                 fontsize=13, fontweight="bold")

    for ax, task in zip(axes, tasks):
        sub = df[df["task"] == task].set_index("optimizer").reindex(ORDER)
        vals = sub["final_loss"].values
        colors = [COLORS.get(n, "gray") for n in ORDER]
        bars = ax.bar(ORDER, vals, color=colors, edgecolor="white", width=0.6)
        ax.set_title(task[:30], fontsize=9, fontweight="bold")
        ax.set_ylabel("Final Loss")
        ax.set_xticks(range(len(ORDER)))
        ax.set_xticklabels(ORDER, rotation=40, ha="right", fontsize=8)
        # value labels
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() * 1.02,
                        f"{v:.4f}", ha="center", va="bottom", fontsize=7)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓  {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Wall-time heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_time_heatmap(df: pd.DataFrame, save_path: str):
    pivot = df.pivot_table(index="optimizer", columns="task",
                           values="wall_time_ms", aggfunc="first")
    pivot = pivot.reindex(ORDER)
    # shorten column names
    pivot.columns = [c[:22] for c in pivot.columns]

    fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 2.5), 4.5))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd",
                linewidths=0.5, ax=ax,
                cbar_kws={"label": "Wall time (ms)"})
    ax.set_title("Wall-clock Time per Run (ms)", fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓  {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Iterations-to-convergence (or max) bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_iterations_bar(df: pd.DataFrame, save_path: str):
    tasks = df["task"].unique()
    n_tasks = len(tasks)
    fig, axes = plt.subplots(1, n_tasks, figsize=(4.5 * n_tasks, 5))
    if n_tasks == 1:
        axes = [axes]

    fig.suptitle("Iterations to Convergence (or Max Allowed)",
                 fontsize=13, fontweight="bold")

    for ax, task in zip(axes, tasks):
        sub = df[df["task"] == task].set_index("optimizer").reindex(ORDER)
        iters = sub["n_iterations"].values
        convs = sub["converged"].values
        colors = [COLORS.get(n, "gray") for n in ORDER]
        bars = ax.bar(ORDER, iters, color=colors, edgecolor="white", width=0.6)
        ax.set_title(task[:30], fontsize=9, fontweight="bold")
        ax.set_ylabel("Iterations")
        ax.set_xticks(range(len(ORDER)))
        ax.set_xticklabels(ORDER, rotation=40, ha="right", fontsize=8)
        for bar, it, cv in zip(bars, iters, convs):
            if not np.isnan(it):
                label = f"{int(it)}" + ("✓" if cv else "")
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 1, label,
                        ha="center", va="bottom", fontsize=7)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓  {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Radar / spider chart – normalised performance
# ─────────────────────────────────────────────────────────────────────────────

def plot_radar(df: pd.DataFrame, save_path: str):
    """
    Radar chart scoring each optimizer on:
      - Convergence rate (1/n_iterations, normalised)
      - Final accuracy  (1/final_loss, normalised per task then averaged)
      - Speed           (1/wall_time, normalised)
    """
    tasks = df["task"].unique()

    scores = {opt: {"speed": [], "accuracy": [], "convergence": []}
              for opt in ORDER}

    for task in tasks:
        sub = df[df["task"] == task].copy()
        # per-task normalise (higher = better)
        best_loss = sub["final_loss"].min()
        best_time = sub["wall_time_ms"].min()
        best_iter = sub["n_iterations"].min()

        for _, row in sub.iterrows():
            opt = row["optimizer"]
            if opt not in scores:
                continue
            scores[opt]["accuracy"].append(
                best_loss / (row["final_loss"] + 1e-12))
            scores[opt]["speed"].append(
                best_time / (row["wall_time_ms"] + 1e-12))
            scores[opt]["convergence"].append(
                best_iter / (row["n_iterations"] + 1e-12))

    categories = ["Final Accuracy", "Speed (wall-time)", "Convergence Rate"]
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(1, 1, figsize=(7, 6),
                           subplot_kw=dict(polar=True))
    fig.suptitle("Normalised Optimizer Performance (radar)",
                 fontsize=13, fontweight="bold")

    for opt in ORDER:
        avg = [
            np.mean(scores[opt]["accuracy"]),
            np.mean(scores[opt]["speed"]),
            np.mean(scores[opt]["convergence"]),
        ]
        vals = avg + avg[:1]
        ls, mk = STYLES[opt]
        ax.plot(angles, vals, ls, color=COLORS[opt], lw=2, label=opt,
                marker=mk, markersize=6)
        ax.fill(angles, vals, color=COLORS[opt], alpha=0.05)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓  {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Loss-calls efficiency (function evaluations vs final loss)
# ─────────────────────────────────────────────────────────────────────────────

def plot_efficiency(df: pd.DataFrame, save_path: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_title("Function Evaluations vs Final Loss\n(averaged across tasks)",
                 fontsize=12, fontweight="bold")

    for opt in ORDER:
        sub = df[df["optimizer"] == opt]
        avg_calls = sub["loss_calls"].mean()
        avg_loss = sub["final_loss"].mean()
        ls, mk = STYLES[opt]
        ax.scatter(avg_calls, avg_loss, s=120, color=COLORS[opt],
                   marker=mk, zorder=5)
        ax.annotate(opt, (avg_calls, avg_loss),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)

    ax.set_xlabel("Avg. function evaluations")
    ax.set_ylabel("Avg. final loss")
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓  {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Master – generate everything
# ─────────────────────────────────────────────────────────────────────────────

def generate_all(results, df, out_dir: str = "results"):
    import os
    os.makedirs(out_dir, exist_ok=True)
    print("\nGenerating plots …")
    plot_convergence(results, f"{out_dir}/01_convergence_curves.png")
    plot_final_loss_bar(df, f"{out_dir}/02_final_loss_bars.png")
    plot_time_heatmap(df, f"{out_dir}/03_time_heatmap.png")
    plot_iterations_bar(df, f"{out_dir}/04_iterations_bar.png")
    plot_radar(df, f"{out_dir}/05_radar_chart.png")
    plot_efficiency(df, f"{out_dir}/06_efficiency_scatter.png")
    print("All plots saved.")
