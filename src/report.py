"""
report.py  –  auto-generate results and embed into web/data.js
No tabulate dependency. Converts plots to base64 and writes data.js.
"""

import numpy as np
import pandas as pd
import os
import json
import base64


ORDER = ["SGD", "SGD+Momentum", "RMSProp", "Adam", "L-BFGS", "Newton-CG"]


def _img_to_b64(path):
    """Read a PNG file and return base64 data URI."""
    try:
        with open(path, "rb") as f:
            return "data:image/png;base64," + base64.b64encode(f.read()).decode()
    except FileNotFoundError:
        return ""


def generate_report(df: pd.DataFrame, out_dir: str = "results"):
    """Write a plain Markdown report (no tabulate) and update web/data.js."""

    # ── 1. Markdown report (no tabulate) ────────────────────────────────────
    lines = []
    a = lines.append

    a("# Optimizer Comparison Report\n")
    a("## Overview\n")
    a("Compares L-BFGS and Newton-CG (second-order) against SGD, "
      "SGD+Momentum, RMSProp, Adam (first-order) across five tasks.\n")

    a("## Per-Task Results\n")
    for task in df["task"].unique():
        a(f"### {task}\n")
        sub = (df[df["task"] == task]
               .set_index("optimizer")
               .reindex(ORDER)
               [["final_loss", "n_iterations", "wall_time_ms", "converged"]])
        # plain text table - no tabulate needed
        a(f"{'Optimizer':<20} {'Final Loss':>14} {'Iterations':>12} {'Time(ms)':>12} {'Converged':>10}")
        a("-" * 72)
        for idx, row in sub.iterrows():
            fl = f"{row['final_loss']:.6f}" if pd.notna(row['final_loss']) else "NaN"
            a(f"{idx:<20} {fl:>14} {int(row['n_iterations']):>12} "
              f"{row['wall_time_ms']:>12.1f} {str(row['converged']):>10}")
        a("")

    a("## Key Findings\n")
    agg = (df.groupby("optimizer")
             .agg(avg_loss=("final_loss", "mean"),
                  avg_iters=("n_iterations", "mean"),
                  avg_time=("wall_time_ms", "mean"),
                  conv_rate=("converged", "mean"))
             .reindex(ORDER))
    best_loss = agg["avg_loss"].idxmin()
    best_iter = agg["avg_iters"].idxmin()
    best_time = agg["avg_time"].idxmin()
    a(f"- Best final loss: {best_loss}")
    a(f"- Fewest iterations: {best_iter}")
    a(f"- Fastest wall-clock: {best_time}\n")

    report_path = os.path.join(out_dir, "report.md")
    os.makedirs(out_dir, exist_ok=True)
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print(f"  ✓  {report_path}")

    # ── 2. Embed plots as base64 into web/data.js ────────────────────────────
    _update_web_data(df, out_dir)


def _update_web_data(df: pd.DataFrame, out_dir: str):
    """Embed plot images as base64 strings into web/data.js so the
    frontend can display them without any server or file path issues."""

    plot_files = [
        ("convergence",  "01_convergence_curves.png"),
        ("final_loss",   "02_final_loss_bars.png"),
        ("time_heatmap", "03_time_heatmap.png"),
        ("iterations",   "04_iterations_bar.png"),
        ("radar",        "05_radar_chart.png"),
        ("efficiency",   "06_efficiency_scatter.png"),
    ]

    plots_b64 = {}
    for key, fname in plot_files:
        path = os.path.join(out_dir, fname)
        b64 = _img_to_b64(path)
        plots_b64[key] = b64
        if b64:
            print(f"  ✓  embedded {fname} ({len(b64)//1024}KB)")
        else:
            print(f"  ✗  missing {fname}")

    # Build summary rows for table
    summary_rows = []
    for _, row in df.iterrows():
        summary_rows.append({
            "optimizer":      row["optimizer"],
            "task":           row["task"],
            "final_loss":     float(row["final_loss"]) if pd.notna(row["final_loss"]) else None,
            "n_iterations":   int(row["n_iterations"]),
            "wall_time_ms":   round(float(row["wall_time_ms"]), 2),
            "converged":      bool(row["converged"]),
            "loss_calls":     int(row["loss_calls"]) if "loss_calls" in row else 0,
        })

    # Aggregate stats per optimizer
    agg_stats = {}
    for opt in ORDER:
        sub = df[df["optimizer"] == opt]
        losses = sub["final_loss"].dropna().tolist()
        agg_stats[opt] = {
            "avg_loss":  float(np.mean(losses)) if losses else None,
            "avg_iters": float(sub["n_iterations"].mean()),
            "avg_time":  float(sub["wall_time_ms"].mean()),
            "conv_rate": float(sub["converged"].mean()),
        }

    # Write web/data.js — append PLOTS_DATA and SUMMARY_DATA
    web_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web")
    data_js_path = os.path.join(web_dir, "data.js")

    # Read existing data.js (CHART_DATA from experiment)
    existing = ""
    if os.path.exists(data_js_path):
        with open(data_js_path, "r") as f:
            existing = f.read()
    # Keep only the CHART_DATA part (first line)
    chart_data_line = ""
    for line in existing.split("\n"):
        if line.startswith("const CHART_DATA"):
            chart_data_line = line
            break

    with open(data_js_path, "w", encoding="utf-8") as f:
        if chart_data_line:
            f.write(chart_data_line + "\n")
        f.write("const PLOTS_DATA = " + json.dumps(plots_b64) + ";\n")
        f.write("const SUMMARY_ROWS = " + json.dumps(summary_rows) + ";\n")
        f.write("const AGG_STATS = " + json.dumps(agg_stats) + ";\n")

    print(f"  ✓  web/data.js updated with live results + embedded plots")
