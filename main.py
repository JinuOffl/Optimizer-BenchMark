#!/usr/bin/env python3
"""
main.py – run the full optimizer comparison and open the web dashboard.

Usage:
    python main.py [--iters 300] [--tol 1e-6] [--out results]

After running, the interactive web dashboard opens automatically in your browser.
Everything is self-contained in web/index.html — no server needed.
"""

import argparse
import os
import sys
import webbrowser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.experiment import run_all, results_to_dataframe
from src.plots import generate_all
from src.report import generate_report


def main():
    parser = argparse.ArgumentParser(
        description="Optimizer comparison: L-BFGS vs first-order methods")
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--tol",   type=float, default=1e-6)
    parser.add_argument("--out",   type=str,   default="results")
    args = parser.parse_args()

    print("=" * 60)
    print("  Second-Order vs First-Order Optimizer Comparison")
    print("=" * 60)

    # 1. Run all experiments
    results = run_all(max_iter=args.iters, tol=args.tol)

    # 2. Dataframe + CSV
    df = results_to_dataframe(results)
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n  Summary CSV → {csv_path}")

    # 3. Print summary
    print("\n" + "=" * 60)
    print("  SUMMARY TABLE")
    print("=" * 60)
    cols = ["optimizer", "task", "final_loss", "n_iterations", "wall_time_ms", "converged"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    # 4. Generate 6 PNG plots into results/
    generate_all(results, df, out_dir=args.out)

    # 5. Embed plots as base64 into web/data.js + write report.md
    print("\nEmbedding results into web dashboard …")
    generate_report(df, out_dir=args.out)

    # 6. Auto-open the web dashboard
    web_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "index.html")
    web_path = os.path.abspath(web_path)

    print("\n" + "=" * 60)
    print(f"  All outputs saved to:  {args.out}/")
    print(f"  Opening dashboard  →   web/index.html")
    print("=" * 60)

    if os.path.exists(web_path):
        # file:// URI works on all platforms
        uri = "file:///" + web_path.replace("\\", "/")
        print(f"\n  Browser: {uri}\n")
        webbrowser.open(uri)
    else:
        print(f"\n  ⚠  web/index.html not found at: {web_path}")
        print("     Open it manually in your browser.\n")


if __name__ == "__main__":
    main()
