"""Convenience script: run all three methods on the same worlds, print a clean
comparison table, and save side-by-side figures.

Usage: python compare.py [--model runs/model.pt] [--num-worlds N] [--seed S]
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from config import EvalConfig
from eval import load_model, run_planner, summarize_method
from uav_path_planning.data import Config as DataConfig
from uav_path_planning.environment import generate_world, pick_start_goal
from uav_path_planning import visualize

Cell = Tuple[int, int]


def parse_args():
    cfg = EvalConfig()
    p = argparse.ArgumentParser(description="Compare A*, RRT*, and diffusion on the same worlds.")
    p.add_argument("--model", default=cfg.model)
    p.add_argument("--num-worlds", type=int, default=10)
    p.add_argument("--steps", type=int, default=cfg.steps)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=cfg.out)
    return p.parse_args()


def print_table(results: Dict[str, Dict]):
    methods = list(results.keys())
    col_w = max(16, max(len(m) for m in methods) + 2)

    header = f"{'Metric':<20}" + "".join(f"{m:>{col_w}}" for m in methods)
    print("\n" + "=" * len(header))
    print("COMPARISON TABLE")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    rows = [
        ("Worlds tested", "n_worlds", "{:d}"),
        ("Success rate", "success_rate", "{:.1%}"),
        ("Mean path length", "mean_path_len", "{:.2f}"),
        ("Mean time (s)", "mean_time_s", "{:.5f}"),
        ("Collision-free rate", "collision_free_rate", "{:.1%}"),
    ]

    for label, key, fmt in rows:
        vals = []
        for m in methods:
            v = results[m].get(key)
            if v is None:
                vals.append(f"{'n/a':>{col_w}}")
            else:
                vals.append(f"{fmt.format(v):>{col_w}}")
        print(f"{label:<20}" + "".join(vals))

    print("=" * len(header) + "\n")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(args.seed)

    model, tok = None, None
    if os.path.exists(args.model):
        model, tok = load_model(args.model, device)
        print(f"[compare] loaded model from {args.model}")
    else:
        print(f"[compare] WARNING: '{args.model}' not found; skipping diffusion.")

    dcfg = DataConfig(
        height=tok.height if tok else 20,
        width=tok.width if tok else 20,
        max_len=tok.max_len if tok else 16,
        seed=args.seed,
    )

    methods_to_run = ["astar", "rrt"]
    if model is not None:
        methods_to_run.append("diffusion")

    all_results: Dict[str, List[Dict]] = {m: [] for m in methods_to_run}
    saved_figs = 0
    os.makedirs(args.out, exist_ok=True)

    for w in range(args.num_worlds):
        try:
            world = generate_world(
                tok.height if tok else dcfg.height,
                tok.width if tok else dcfg.width,
                dcfg.num_blobs, dcfg.blob_radius, rng,
            )
            start, goal = pick_start_goal(world, rng, dcfg.min_start_goal_dist)
        except RuntimeError:
            continue

        paths_for_plot: Dict[str, Optional[List[Cell]]] = {}

        for method in methods_to_run:
            res = run_planner(
                world, start, goal, method, rng,
                model=model, tok=tok, steps=args.steps, device=device,
            )
            all_results[method].append(res)
            paths_for_plot[method] = res.get("path")

        if saved_figs < 6:
            visualize.plot_comparison(
                world, start, goal, paths_for_plot,
                os.path.join(args.out, f"compare_world_{w}.png"),
            )
            saved_figs += 1

    summary = {method: summarize_method(all_results[method]) for method in methods_to_run}

    print_table(summary)

    report = {
        "num_worlds_tested": args.num_worlds,
        "seed": args.seed,
        "methods": summary,
    }
    with open(os.path.join(args.out, "compare_metrics.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"[compare] figures saved to {args.out}/compare_world_*.png")
    print(f"[compare] metrics saved to {args.out}/compare_metrics.json")


if __name__ == "__main__":
    main()