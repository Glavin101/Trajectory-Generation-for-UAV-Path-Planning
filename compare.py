"""Convenience script: run all three methods on the same worlds, print a clean
comparison table, and save side-by-side figures.

Usage: python compare.py [--model runs/model.pt] [--num-worlds N] [--seed S]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from uav_path_planning.data import Config as DataConfig
from uav_path_planning.diffusion import WaypointMDM, sample_waypoints
from uav_path_planning.environment import World, generate_world, line_of_sight, pick_start_goal
from uav_path_planning.planners import astar, rrt_star
from uav_path_planning.tokenizer import Tokenizer
from uav_path_planning import visualize

Cell = Tuple[int, int]


def parse_args():
    p = argparse.ArgumentParser(description="Compare A*, RRT*, and diffusion on the same worlds.")
    p.add_argument("--model", default="runs/model.pt")
    p.add_argument("--num-worlds", type=int, default=10)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="runs/eval")
    return p.parse_args()


def load_model(path: str, device):
    ck = torch.load(path, map_location=device)
    cfg = ck["cfg"]
    tok = Tokenizer(cfg["height"], cfg["width"], cfg["max_len"])
    model = WaypointMDM(
        height=cfg["height"], width=cfg["width"], max_len=cfg["max_len"],
        vocab_size=tok.vocab_size, mask_id=tok.mask_id, pad_id=tok.pad_id,
        d_model=cfg["d_model"], n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, tok


def path_len(cells: List[Cell]) -> float:
    if len(cells) < 2:
        return 0.0
    return sum(
        np.hypot(cells[i][0] - cells[i - 1][0], cells[i][1] - cells[i - 1][1])
        for i in range(1, len(cells))
    )


def validate_path(world: World, cells: List[Cell], start: Cell, goal: Cell) -> bool:
    if len(cells) < 2:
        return False
    if cells[0] != start or cells[-1] != goal:
        return False
    if not world.is_free_path(cells):
        return False
    for i in range(1, len(cells)):
        if not line_of_sight(world, cells[i - 1], cells[i]):
            return False
    return True


def run_method(
    world: World, start: Cell, goal: Cell, method: str, rng: random.Random,
    model=None, tok=None, steps: int = 32, device=None,
) -> Tuple[Optional[List[Cell]], float]:
    """Run one planner. Returns (path_or_None, elapsed_seconds)."""
    t0 = time.time()

    if method == "astar":
        path = astar(world, start, goal)
    elif method == "rrt":
        path = rrt_star(world, start, goal, max_nodes=3000, connect_radius=6, seed=rng.randrange(2**31))
    elif method == "diffusion":
        maps = torch.from_numpy(world.obstacles.astype(np.float32))[None, None].to(device)
        st = torch.tensor([tok._cell_id(start)], dtype=torch.long, device=device)
        gt = torch.tensor([tok._cell_id(goal)], dtype=torch.long, device=device)
        with torch.no_grad():
            out = sample_waypoints(model, maps, st, gt, tok, steps=steps, device=device)
        path = tok.decode(out[0].cpu().numpy())
    else:
        raise ValueError(f"Unknown method: {method}")

    elapsed = time.time() - t0
    if path is not None and len(path) >= 2 and validate_path(world, path, start, goal):
        return path, elapsed
    return None, elapsed


def print_table(results: Dict[str, Dict]):
    """Print a clean comparison table to stdout."""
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
            r = results[m]
            v = r.get(key)
            if v is None:
                vals.append(f"{'n/a':>{col_w}}")
            elif isinstance(v, int):
                vals.append(f"{fmt.format(v):>{col_w}}")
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
            if method == "diffusion":
                path, elapsed = run_method(
                    world, start, goal, method, rng,
                    model=model, tok=tok, steps=args.steps, device=device,
                )
            else:
                path, elapsed = run_method(world, start, goal, method, rng)

            all_results[method].append({
                "success": path is not None,
                "path_len": path_len(path) if path else None,
                "time_s": elapsed,
                "collision_free": world.is_free_path(path) if path else False,
            })

            paths_for_plot[method] = path

        if saved_figs < 6:
            visualize.plot_comparison(
                world, start, goal, paths_for_plot,
                os.path.join(args.out, f"compare_world_{w}.png"),
            )
            saved_figs += 1

    summary: Dict[str, Dict] = {}
    for method in methods_to_run:
        rows = all_results[method]
        n = len(rows)
        successes = [r for r in rows if r["success"]]
        cf_count = sum(1 for r in rows if r["collision_free"])

        summary[method] = {
            "n_worlds": n,
            "success_rate": round(len(successes) / n, 3) if n > 0 else None,
            "mean_path_len": (
                round(float(np.mean([r["path_len"] for r in successes])), 2)
                if successes else None
            ),
            "mean_time_s": round(float(np.mean([r["time_s"] for r in rows])), 5),
            "collision_free_rate": round(cf_count / n, 3) if n > 0 else None,
        }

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