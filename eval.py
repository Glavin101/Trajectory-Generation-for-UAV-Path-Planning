"""Evaluate the diffusion generator vs classical planners (A*, RRT*).

Metrics per method: success_rate, mean_path_len (over successes), mean_time_s,
collision_free_rate. Produces side-by-side comparison plots and a JSON report.

Usage: python eval.py [--model runs/model.pt] [--num-worlds N] [--seed S]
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

from config import EvalConfig
from uav_path_planning.data import Config as DataConfig
from uav_path_planning.diffusion import WaypointMDM, sample_waypoints
from uav_path_planning.environment import World, generate_world, line_of_sight, pick_start_goal
from uav_path_planning.planners import astar, rrt_star
from uav_path_planning.tokenizer import Tokenizer
from uav_path_planning import visualize

Cell = Tuple[int, int]


def parse_args():
    cfg = EvalConfig()
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=cfg.model)
    p.add_argument("--num-worlds", type=int, default=cfg.num_worlds)
    p.add_argument("--steps", type=int, default=cfg.steps)
    p.add_argument("--seed", type=int, default=cfg.seed)
    p.add_argument("--out", default=cfg.out)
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


def validate_path(
    world: World, cells: List[Cell], start: Cell, goal: Cell
) -> Dict[str, bool]:
    """Validate a path: collision-free, starts at start, ends at goal,
    and every consecutive pair is line-of-sight traversable."""
    if len(cells) < 2:
        return {"collision_free": False, "reaches_goal": False, "starts_at_start": False, "traversable": False}

    collision_free = world.is_free_path(cells)
    reaches_goal = cells[-1] == goal
    starts_at_start = cells[0] == start

    traversable = True
    for i in range(1, len(cells)):
        if not line_of_sight(world, cells[i - 1], cells[i]):
            traversable = False
            break

    return {
        "collision_free": collision_free,
        "reaches_goal": reaches_goal,
        "starts_at_start": starts_at_start,
        "traversable": traversable,
    }


def validate_all(world: World, cells: List[Cell], start: Cell, goal: Cell) -> bool:
    """Path is valid iff collision-free, starts at start, reaches goal, and all
    consecutive waypoints are line-of-sight traversable."""
    checks = validate_path(world, cells, start, goal)
    return all(checks.values())


def run_planner(
    world: World, start: Cell, goal: Cell, method: str, rng: random.Random,
    model=None, tok=None, steps: int = 32, device=None,
) -> Dict:
    """Run one planner and return timing + validity results."""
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

    if path is None or len(path) < 2:
        return {"success": False, "path_len": None, "time_s": elapsed, "collision_free": False}

    checks = validate_path(world, path, start, goal)
    valid = all(checks.values())

    return {
        "success": valid,
        "path_len": path_len(path),
        "time_s": elapsed,
        "collision_free": checks["collision_free"],
        "path": path if valid else None,
    }


def summarize_method(rows: List[Dict]) -> Dict:
    """Aggregate per-world results for one method into summary metrics."""
    n = len(rows)
    if n == 0:
        return {"n_worlds": 0, "success_rate": None, "mean_path_len": None,
                "mean_time_s": None, "collision_free_rate": None}

    successes = [r for r in rows if r["success"]]
    collision_free_count = sum(1 for r in rows if r["collision_free"])

    result: Dict = {"n_worlds": n}
    result["success_rate"] = round(len(successes) / n, 3) if n > 0 else None
    result["mean_path_len"] = (
        round(float(np.mean([r["path_len"] for r in successes])), 2)
        if successes else None
    )
    result["mean_time_s"] = round(float(np.mean([r["time_s"] for r in rows])), 5)
    result["collision_free_rate"] = round(collision_free_count / n, 3)

    return result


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
    else:
        print(f"[eval] WARNING: checkpoint '{args.model}' not found; skipping diffusion evaluation.")

    dcfg = DataConfig(height=tok.height if tok else 20, width=tok.width if tok else 20,
                      max_len=tok.max_len if tok else 16, seed=args.seed)

    all_stats: Dict[str, List[Dict]] = {"astar": [], "rrt": [], "diffusion": []}
    saved_figs = 0
    os.makedirs(args.out, exist_ok=True)

    for w in range(args.num_worlds):
        try:
            world = generate_world(tok.height if tok else dcfg.height,
                                   tok.width if tok else dcfg.width,
                                   dcfg.num_blobs, dcfg.blob_radius, rng)
            start, goal = pick_start_goal(world, rng, dcfg.min_start_goal_dist)
        except RuntimeError:
            continue

        results: Dict[str, Optional[Dict]] = {}
        for method in ("astar", "rrt"):
            res = run_planner(world, start, goal, method, rng)
            all_stats[method].append(res)
            results[method] = res

        if model is not None and tok is not None:
            res = run_planner(world, start, goal, "diffusion", rng,
                              model=model, tok=tok, steps=args.steps, device=device)
            all_stats["diffusion"].append(res)
            results["diffusion"] = res

        paths_for_plot: Dict[str, Optional[List[Cell]]] = {}
        for method in ("astar", "rrt"):
            r = results.get(method)
            if r and r["success"]:
                paths_for_plot[method] = r.get("path")
        if "diffusion" in results:
            r = results["diffusion"]
            if r["success"]:
                paths_for_plot["diffusion"] = r.get("path")

        if saved_figs < 8:
            visualize.plot_comparison(
                world, start, goal, paths_for_plot,
                os.path.join(args.out, f"world_{w}.png"),
            )
            saved_figs += 1

    report: Dict = {
        "num_worlds": args.num_worlds,
        "seed": args.seed,
        "methods": {},
    }

    for method in ("astar", "rrt", "diffusion"):
        rows = all_stats[method]
        if not rows:
            report["methods"][method] = {"status": "skipped"}
        else:
            report["methods"][method] = summarize_method(rows)

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"[eval] figures saved to {args.out}/*.png")
    print(f"[eval] summary saved to {args.out}/metrics.json")


if __name__ == "__main__":
    main()