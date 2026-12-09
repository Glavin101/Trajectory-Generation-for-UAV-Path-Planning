"""Evaluate the diffusion generator vs classical planners (A*, RRT*).

Metrics per test world: success rate (collision-free path reaching the goal),
path length, and runtime. Produces a side-by-side comparison plot.

Usage:
    python eval.py --model runs/model.pt [--num-worlds N]
    python eval.py --help   # show all options with descriptions
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch

from config import EvalConfig
from uav_path_planning.data import Config as DataConfig
from uav_path_planning.diffusion import WaypointMDM, sample_waypoints
from uav_path_planning.environment import World, generate_world, line_of_sight, pick_start_goal
from uav_path_planning.planners import astar, rrt_star
from uav_path_planning.tokenizer import Tokenizer
from uav_path_planning import visualize


def parse_args():
    cfg = EvalConfig()
    p = argparse.ArgumentParser(
        description="Evaluate the diffusion waypoint generator vs A* and RRT*.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", type=str, default=cfg.model,
                   help="Path to the saved model checkpoint")
    p.add_argument("--num-worlds", type=int, default=cfg.num_worlds,
                   help="Number of random test worlds to evaluate on")
    p.add_argument("--steps", type=int, default=cfg.steps,
                   help="Number of diffusion sampling steps (more = slower, potentially better)")
    p.add_argument("--seed", type=int, default=cfg.seed,
                   help="Random seed for reproducibility")
    p.add_argument("--out", type=str, default=cfg.out,
                   help="Output directory for comparison figures and metrics.json")
    return p.parse_args()


def load_model(path, device):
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


def path_len(cells):
    return sum(np.hypot(cells[i][0] - cells[i-1][0], cells[i][1] - cells[i-1][1]) for i in range(1, len(cells)))


def validate(world, cells):
    """Path is valid iff it is collision free and connects start to goal."""
    if len(cells) < 2:
        return False
    if cells[0] != start_ref or cells[-1] != goal_ref:
        return False
    return world.is_free_path(cells)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load_model(args.model, device)
    rng = random.Random(args.seed)
    dcfg = DataConfig(height=tok.height, width=tok.width, max_len=tok.max_len, seed=args.seed)

    os.makedirs(args.out, exist_ok=True)
    stats = {"astar": [], "rrt": [], "diffusion": []}
    saved_figs = 0

    for w in range(args.num_worlds):
        world = generate_world(tok.height, tok.width, dcfg.num_blobs, dcfg.blob_radius, rng)
        try:
            start, goal = pick_start_goal(world, rng, dcfg.min_start_goal_dist)
        except RuntimeError:
            continue
        global start_ref, goal_ref
        start_ref, goal_ref = start, goal

        # --- A* ---
        t0 = time.time()
        apath = astar(world, start, goal)
        ta = time.time() - t0
        if apath:
            stats["astar"].append({"ok": True, "len": path_len(apath), "time": ta, "valid": world.is_free_path(apath)})

        # --- RRT* ---
        t0 = time.time()
        rpath = rrt_star(world, start, goal, max_nodes=3000, connect_radius=6, seed=rng.randrange(2**31))
        tr = time.time() - t0
        if rpath:
            stats["rrt"].append({"ok": True, "len": path_len(rpath), "time": tr, "valid": world.is_free_path(rpath)})

        # --- diffusion ---
        maps = torch.from_numpy(world.obstacles.astype(np.float32))[None, None].to(device)
        st = torch.tensor([tok._cell_id(start)], dtype=torch.long, device=device)
        gt = torch.tensor([tok._cell_id(goal)], dtype=torch.long, device=device)
        t0 = time.time()
        with torch.no_grad():
            out = sample_waypoints(model, maps, st, gt, tok, steps=args.steps, device=device)
        td = time.time() - t0
        cells = tok.decode(out[0].cpu().numpy())
        ok = validate(world, cells)
        stats["diffusion"].append({"ok": ok, "len": path_len(cells) if ok else None, "time": td, "valid": ok})

        # save a few figures
        if ok and saved_figs < 8:
            visualize.plot_comparison(world, start, goal, {"A*": apath, "RRT*": rpath, "Diffusion": cells},
                                      os.path.join(args.out, f"world_{w}.png"))
            saved_figs += 1

    report = summarize(stats)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"[eval] figures saved to {args.out}/*.png")
    print(f"[eval] summary saved to {args.out}/metrics.json")


def summarize(stats):
    def agg(key, k="ok"):
        rows = stats[key]
        if not rows:
            return None
        ok = [r for r in rows if r[k]]
        return {
            "n": len(rows),
            "success_rate": round(len(ok) / len(rows), 3),
            "mean_path_len": round(np.mean([r["len"] for r in ok]), 2) if ok else None,
            "mean_time_s": round(np.mean([r["time"] for r in rows]), 5),
        }
    return {name: agg(name) for name in stats}


if __name__ == "__main__":
    main()
