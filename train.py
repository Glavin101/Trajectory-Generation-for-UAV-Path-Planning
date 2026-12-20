"""Train the discrete diffusion waypoint generator.

Builds training data from random grid worlds solved by A* or RRT*, encodes
the paths as tokens, and trains a transformer denoiser to recover masked
waypoints conditioned on the obstacle map and endpoints.

Usage:
    python train.py [--epochs N] [--batch-size B] [--save runs/model.pt]
    python train.py --help
"""
from __future__ import annotations

import argparse
import os
import time

import torch
from torch.utils.data import DataLoader

from config import TrainConfig
from uav_path_planning.data import Config as DataConfig
from uav_path_planning.data import PathDataset
from uav_path_planning.diffusion import WaypointMDM
from uav_path_planning.diffusion.loss import compute_loss
from uav_path_planning.tokenizer import Tokenizer

# Small grid and model for CPU demos.
_SMALL_DEFAULTS = {
    "epochs": 40,
    "batch_size": 32,
    "data_size": 600,
    "height": 10,
    "width": 10,
    "max_len": 8,
    "d_model": 48,
    "n_layers": 2,
    "n_heads": 3,
    "save": "runs/small_model.pt",
}


def parse_args():
    cfg = TrainConfig()
    p = argparse.ArgumentParser(
        description="Train the discrete diffusion waypoint generator (WaypointMDM).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--small", action="store_true",
                   help="fast CPU-friendly config: small grid, small model, less data")
    p.add_argument("--epochs", type=int, default=argparse.SUPPRESS,
                   help=f"Number of training epochs (default: {cfg.epochs})")
    p.add_argument("--batch-size", type=int, default=argparse.SUPPRESS,
                   help=f"DataLoader batch size (default: {cfg.batch_size})")
    p.add_argument("--data-size", type=int, default=argparse.SUPPRESS,
                   help=f"Number of procedural training examples to generate (default: {cfg.data_size})")
    p.add_argument("--lr", type=float, default=argparse.SUPPRESS,
                   help=f"AdamW learning rate (default: {cfg.lr})")
    p.add_argument("--height", type=int, default=argparse.SUPPRESS,
                   help=f"Grid height (rows) (default: {cfg.height})")
    p.add_argument("--width", type=int, default=argparse.SUPPRESS,
                   help=f"Grid width (columns) (default: {cfg.width})")
    p.add_argument("--max-len", type=int, default=argparse.SUPPRESS,
                   help=f"Max waypoint sequence length (start + interior + goal) (default: {cfg.max_len})")
    p.add_argument("--d-model", type=int, default=argparse.SUPPRESS,
                   help=f"Transformer hidden dimension (default: {cfg.d_model})")
    p.add_argument("--n-layers", type=int, default=argparse.SUPPRESS,
                   help=f"Number of transformer encoder layers (default: {cfg.n_layers})")
    p.add_argument("--n-heads", type=int, default=argparse.SUPPRESS,
                   help=f"Number of attention heads (default: {cfg.n_heads})")
    p.add_argument("--seed", type=int, default=argparse.SUPPRESS,
                   help=f"Random seed for reproducibility (default: {cfg.seed})")
    p.add_argument("--save", type=str, default=argparse.SUPPRESS,
                   help=f"Path to save the model checkpoint (default: {cfg.save})")
    p.add_argument("--log-every", type=int, default=argparse.SUPPRESS,
                   help=f"Print training metrics every N steps (default: {cfg.log_every})")
    args = p.parse_args()
    for name in ("epochs", "batch_size", "data_size", "lr", "height", "width",
                 "max_len", "d_model", "n_layers", "n_heads", "seed", "save",
                 "log_every"):
        if not hasattr(args, name):
            setattr(args, name, _SMALL_DEFAULTS.get(name, getattr(cfg, name))
                    if args.small else getattr(cfg, name))
    return args


def main():
    args = parse_args()
    cfg = TrainConfig()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device={device}")

    dcfg = DataConfig(
        height=args.height, width=args.width, max_len=args.max_len,
        num_blobs=cfg.num_blobs, blob_radius=cfg.blob_radius,
        min_start_goal_dist=cfg.min_start_goal_dist,
        rrt_fraction=cfg.rrt_fraction, seed=args.seed,
    )
    tok = Tokenizer(args.height, args.width, args.max_len)
    dataset = PathDataset(dcfg, args.data_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    print(f"[train] {len(dataset)} examples, vocab={tok.vocab_size}")

    model = WaypointMDM(
        height=args.height, width=args.width, max_len=args.max_len,
        vocab_size=tok.vocab_size, mask_id=tok.mask_id, pad_id=tok.pad_id,
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
        dim_feedforward=cfg.dim_feedforward, dropout=cfg.dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)

    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    step = 0
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        tot, n = 0.0, 0
        for batch in loader:
            tokens = batch["tokens"].to(device)
            maps = batch["map"].to(device)
            opt.zero_grad()
            loss, info = compute_loss(model, tokens, maps, tok)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += info["loss"]
            n += 1
            step += 1
            if step % args.log_every == 0:
                print(
                    f"[train] epoch={epoch} step={step} loss={info['loss']:.4f} "
                    f"acc={info['acc']:.3f} t={info['t']:.2f} mask%={info['masked']*100:.1f}"
                )
        print(f"[train] epoch {epoch} done in {time.time()-t0:.1f}s avg_loss={tot/max(n,1):.4f}")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "cfg": {
                "height": args.height, "width": args.width, "max_len": args.max_len,
                "d_model": args.d_model, "n_layers": args.n_layers, "n_heads": args.n_heads,
            },
        },
        args.save,
    )
    print(f"[train] saved model -> {args.save}")


if __name__ == "__main__":
    main()
