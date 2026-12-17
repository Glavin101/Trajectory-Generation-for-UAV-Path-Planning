"""Train the discrete diffusion waypoint generator (MDM-style).

Generates training data from random grid worlds solved by A*/RRT*, tokenizes
the resulting paths, and trains a bidirectional transformer denoiser to
recover masked waypoints conditioned on the obstacle map and endpoints.

Usage:
    python train.py [--epochs N] [--batch-size B] [--save runs/model.pt]
    python train.py --help   # show all options with descriptions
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
}


def parse_args():
    cfg = TrainConfig()
    p = argparse.ArgumentParser(
        description="Train the discrete diffusion waypoint generator (WaypointMDM).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--small", action="store_true",
                   help="fast CPU-friendly config: small grid, small model, less data")
    p.add_argument("--epochs", type=int, default=cfg.epochs,
                   help="Number of training epochs")
    p.add_argument("--batch-size", type=int, default=cfg.batch_size,
                   help="DataLoader batch size")
    p.add_argument("--data-size", type=int, default=cfg.data_size,
                   help="Number of procedural training examples to generate")
    p.add_argument("--lr", type=float, default=cfg.lr,
                   help="AdamW learning rate")
    p.add_argument("--height", type=int, default=cfg.height,
                   help="Grid height (rows)")
    p.add_argument("--width", type=int, default=cfg.width,
                   help="Grid width (columns)")
    p.add_argument("--max-len", type=int, default=cfg.max_len,
                   help="Max waypoint sequence length (start + interior + goal)")
    p.add_argument("--d-model", type=int, default=cfg.d_model,
                   help="Transformer hidden dimension")
    p.add_argument("--n-layers", type=int, default=cfg.n_layers,
                   help="Number of transformer encoder layers")
    p.add_argument("--n-heads", type=int, default=cfg.n_heads,
                   help="Number of attention heads")
    p.add_argument("--seed", type=int, default=cfg.seed,
                   help="Random seed for reproducibility")
    p.add_argument("--save", type=str, default=cfg.save,
                   help="Path to save the model checkpoint")
    p.add_argument("--log-every", type=int, default=cfg.log_every,
                   help="Print training metrics every N steps")
    args = p.parse_args()
    if args.small:
        # small/fast defaults so train+eval finishes in a few minutes on CPU;
        # explicit CLI flags still win over these
        for name in ("epochs", "batch_size", "data_size", "height", "width",
                     "max_len", "d_model", "n_layers", "n_heads"):
            if getattr(args, name) == getattr(cfg, name):
                setattr(args, name, _SMALL_DEFAULTS[name])
        if args.save == cfg.save:
            args.save = "runs/small_model.pt"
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
