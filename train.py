"""Train the discrete diffusion waypoint generator (MDM-style).

Usage: python train.py [--epochs N] [--batch-size B] [--save runs/model.pt]
"""
from __future__ import annotations

import argparse
import os
import time

import torch
from torch.utils.data import DataLoader

from uav_path_planning.data import Config as DataConfig
from uav_path_planning.data import PathDataset
from uav_path_planning.diffusion import WaypointMDM
from uav_path_planning.diffusion.loss import compute_loss
from uav_path_planning.tokenizer import Tokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--data-size", type=int, default=4000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--height", type=int, default=20)
    p.add_argument("--width", type=int, default=20)
    p.add_argument("--max-len", type=int, default=16)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", default="runs/model.pt")
    p.add_argument("--log-every", type=int, default=50)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device={device}")

    dcfg = DataConfig(
        height=args.height, width=args.width, max_len=args.max_len, seed=args.seed
    )
    tok = Tokenizer(args.height, args.width, args.max_len)
    dataset = PathDataset(dcfg, args.data_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    print(f"[train] {len(dataset)} examples, vocab={tok.vocab_size}")

    model = WaypointMDM(
        height=args.height, width=args.width, max_len=args.max_len,
        vocab_size=tok.vocab_size, mask_id=tok.mask_id, pad_id=tok.pad_id,
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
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
