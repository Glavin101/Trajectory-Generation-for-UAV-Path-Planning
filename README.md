<img src="assets/icon.svg" width="64" height="64" alt="">

# Diffusion-Based Trajectory Generation for UAV Path Planning

Discrete-diffusion waypoint generation for 2D grid-world UAV path planning, benchmarked against classical planners (A* and RRT*). A bidirectional transformer learns to denoise a fully masked waypoint sequence into a collision-free trajectory conditioned on the obstacle map, start cell, and goal cell.

## How It Works

### Architecture Overview

```
Environment (random grid worlds)
  -> Classical Planners (A*, RRT*) produce reference trajectories
    -> Tokenizer encodes paths as discrete token sequences
      -> Discrete Diffusion Model (WaypointMDM) learns to generate them
        -> Sampling: confidence-ranked unmasking produces new trajectories
```

1. **Environment** (`uav_path_planning/environment.py`): Generates random occupancy-grid worlds with clustered blob obstacles, picks start/goal pairs far enough apart, and provides connectivity checks.

2. **Classical Planners** (`uav_path_planning/planners/`): A* (optimal shortest path on 8-connected grid) and RRT* (sampling-based near-optimal planner with line-of-sight edges). These solve training worlds to produce reference trajectories.

3. **Tokenizer** (`uav_path_planning/tokenizer.py`): Maps each grid cell to a unique token id (row-major). Adds special MASK and PAD tokens. A trajectory becomes a fixed-length sequence: `[start_token, interior_1, ..., goal_token, PAD, ...]`.

4. **Discrete Diffusion Model** (`uav_path_planning/diffusion/`): The core `WaypointMDM` is a bidirectional transformer denoiser that operates on token sequences in the style of MDM (Masked Diffusion Models) for language:
   - **Training**: For each example, sample a continuous noise time `t ~ U(eps, 1)`. Independently mask each interior token with probability `t` (start/goal are pinned). Train the model to predict the original tokens at masked positions using cross-entropy loss. The model also receives the obstacle map and timestep as conditioning signals.
   - **Sampling**: Start from a fully masked sequence (all interior positions = MASK). At each of `steps` iterations, compute logits, rank still-masked positions by prediction confidence, and unmask the top group. Repeat until all positions are revealed. This mirrors how MaskGIT/MDLM decode text token-by-token.
   - **Conditioning**: Three signals injected into every token: per-cell obstacle features from a CNN encoder, a global map embedding, and a sinusoidal timestep embedding.

### The MDM-Style Token-by-Token Paradigm

The diffusion process treats waypoint generation as *discrete denoising*:

| Phase | Description |
|-------|-------------|
| Forward (training) | Each token is independently replaced by MASK with probability `t`. At `t=0` the sequence is clean; at `t=1` it is fully masked. |
| Reverse (sampling) | Start fully masked. Over `steps` iterations, progressively unmask the most confident positions until the full trajectory is revealed. |

This is analogous to MDM/MDLM for text: instead of generating words left-to-right autoregressively, the model fills in a partially visible sequence by iterating from fully masked to fully unmasked, choosing which tokens to commit based on model confidence. The advantage for path planning is that start and goal are pinned as hard constraints, and interior waypoints are generated globally rather than sequentially.

## Directory Layout

```
train.py                  # Training entry point
eval.py                   # Evaluation: diffusion vs A* vs RRT*
config.py                 # Central hyperparameter dataclass (TrainConfig, EvalConfig)
requirements.txt          # Python dependencies
run_demo.ps1              # One-shot demo: venv setup + fast train + eval
assets/
  icon.svg                # Project icon
uav_path_planning/
  __init__.py
  environment.py          # World class, generate_world(), pick_start_goal()
  tokenizer.py            # Tokenizer: cell <-> token id mapping
  data.py                 # PathDataset: procedural training data via A*/RRT*
  visualize.py            # Matplotlib plotting utilities
  planners/
    __init__.py
    astar.py              # A* optimal grid planner (8-connected)
    rrt_star.py           # RRT* sampling-based planner
  diffusion/
    __init__.py
    model.py              # WaypointMDM: bidirectional transformer denoiser
    loss.py               # compute_loss(): masked cross-entropy objective
    schedule.py           # Noise schedule: sample_noise_time(), elbo_weight()
    sampling.py           # sample_waypoints(): confidence-ranked unmasking
runs/                     # Model checkpoints and eval output (gitignored)
```

## Installation

Requires Python 3.10+ with PyTorch, NumPy, and Matplotlib.

```bash
# Create a virtual environment
python3 -m venv .venv

# Activate it
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training

```bash
python train.py --epochs 30 --batch-size 64 --data-size 4000 --save runs/model.pt
```

**Key arguments:**

| Flag | Default | Description |
|------|---------|-------------|
| `--epochs` | 30 | Number of training epochs |
| `--batch-size` | 64 | DataLoader batch size |
| `--data-size` | 4000 | Number of procedural training examples |
| `--lr` | 3e-4 | AdamW learning rate |
| `--height` / `--width` | 20 | Grid dimensions |
| `--max-len` | 16 | Max waypoint sequence length (start + interior + goal) |
| `--d-model` | 128 | Transformer hidden dimension |
| `--n-layers` | 4 | Number of transformer encoder layers |
| `--n-heads` | 4 | Number of attention heads |
| `--seed` | 0 | Random seed |
| `--save` | runs/model.pt | Checkpoint output path |
| `--log-every` | 50 | Print metrics every N steps |

**Fast CPU training (for quick demos):**

```bash
python train.py --epochs 3 --batch-size 32 --data-size 500 --d-model 64 --n-layers 2 --save runs/fast.pt
```

### Evaluation

```bash
python eval.py --model runs/model.pt --num-worlds 20 --steps 32
```

**Key arguments:**

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | runs/model.pt | Path to saved checkpoint |
| `--num-worlds` | 20 | Number of test worlds to evaluate |
| `--steps` | 32 | Number of diffusion sampling steps |
| `--seed` | 7 | Random seed |
| `--out` | runs/eval | Output directory for figures and metrics.json |

Evaluation compares A*, RRT*, and the diffusion model on success rate (collision-free path reaching the goal), mean path length, and runtime. Side-by-side comparison plots are saved as PNGs in the output directory.

### One-Shot Demo (Windows PowerShell)

```powershell
.\run_demo.ps1
```

This script creates a venv if needed, installs dependencies, trains a small model quickly on CPU, and runs evaluation -- all in one command.

## Configuration

All hyperparameters live in `config.py` as `TrainConfig` and `EvalConfig` dataclasses. CLI flags override config defaults when provided. Edit `config.py` to change baseline values without touching the training/eval scripts.

```python
from config import TrainConfig

cfg = TrainConfig(epochs=50, d_model=256)  # programmatic override
```

## References

- **MDM**: Masked Diffusion Models -- Hoogeboom et al., 2021
- **MDLM**: Masked Diffusion Language Models -- Lou et al., 2024
- **MaskGIT**: Chang et al., 2022 (confidence-ranked unmasking)