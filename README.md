# Diffusion-Based Trajectory Generation for UAV Path Planning

Discrete-diffusion waypoint generation for 2D grid-world UAV path planning, compared with A* and RRT*. A transformer denoises a masked waypoint sequence conditioned on the obstacle map, start cell, and goal cell.

## How It Works

1. `uav_path_planning/environment.py` generates random occupancy grids with blob obstacles and picks start/goal cells.
2. `uav_path_planning/planners/` solves each world with A* (8-connected optimal grid search) or RRT* (sampling-based planner with line-of-sight edges) to produce reference paths.
3. `uav_path_planning/tokenizer.py` encodes paths as fixed-length token sequences (cell ids, plus MASK and PAD ids).
4. `uav_path_planning/diffusion/` trains `WaypointMDM` with masked cross-entropy and samples by confidence-ranked unmasking. Conditioning uses per-cell obstacle features, a global map embedding, and a timestep embedding.

## Repository Layout

```
train.py                  Training entry point
eval.py                   Evaluation of diffusion vs A* vs RRT*
compare.py                Table and plots for the same comparison
config.py                 TrainConfig and EvalConfig defaults
requirements.txt          Runtime dependencies
requirements-dev.txt      Test dependencies
run_demo.ps1              Windows demo: venv setup, training, evaluation
uav_path_planning/
  environment.py          World, generate_world(), pick_start_goal()
  tokenizer.py            Cell ids and MASK/PAD token encoding
  data.py                 PathDataset and procedural training data
  visualize.py            Matplotlib plotting helpers
  planners/
    astar.py              A* grid planner
    rrt_star.py           RRT* grid planner
  diffusion/
    model.py              WaypointMDM transformer denoiser
    loss.py               compute_loss() masked cross-entropy
    schedule.py           Noise schedule and ELBO weight
    sampling.py           sample_waypoints() confidence-ranked unmasking
tests/                    Pytest suite
runs/                     Training checkpoints and evaluation output (gitignored)
```

## Installation

Requires Python 3.10+ with NumPy, PyTorch, and Matplotlib.

```bash
# Linux/macOS
python3 -m venv .venv
source .venv/bin/activate

# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -r requirements-dev.txt
```

## Training

```bash
python train.py --epochs 30 --batch-size 64 --data-size 4000 --save runs/model.pt
```

Defaults match `TrainConfig` in `config.py`; CLI flags override them. `--small` selects a smaller CPU-friendly grid, model, and dataset; explicit flags override its defaults.

| Flag | Default | Description |
|------|---------|-------------|
| `--small` | off | Use the small CPU config |
| `--epochs` | 30 | Training epochs |
| `--batch-size` | 64 | DataLoader batch size |
| `--data-size` | 4000 | Procedural training examples |
| `--lr` | 3e-4 | AdamW learning rate |
| `--height` / `--width` | 20 | Grid dimensions |
| `--max-len` | 16 | Waypoint sequence length (start + interior + goal) |
| `--d-model` | 128 | Transformer hidden dimension |
| `--n-layers` | 4 | Transformer encoder layers |
| `--n-heads` | 4 | Attention heads |
| `--seed` | 0 | Random seed |
| `--save` | `runs/model.pt` | Checkpoint output path |
| `--log-every` | 50 | Print metrics every N steps |

`--d-model` must be even and divisible by `--n-heads`.

## Evaluation

```bash
python eval.py --model runs/model.pt --num-worlds 20 --steps 32
```

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `runs/model.pt` | Saved checkpoint |
| `--num-worlds` | 20 | Test worlds |
| `--steps` | 32 | Diffusion sampling steps |
| `--seed` | 7 | Random seed |
| `--out` | `runs/eval` | Output directory for plots and `metrics.json` |

`eval.py` compares A*, RRT*, and diffusion on the same worlds. A path succeeds only if it starts at the start cell, ends at the goal cell, stays on free cells, and every segment is line-of-sight clear. It saves up to 8 comparison plots (`world_*.png`) and `metrics.json`.

`compare.py` uses the same evaluation code, prints a comparison table, and saves `compare_metrics.json` and up to 6 plots (`compare_world_*.png`). Its defaults are 10 worlds and seed 42.

## Demo (Windows PowerShell)

```powershell
.\run_demo.ps1
```

The script creates `.venv` if needed with `python`, installs `requirements.txt`, trains `runs/fast.pt`, and evaluates it on 5 worlds with 16 steps into `runs/eval_fast`.

## Testing

```bash
pytest tests/
```

The suite covers the environment, planners, tokenizer, and diffusion modules.

## Configuration

`config.py` holds the baseline `TrainConfig` and `EvalConfig` dataclasses used by `train.py`, `eval.py`, and `compare.py`. CLI flags override the corresponding defaults.

```python
from config import TrainConfig

cfg = TrainConfig(epochs=50, d_model=256)
```

## Limits

- Paths are 2D grid-cell sequences. There is no continuous-space motion, vehicle dynamics, or flight safety check.
- Diffusion sampling can return invalid paths; evaluation filters them using the start/goal, free-cell, and line-of-sight checks above.
- No trained checkpoint is committed. `runs/` is gitignored, so evaluation skips diffusion when the checkpoint at `--model` is missing.
- Reported metrics come from randomly generated worlds for one seed, not real maps or a multi-seed benchmark.

## References

- MDM: Masked Diffusion Models, Hoogeboom et al., 2021
- MDLM: Masked Diffusion Language Models, Lou et al., 2024
- MaskGIT: Chang et al., 2022 (confidence-ranked unmasking)
