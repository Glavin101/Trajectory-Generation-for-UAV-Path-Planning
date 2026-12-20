"""Tests for diffusion modules: schedule, loss, model, sampling."""
import numpy as np
import pytest
import torch

from uav_path_planning.diffusion.schedule import sample_noise_time, mask_prob, elbo_weight
from uav_path_planning.diffusion.loss import compute_loss
from uav_path_planning.diffusion.model import WaypointMDM
from uav_path_planning.diffusion.sampling import sample_waypoints
from uav_path_planning.tokenizer import Tokenizer


H, W = 12, 12
MAX_LEN = 10
D_MODEL = 32
N_LAYERS = 2
N_HEADS = 4


@pytest.fixture
def tokenizer():
    return Tokenizer(H, W, MAX_LEN)


@pytest.fixture
def model(tokenizer):
    m = WaypointMDM(
        height=H, width=W, max_len=MAX_LEN,
        vocab_size=tokenizer.vocab_size, mask_id=tokenizer.mask_id, pad_id=tokenizer.pad_id,
        d_model=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS,
    )
    m.eval()
    return m


@pytest.fixture
def model_train(tokenizer):
    m = WaypointMDM(
        height=H, width=W, max_len=MAX_LEN,
        vocab_size=tokenizer.vocab_size, mask_id=tokenizer.mask_id, pad_id=tokenizer.pad_id,
        d_model=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS,
    )
    m.train()
    return m


@pytest.fixture
def sample_map():
    obstacles = np.zeros((H, W), dtype=bool)
    obstacles[3:5, 3:5] = True
    return torch.from_numpy(obstacles.astype(np.float32))[None, None]


class TestSchedule:
    def test_sample_noise_time_shape(self):
        t = sample_noise_time(8)
        assert t.shape == (8,)

    def test_sample_noise_time_range(self):
        t = sample_noise_time(1000)
        assert (t >= 1e-3).all()
        assert (t <= 1.0 + 1e-6).all()

    def test_mask_prob_identity(self):
        t = torch.tensor([0.3, 0.7])
        p = mask_prob(t)
        assert torch.allclose(p, t)

    def test_elbo_weight_positive(self):
        t = sample_noise_time(100)
        w = elbo_weight(t)
        assert (w > 0).all()
        assert torch.isfinite(w).all()


class TestModel:
    def test_forward_shape(self, model, tokenizer, sample_map):
        tokens = torch.full((2, MAX_LEN), tokenizer.pad_id, dtype=torch.long)
        t = torch.tensor([0.5, 0.5])
        logits = model(tokens, sample_map.expand(2, -1, -1, -1), t)
        assert logits.shape == (2, MAX_LEN, tokenizer.vocab_size)

    def test_forward_finite(self, model, tokenizer, sample_map):
        tokens = torch.full((1, MAX_LEN), tokenizer.pad_id, dtype=torch.long)
        t = torch.tensor([0.5])
        logits = model(tokens, sample_map, t)
        assert torch.isfinite(logits).all()

    def test_vocab_bounds(self, model, tokenizer, sample_map):
        tokens = torch.full((1, MAX_LEN), tokenizer.pad_id, dtype=torch.long)
        t = torch.tensor([0.5])
        logits = model(tokens, sample_map, t)
        assert logits.shape[-1] == tokenizer.vocab_size


class TestLoss:
    def test_loss_finite(self, model_train, tokenizer, sample_map):
        tokens = torch.full((2, MAX_LEN), tokenizer.pad_id, dtype=torch.long)
        tokens[:, 0] = tokenizer._cell_id((0, 0))
        tokens[:, -1] = tokenizer._cell_id((H - 1, W - 1))
        tokens[:, 1:-1] = tokenizer._cell_id((1, 1))
        loss, info = compute_loss(model_train, tokens, sample_map.expand(2, -1, -1, -1), tokenizer)
        assert torch.isfinite(loss)
        assert loss.item() > 0
        assert "loss" in info

    def test_loss_decreases(self, model_train, tokenizer, sample_map):
        """Loss should decrease after a few gradient steps on a fixed batch."""
        tokens = torch.full((4, MAX_LEN), tokenizer.pad_id, dtype=torch.long)
        for i in range(4):
            tokens[i, 0] = tokenizer._cell_id((i % H, 0))
            tokens[i, -1] = tokenizer._cell_id(((i + 5) % H, W - 1))
            tokens[i, 1:-1] = tokenizer._cell_id((1, 1))
        maps = sample_map.expand(4, -1, -1, -1)

        torch.manual_seed(0)
        loss_before, _ = compute_loss(model_train, tokens, maps, tokenizer)

        optimizer = torch.optim.Adam(model_train.parameters(), lr=1e-3)
        for _ in range(20):
            loss, _ = compute_loss(model_train, tokens, maps, tokenizer)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        torch.manual_seed(0)
        loss_after, _ = compute_loss(model_train, tokens, maps, tokenizer)
        assert loss_after.item() < loss_before.item()

    def test_loss_with_elbo_weight(self, model_train, tokenizer, sample_map):
        tokens = torch.full((2, MAX_LEN), tokenizer.pad_id, dtype=torch.long)
        tokens[:, 0] = tokenizer._cell_id((0, 0))
        tokens[:, -1] = tokenizer._cell_id((H - 1, W - 1))
        tokens[:, 1:-1] = tokenizer._cell_id((1, 1))
        loss, info = compute_loss(
            model_train, tokens, sample_map.expand(2, -1, -1, -1), tokenizer,
            use_elbo_weight=True,
        )
        assert torch.isfinite(loss)
        assert loss.item() > 0


class TestSampling:
    def test_output_shape(self, model, tokenizer, sample_map):
        start = torch.tensor([tokenizer._cell_id((0, 0))], dtype=torch.long)
        goal = torch.tensor([tokenizer._cell_id((H - 1, W - 1))], dtype=torch.long)
        out = sample_waypoints(model, sample_map, start, goal, tokenizer, steps=8, device=torch.device("cpu"))
        assert out.shape == (1, MAX_LEN)

    def test_pinned_start_goal(self, model, tokenizer, sample_map):
        start_id = tokenizer._cell_id((0, 0))
        goal_id = tokenizer._cell_id((H - 1, W - 1))
        start = torch.tensor([start_id], dtype=torch.long)
        goal = torch.tensor([goal_id], dtype=torch.long)
        out = sample_waypoints(model, sample_map, start, goal, tokenizer, steps=8, device=torch.device("cpu"))
        assert out[0, tokenizer.start_pos].item() == start_id
        assert out[0, tokenizer.goal_pos].item() == goal_id

    def test_vocab_bounds_in_output(self, model, tokenizer, sample_map):
        start = torch.tensor([tokenizer._cell_id((0, 0))], dtype=torch.long)
        goal = torch.tensor([tokenizer._cell_id((H - 1, W - 1))], dtype=torch.long)
        out = sample_waypoints(model, sample_map, start, goal, tokenizer, steps=8, device=torch.device("cpu"))
        assert (out >= 0).all()
        assert (out < tokenizer.vocab_size).all()

    def test_batch_sampling(self, model, tokenizer):
        B = 3
        maps = torch.zeros(B, 1, H, W)
        starts = torch.tensor([tokenizer._cell_id((i, 0)) for i in range(B)], dtype=torch.long)
        goals = torch.tensor([tokenizer._cell_id((H - 1, W - 1 - i)) for i in range(B)], dtype=torch.long)
        out = sample_waypoints(model, maps, starts, goals, tokenizer, steps=6, device=torch.device("cpu"))
        assert out.shape == (B, MAX_LEN)