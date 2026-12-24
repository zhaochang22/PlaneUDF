from dataclasses import dataclass
import math

import numpy as np
import torch

from .losses import objective
from .model import DistanceField
from .priors import PlanePriorConfig, build_plane_priors, sample_plane_batch_torch, validate_plane_priors
from .queries import build_queries


COEFFICIENTS = {
    "BASE": (0.0, 0.0),
    "G-P": (0.05, 0.0),
    "G-N": (0.0, 0.005),
    "G-PN": (0.05, 0.005),
}


@dataclass(frozen=True)
class Schedule:
    steps: int = 50_000
    warmup: int = 1_000
    batch: int = 5_000
    pairs: int = 4_096
    query_count: int = 1_000_000
    resolution: int = 256
    threshold: float = 0.003

    def learning_rate(self, step):
        if step < self.warmup:
            return 0.001 * step / self.warmup
        phase = (step - self.warmup) / (self.steps - self.warmup)
        return 0.0005 * (1 + math.cos(math.pi * phase))


DEMO = Schedule(steps=600, warmup=60, batch=256, pairs=256, query_count=50_000,
                resolution=64, threshold=0.01)


def normalize(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected three finite whitespace-separated XYZ columns.")
    lower, upper = points.min(axis=0), points.max(axis=0)
    center = (lower + upper) * 0.5
    scale = float((upper - lower).max())
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("Input extent must be positive and finite.")
    return ((points - center) / scale).astype(np.float32), center, scale


def fit(points, variant, seed, device, schedule):
    coefficients = COEFFICIENTS[variant]
    config = PlanePriorConfig()
    anchors = np.random.default_rng(config.random_seed)
    valid = np.empty(0, dtype=np.int64)
    if any(coefficients):
        priors = build_plane_priors(points, config)
        validate_plane_priors(priors, config)
        valid = np.flatnonzero(priors["valid_mask"] & (priors["w"] >= config.plane_min_weight))
        print(f"Valid patches: {len(valid)}/{len(points)}", flush=True)
    pool = build_queries(points, target_count=schedule.query_count, training_seed=seed)
    torch.manual_seed(seed)
    model = DistanceField(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    interval = min(1000, max(1, schedule.steps // 5))
    for step in range(schedule.steps):
        optimizer.param_groups[0]["lr"] = schedule.learning_rate(step)
        optimizer.zero_grad(set_to_none=True)
        queries, targets = (torch.as_tensor(array, device=device) for array in pool.sample(schedule.batch))
        patch = None
        if len(valid):
            patch = sample_plane_batch_torch(priors, valid, schedule.pairs, device, config, anchors)
        losses = objective(model, queries, targets, patch, coefficients, step > 0.8 * schedule.steps)
        losses["total"].backward()
        optimizer.step()
        if step == 0 or (step + 1) % interval == 0 or step + 1 == schedule.steps:
            if not torch.isfinite(losses["total"]):
                raise FloatingPointError(f"Nonfinite loss at step {step}.")
            stats = " ".join(f"{name}={value.item():.7g}" for name, value in losses.items())
            print(f"{step + 1}/{schedule.steps} {stats}", flush=True)
    return model.eval(), dict(valid_patches=len(valid), queries=len(pool.query))
