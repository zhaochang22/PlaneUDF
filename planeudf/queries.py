"""Point queries for the MB-UDF data term, independent of PlaneUDF's patch probes."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class QueryPool:
    query: np.ndarray
    target: np.ndarray
    rng: np.random.RandomState

    def sample(self, batch_size):
        """Use the original (N - 1) // 10 groups and one shared offset per batch."""
        groups = (len(self.query) - 1) // 10
        if not 1 <= batch_size <= groups:
            raise ValueError(f"Batch size must be between 1 and {groups}. Increase target_count for larger batches.")
        column = self.rng.choice(10, size=1)
        rows = self.rng.choice(groups, size=batch_size, replace=False)
        indices = rows * 10 + column
        return self.query[indices], self.target[indices]


def _neighborhoods(tree, points):
    """Measure local spacing and identify the sparsest two percent of neighborhoods."""
    spacing = np.empty(len(points))
    mean_distance = np.empty(len(points))
    count = min(500, len(points))
    for start in range(0, len(points), 4096):
        block = slice(start, start + 4096)
        distances = tree.query(points[block], k=count)[0]
        spacing[block] = distances[:, 50]
        mean_distance[block] = distances.mean(axis=1)
    return spacing, points[mean_distance > np.percentile(mean_distance, 98)]


def build_queries(points, seed=2026, *, target_count=1_000_000, training_seed=None):
    """Prepare noisy, boundary and uniform queries from normalized input XYZ.

    Rounding to nine decimal places reproduces the normalized XYZ file used
    only for data queries. Each training run draws mini-batches from its own
    random stream while the query cache stays fixed across variants.
    target_count controls the nominal near-input count before adding extra
    samples and trimming each pass to a multiple of the block size.
    """
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 60 or not np.isfinite(points).all():
        raise ValueError("Expected at least 60 finite normalized XYZ points.")
    if target_count < 1:
        raise ValueError("target_count must be positive.")
    rng = np.random.RandomState(seed)
    block_size = len(points) // 60
    selected = rng.choice(len(points), size=60 * block_size, replace=False)
    cloud = points[selected].astype(np.float64).round(9).astype(np.float32)
    tree = cKDTree(cloud)
    spacing, boundary = _neighborhoods(tree, cloud)
    repeated = np.repeat(boundary, 3, axis=0)
    uniform_count = min(5000, len(cloud) // 10)
    passes = max(1, target_count // len(cloud))
    total = len(cloud) + 4 * len(boundary) + uniform_count
    per_pass = total - total % block_size
    query = np.empty((passes, per_pass, 3), dtype=np.float32)
    target = np.empty_like(query)
    scale = 0.27
    boundary_scale = (0.03 * scale) * np.array([2.0, 2.0, 1.0])
    for index in range(passes):
        candidates = np.vstack((
            cloud + (scale * spacing[:, None]) * rng.standard_normal(cloud.shape),
            boundary + (0.02 * scale) * rng.standard_normal(boundary.shape),
            repeated + boundary_scale * rng.standard_normal(repeated.shape),
            rng.uniform(-0.55, 0.55, (uniform_count, 3)),
        ))[:per_pass]
        query[index] = candidates
        target[index] = cloud[tree.query(candidates)[1]]
    batch_rng = np.random.RandomState(seed if training_seed is None else training_seed)
    return QueryPool(query.reshape(-1, 3), target.reshape(-1, 3), batch_rng)
