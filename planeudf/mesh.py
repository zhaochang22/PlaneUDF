from itertools import product

import mcubes
import numpy as np
import torch
from scipy.ndimage import minimum_filter


HALF_WIDTH = np.float32(0.55)


def sample_field(model, resolution, device):
    """Evaluate the unsigned field and its spatial gradient in small cubes."""
    axis = torch.linspace(-0.55, 0.55, resolution, device=device)
    values = np.empty((resolution,) * 3, dtype=np.float32)
    gradients = np.empty((*values.shape, 3), dtype=np.float32)
    blocks = [slice(start, start + 32) for start in range(0, resolution, 32)]
    for region in product(blocks, repeat=3):
        axes = [axis[part] for part in region]
        grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
        points = grid.view(-1, 3).requires_grad_(True)
        distances = model(points)
        normals = torch.autograd.grad(distances.sum(), points)[0]
        values[region] = distances.detach().view(grid.shape[:-1]).cpu().numpy()
        gradients[region] = normals.view(grid.shape).cpu().numpy()
    if not (np.isfinite(values).all() and np.isfinite(gradients).all()):
        raise ValueError("Nonfinite UDF values or gradients during extraction.")
    return values, gradients


def weld(vertices, faces, spacing):
    bins = np.rint(vertices / max(1e-10, spacing * 1e-6)).astype(np.int64)
    groups = np.unique(bins, axis=0, return_inverse=True)[1].reshape(-1)
    sums = np.column_stack([np.bincount(groups, weights=axis) for axis in vertices.T])
    positions = sums / np.bincount(groups)[:, None]
    indices = groups[faces]
    indices = indices[np.all(indices != np.roll(indices, 1, axis=1), axis=1)]
    used, compact = np.unique(indices.reshape(-1), return_inverse=True)
    return positions[used], compact.reshape(-1, 3)


def extract(values, gradients, threshold=0.003):
    """Assign signs locally using the gradient at the lowest-index corner."""
    resolution = len(values)
    minimum = float(values.min())
    options = [threshold, 0.01, 0.02, 0.05]
    if minimum > threshold:
        options.append(minimum + max(1e-6, minimum * 0.001))
    minima = minimum_filter(values, size=2)[1:, 1:, 1:]
    previous = None
    for limit in sorted(options):
        if limit < threshold or (previous is not None and np.isclose(previous, limit)):
            continue
        previous = limit
        blocks, triangles = [], []
        offset = 0
        for east, north, height in np.argwhere(minima <= limit):
            cell = np.s_[east:east+2, north:north+2, height:height+2]
            axes = gradients[cell]
            flipped = np.einsum("...i,i->...", axes, axes[0, 0, 0]) < 0
            local = np.where(flipped, -values[cell], values[cell])
            if local.min() >= 0:
                continue
            vertices, faces = mcubes.marching_cubes(local.astype(np.float64), 0.0)
            if len(faces):
                blocks.append(vertices + [east, north, height])
                triangles.append(faces.astype(np.int64) + offset)
                offset += len(vertices)
        if triangles:
            width = float(HALF_WIDTH + HALF_WIDTH)
            vertices = np.vstack(blocks) / (resolution - 1) * width - HALF_WIDTH
            mesh = weld(vertices, np.vstack(triangles), width / (resolution - 1))
            if len(mesh[1]):
                return mesh[0], mesh[1], limit
    raise RuntimeError("No surface found at the candidate thresholds. The trained field is saved.")


def write_mesh(path, vertices, faces):
    with path.open("w", encoding="ascii") as output:
        np.savetxt(output, vertices, fmt="v %.12g %.12g %.12g")
        np.savetxt(output, faces + 1, fmt="f %d %d %d")
