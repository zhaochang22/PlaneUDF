from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree


EPS = 1e-8


@dataclass
class PlanePriorConfig:
    pca_k: int = 32
    pca_min_neighbors: int = 12
    line_ratio_min: float = 0.05
    scatter_max: float = 0.15
    plane_sigma_alpha: float = 1.0
    plane_sigma_min: float = 1e-4
    plane_radius_max: float = 0.05
    plane_radius_beta: float = 0.75
    plane_t_min: float = 1e-4
    plane_t_max: float = 0.03
    plane_t_gamma: float = 0.5
    plane_min_weight: float = 1e-3
    frame_dot_tol: float = 1e-3
    min_valid_priors: int = 1000
    min_valid_ratio: float = 0.05
    random_seed: int = 2026
    adaptive_radius: bool = True
    curvature_eta: float = 0.1
    curvature_eps: float = 1e-6


def _clip(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)


def build_plane_priors(points, cfg=None):
    """Fit the single-scale, projected PCA patches used in PlaneUDF."""
    if cfg is None:
        cfg = PlanePriorConfig()
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape [N, 3].")
    if not np.isfinite(points).all():
        raise ValueError("points contain non-finite values.")
    if points.shape[0] < cfg.pca_min_neighbors:
        raise ValueError("Not enough points to build PCA priors.")

    n_points = points.shape[0]
    density_k = min(int(cfg.pca_k), n_points)
    k = density_k
    tree = cKDTree(points)
    distances, indices = tree.query(points, k=k)

    if k == 1:
        distances = distances[:, None]
        indices = indices[:, None]

    p = points.astype(np.float32)
    p_hat = p.copy()
    p_bar = p.copy()
    u = np.zeros((n_points, 3), dtype=np.float32)
    v = np.zeros((n_points, 3), dtype=np.float32)
    n = np.zeros((n_points, 3), dtype=np.float32)
    sigma_u = np.zeros(n_points, dtype=np.float32)
    sigma_v = np.zeros(n_points, dtype=np.float32)
    rho = np.zeros(n_points, dtype=np.float32)
    rho_base = np.zeros(n_points, dtype=np.float32)
    curvature_score = np.zeros(n_points, dtype=np.float32)
    w = np.zeros(n_points, dtype=np.float32)
    lambda_vals = np.zeros((n_points, 3), dtype=np.float32)
    neighbor_count = np.zeros(n_points, dtype=np.int32)
    valid_mask = np.zeros(n_points, dtype=bool)

    for i in range(n_points):
        local_idx = indices[i]
        local_dist = distances[i]
        finite = np.isfinite(local_dist)
        local_idx = local_idx[finite]
        local_dist = local_dist[finite]
        count = int(local_idx.shape[0])
        neighbor_count[i] = count

        if count < cfg.pca_min_neighbors:
            continue

        neigh = points[local_idx]
        d_k = float(np.max(local_dist))
        tau = max(0.5 * d_k, EPS)
        alpha = np.exp(-(local_dist ** 2) / (2.0 * tau * tau))
        alpha_sum = float(alpha.sum())
        if alpha_sum <= EPS or not np.isfinite(alpha_sum):
            continue

        mu = (alpha[:, None] * neigh).sum(axis=0) / (alpha_sum + EPS)
        centered = neigh - mu
        cov = (alpha[:, None] * centered).T @ centered / (alpha_sum + EPS)
        if not np.isfinite(cov).all():
            continue

        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]
        eigvals = np.maximum(eigvals, 0.0)
        l1, l2, l3 = [float(x) for x in eigvals]
        lambda_vals[i] = eigvals.astype(np.float32)

        eig_sum = l1 + l2 + l3
        if (not np.isfinite(eigvals).all()) or eig_sum < EPS:
            continue
        if l2 / (l1 + EPS) < cfg.line_ratio_min:
            continue

        ui = eigvecs[:, 0]
        vi = eigvecs[:, 1]
        ni = eigvecs[:, 2]
        frame = np.stack([ui, vi, ni], axis=1)
        if np.linalg.det(frame) < 0.0:
            ni = -ni

        rhoi = min(cfg.plane_radius_max, cfg.plane_radius_beta * d_k)
        if rhoi <= 2.0 * cfg.plane_sigma_min:
            continue
        if cfg.plane_t_gamma * rhoi <= cfg.plane_t_min:
            continue

        sui = cfg.plane_sigma_alpha * np.sqrt(l1 + EPS)
        svi = cfg.plane_sigma_alpha * np.sqrt(l2 + EPS)
        sui = float(_clip(sui, cfg.plane_sigma_min, 0.5 * rhoi))
        svi = float(_clip(svi, cfg.plane_sigma_min, 0.5 * rhoi))

        s = eig_sum + EPS
        w_line = _clip((l2 / (l1 + EPS)) / cfg.line_ratio_min, 0.0, 1.0)
        w_plane = _clip((l2 - l3) / (l1 + EPS), 0.0, 1.0)
        w_thin = _clip(1.0 - (l3 / s) / cfg.scatter_max, 0.0, 1.0)
        w_density = _clip(count / float(density_k), 0.0, 1.0)
        wi = float(w_line * w_plane * w_thin * w_density)
        wi = float(_clip(wi, 0.0, 1.0))

        if wi < cfg.plane_min_weight:
            continue

        p_bari = mu.astype(np.float32)
        p_hati = (points[i] - float(np.dot(ni, points[i] - mu)) * ni).astype(np.float32)

        p_bar[i] = p_bari
        p_hat[i] = p_hati
        u[i] = ui.astype(np.float32)
        v[i] = vi.astype(np.float32)
        n[i] = ni.astype(np.float32)
        sigma_u[i] = sui
        sigma_v[i] = svi
        rho[i] = float(rhoi)
        rho_base[i] = float(rhoi)
        w[i] = wi
        valid_mask[i] = True

    if cfg.adaptive_radius:
        for i in np.where(valid_mask)[0]:
            local_idx = indices[i]
            local_dist = distances[i]
            finite = np.isfinite(local_dist) & (local_dist > cfg.curvature_eps)
            local_idx = local_idx[finite]
            local_dist = local_dist[finite]
            if local_idx.shape[0] == 0:
                continue
            valid_neighbors = valid_mask[local_idx]
            local_idx = local_idx[valid_neighbors]
            local_dist = local_dist[valid_neighbors]
            if local_idx.shape[0] == 0:
                continue

            dots = np.abs(n[local_idx].astype(np.float64) @ n[i].astype(np.float64))
            dots = _clip(dots, 0.0, 1.0)
            kappa = float(np.mean((1.0 - dots) / (local_dist + cfg.curvature_eps)))
            if not np.isfinite(kappa) or kappa < 0.0:
                kappa = 0.0
            curvature_score[i] = kappa

            adaptive_rho = float(rho_base[i]) / (1.0 + cfg.curvature_eta * kappa)
            adaptive_rho = float(_clip(adaptive_rho, 0.0, float(rho_base[i])))
            if adaptive_rho <= 2.0 * cfg.plane_sigma_min:
                valid_mask[i] = False
                w[i] = 0.0
                rho[i] = 0.0
                sigma_u[i] = 0.0
                sigma_v[i] = 0.0
                continue
            if cfg.plane_t_gamma * adaptive_rho <= cfg.plane_t_min:
                valid_mask[i] = False
                w[i] = 0.0
                rho[i] = 0.0
                sigma_u[i] = 0.0
                sigma_v[i] = 0.0
                continue
            rho[i] = adaptive_rho
            sigma_u[i] = float(_clip(float(sigma_u[i]), cfg.plane_sigma_min, 0.5 * adaptive_rho))
            sigma_v[i] = float(_clip(float(sigma_v[i]), cfg.plane_sigma_min, 0.5 * adaptive_rho))

    return {
        "p": p,
        "p_hat": p_hat,
        "p_bar": p_bar,
        "u": u,
        "v": v,
        "n": n,
        "sigma_u": sigma_u,
        "sigma_v": sigma_v,
        "rho": rho,
        "rho_base": rho_base,
        "curvature_score": curvature_score,
        "w": w,
        "lambda_vals": lambda_vals,
        "neighbor_count": neighbor_count,
        "valid_mask": valid_mask,
        "selected_scale_k": np.where(valid_mask, int(k), 0).astype(np.int32),
        "scale_score": w.astype(np.float32),
    }


def validate_plane_priors(priors, cfg=None):
    if cfg is None:
        cfg = PlanePriorConfig()
    required = (
        "p",
        "p_hat",
        "p_bar",
        "u",
        "v",
        "n",
        "sigma_u",
        "sigma_v",
        "rho",
        "w",
        "lambda_vals",
        "neighbor_count",
        "valid_mask",
    )
    missing = [key for key in required if key not in priors]
    if missing:
        raise ValueError("Plane prior file missing keys: " + ", ".join(missing))

    p = priors["p"]
    p_hat = priors["p_hat"]
    p_bar = priors["p_bar"]
    u = priors["u"]
    v = priors["v"]
    n = priors["n"]
    sigma_u = priors["sigma_u"]
    sigma_v = priors["sigma_v"]
    rho = priors["rho"]
    w = priors["w"]
    lambda_vals = priors["lambda_vals"]
    valid = priors["valid_mask"].astype(bool) & (w >= cfg.plane_min_weight)

    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("p must have shape [N, 3].")
    for name, arr in (("p", p), ("p_hat", p_hat), ("p_bar", p_bar), ("u", u), ("v", v), ("n", n)):
        if arr.shape != p.shape:
            raise ValueError(name + " must have shape [N, 3].")
        if not np.isfinite(arr).all():
            raise ValueError(name + " contains non-finite values.")
    for name, arr in (("sigma_u", sigma_u), ("sigma_v", sigma_v), ("rho", rho), ("w", w)):
        if arr.shape[0] != p.shape[0]:
            raise ValueError(name + " must have shape [N].")
        if not np.isfinite(arr).all():
            raise ValueError(name + " contains non-finite values.")
    if lambda_vals.shape != p.shape:
        raise ValueError("lambda_vals must have shape [N, 3].")
    if np.any(lambda_vals[:, 0] < lambda_vals[:, 1]) or np.any(lambda_vals[:, 1] < lambda_vals[:, 2]):
        raise ValueError("lambda_vals must be sorted in descending order.")
    if np.any(w < 0.0) or np.any(w > 1.0):
        raise ValueError("w must be in [0, 1].")
    for name in ("rho_base", "curvature_score", "selected_scale_k", "scale_score"):
        if name in priors:
            arr = priors[name]
            if arr.shape[0] != p.shape[0]:
                raise ValueError(name + " must have shape [N].")
            if not np.isfinite(arr).all():
                raise ValueError(name + " contains non-finite values.")

    n_valid = int(valid.sum())
    min_valid = max(cfg.min_valid_priors, int(cfg.min_valid_ratio * p.shape[0]))
    if n_valid < min_valid:
        raise ValueError("Too few valid plane priors: %d < %d." % (n_valid, min_valid))

    uv = np.abs((u[valid] * v[valid]).sum(axis=1))
    un = np.abs((u[valid] * n[valid]).sum(axis=1))
    vn = np.abs((v[valid] * n[valid]).sum(axis=1))
    for name, vec in (("u", u), ("v", v), ("n", n)):
        norms = np.linalg.norm(vec[valid], axis=1)
        if not np.all(np.abs(norms - 1.0) < 1e-3):
            raise ValueError(name + " is not unit length for all valid priors.")
    if np.any(uv >= cfg.frame_dot_tol) or np.any(un >= cfg.frame_dot_tol) or np.any(vn >= cfg.frame_dot_tol):
        raise ValueError("Plane prior frame vectors are not orthogonal within frame_dot_tol.")
    if np.any(sigma_u[valid] <= 0.0) or np.any(sigma_v[valid] <= 0.0) or np.any(rho[valid] <= 0.0):
        raise ValueError("Valid priors require positive sigma_u, sigma_v, and rho.")
    anchor_offsets = np.abs(((p_hat[valid] - p_bar[valid]) * n[valid]).sum(axis=1))
    if np.any(anchor_offsets > max(1e-5, cfg.frame_dot_tol)):
        raise ValueError("p_hat must lie on the local PCA plane for all valid priors.")


def sample_plane_batch_torch(priors, valid_indices, batch_size, device, cfg=None, rng=None):
    if cfg is None:
        cfg = PlanePriorConfig()
    if rng is None:
        rng = np.random.default_rng(cfg.random_seed)
    replace = valid_indices.shape[0] < batch_size
    idx = rng.choice(valid_indices, size=batch_size, replace=replace)

    p = torch.from_numpy(priors["p"][idx]).to(device=device, dtype=torch.float32)
    p_hat = torch.from_numpy(priors["p_hat"][idx]).to(device=device, dtype=torch.float32)
    u = torch.from_numpy(priors["u"][idx]).to(device=device, dtype=torch.float32)
    v = torch.from_numpy(priors["v"][idx]).to(device=device, dtype=torch.float32)
    n = torch.from_numpy(priors["n"][idx]).to(device=device, dtype=torch.float32)
    sigma_u = torch.from_numpy(priors["sigma_u"][idx]).to(device=device, dtype=torch.float32)
    sigma_v = torch.from_numpy(priors["sigma_v"][idx]).to(device=device, dtype=torch.float32)
    rho = torch.from_numpy(priors["rho"][idx]).to(device=device, dtype=torch.float32)
    w = torch.from_numpy(priors["w"][idx]).to(device=device, dtype=torch.float32)
    lambda_vals = torch.from_numpy(priors["lambda_vals"][idx]).to(device=device, dtype=torch.float32)

    a = torch.randn(batch_size, device=device) * sigma_u
    b = torch.randn(batch_size, device=device) * sigma_v
    q = a[:, None] * u + b[:, None] * v
    q_norm = torch.linalg.norm(q, dim=1).clamp_min(EPS)
    scale = torch.clamp(rho / q_norm, max=1.0)
    q = q * scale[:, None]
    r = p_hat + q

    t_upper = torch.minimum(
        torch.full_like(rho, cfg.plane_t_max),
        rho * cfg.plane_t_gamma,
    )
    t_upper = torch.maximum(t_upper, torch.full_like(t_upper, cfg.plane_t_min + EPS))
    t = cfg.plane_t_min + torch.rand(batch_size, device=device) * (t_upper - cfg.plane_t_min)

    return {
        "plane_p": p.detach(),
        "plane_p_hat": p_hat.detach(),
        "plane_u": u.detach(),
        "plane_v": v.detach(),
        "plane_n": n.detach(),
        "plane_r": r.detach(),
        "plane_rho": rho.detach(),
        "plane_sigma_u": sigma_u.detach(),
        "plane_sigma_v": sigma_v.detach(),
        "plane_lambda_vals": lambda_vals.detach(),
        "plane_e_pos": (r + t[:, None] * n).detach(),
        "plane_e_neg": (r - t[:, None] * n).detach(),
        "plane_t": t.detach(),
        "plane_w": w.detach(),
        "plane_idx": torch.from_numpy(idx.astype(np.int64)).to(device=device),
    }
