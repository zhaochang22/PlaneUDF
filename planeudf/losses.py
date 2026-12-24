import torch
import torch.nn.functional as F


EPS = 1e-8


def weighted_mean(values, weights, eps=EPS):
    values = values.reshape(-1)
    weights = weights.reshape(-1).to(dtype=values.dtype, device=values.device)
    return (values * weights).sum() / (weights.sum() + eps)


def weighted_plane_near_loss(d_pos, d_neg, target, weights, eps=EPS):
    d_pos = d_pos.reshape(-1)
    d_neg = d_neg.reshape(-1)
    target = target.reshape(-1).to(dtype=d_pos.dtype, device=d_pos.device)
    weights = weights.reshape(-1).to(dtype=d_pos.dtype, device=d_pos.device)
    per_prior = 0.5 * (torch.abs(d_pos - target) + torch.abs(d_neg - target))
    return weighted_mean(per_prior, weights, eps=eps)


def normal_alignment_loss(grad_pos, grad_neg, normals, weights, eps=EPS):
    normals = F.normalize(normals, dim=-1, eps=eps)
    grad_pos = F.normalize(grad_pos, dim=-1, eps=eps)
    grad_neg = F.normalize(grad_neg, dim=-1, eps=eps)
    pos_loss = 1.0 - torch.abs((grad_pos * normals).sum(dim=-1))
    neg_loss = 1.0 - torch.abs((grad_neg * normals).sum(dim=-1))
    return weighted_mean(0.5 * (pos_loss + neg_loss), weights, eps=eps)


def chamfer(first, second):
    """Symmetric mean nearest-neighbour distance, in unsquared units."""
    with torch.no_grad():
        distances = torch.cdist(first, second, compute_mode="donot_use_mm_for_euclid_dist")
        nearest_first = distances.argmin(dim=0)
        nearest_second = distances.argmin(dim=1)
    forward = torch.linalg.vector_norm(first - second[nearest_second], dim=1)
    backward = torch.linalg.vector_norm(second - first[nearest_first], dim=1)
    return (forward.mean() + backward.mean()) * 0.5


def gradient(field, points):
    return torch.autograd.grad(field.sum(), points, create_graph=True)[0]


def objective(model, queries, targets, patch, coefficients, project):
    """The four variants share the same data term and late projection term."""
    queries.requires_grad_(True)
    distance = model(queries)
    direction = F.normalize(gradient(distance, queries), dim=1)
    pulled = queries - direction * distance
    data = chamfer(targets, pulled)
    projection = plane = normal = data.new_zeros(())
    if project:
        new_direction = F.normalize(gradient(model(pulled), pulled), dim=1)
        mismatch = 1 - F.cosine_similarity(new_direction, direction, dim=1).abs()
        weight = torch.where(distance < 0.03, distance.abs(), 0).flatten()
        projection = 0.001 * (mismatch * torch.exp(10 * weight)).mean()

    plane_coef, normal_coef = coefficients
    if patch is not None:
        probes = torch.cat((patch["plane_e_pos"], patch["plane_e_neg"]))
        probes.requires_grad_(bool(normal_coef))
        values = model(probes)
        reliability = patch["plane_w"]
        if plane_coef:
            plane = weighted_plane_near_loss(*values.chunk(2), patch["plane_t"], reliability)
        if normal_coef:
            axes = gradient(values, probes)
            normal = normal_alignment_loss(*axes.chunk(2), patch["plane_n"], reliability)
    total = data + projection + plane_coef * plane + normal_coef * normal
    return dict(total=total, data=data, projection=projection, plane=plane, normal=normal)
