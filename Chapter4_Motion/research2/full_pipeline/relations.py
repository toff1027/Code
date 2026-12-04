"""Observable-history conflict anchors and explicitly geometric passage proxies.

Relations are defined at intersections of current-velocity rays, not inferred
traffic priority or psychological yielding. Unknown pairs are masked. Future
positions are read only by the separate target builder during supervision.
"""
import torch

RELATION_NAMES = ["no_joint_passage", "receiver_first", "sender_first", "near_simultaneous"]
SWAP_RELATION = [0, 2, 1, 3]


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def conflict_anchors(p0, v0, agents, horizon_s):
    """History-only pair anchors; dimensions [B, receiver, sender, ...]."""
    pi, pj = p0[:, :, None], p0[:, None, :]
    vi, vj = v0[:, :, None], v0[:, None, :]
    rel = pj - pi
    denom = cross2(vi, vj)
    safe = torch.where(denom.abs() > 1e-5, denom, torch.ones_like(denom))
    ti, tj = cross2(rel, vj) / safe, cross2(rel, vi) / safe
    speed = v0.norm(dim=-1)
    angle_sine = denom.abs() / (speed[:, :, None] * speed[:, None, :]).clamp_min(1e-5)
    n = p0.shape[1]
    candidate = (agents[:, :, None] & agents[:, None, :]
                 & ~torch.eye(n, dtype=torch.bool, device=p0.device)[None]
                 & (speed[:, :, None] > 0.5) & (speed[:, None, :] > 0.5)
                 & (angle_sine > 0.2) & (ti >= 0) & (tj >= 0)
                 & (ti <= horizon_s + 2) & (tj <= horizon_s + 2)
                 & (rel.norm(dim=-1) < 60))
    anchor = ((pi + ti[..., None] * vi) + (pj + tj[..., None] * vj)) / 2
    anchor = torch.where(candidate[..., None], anchor, torch.zeros_like(anchor))
    return {"anchor": anchor, "candidate": candidate}


def _distances(xy, p0, anchor):
    # xy [B,K,T,N,2], path [B,K,T+1,N,2], anchor [B,N,N,2].
    start = p0[:, None, None].expand(-1, xy.shape[1], 1, -1, -1)
    path = torch.cat([start, xy], dim=2)
    return ((path[:, :, :, :, None] - anchor[:, None, None])
            .square().sum(-1).add(1e-8).sqrt())


def soft_relations(xy, p0, geometry, config):
    """Differentiable geometric proxy for checking predicted joint modes."""
    d = _distances(xy, p0, geometry["anchor"])
    temperature = config.relation_temperature
    time = torch.arange(d.shape[2], device=d.device, dtype=d.dtype) * config.dt
    weights = torch.softmax(-d.square() / max(config.conflict_radius_m, 0.1), dim=2)
    arrival_i = (weights * time[None, None, :, None, None]).sum(2)
    arrival_j = arrival_i.transpose(-1, -2)
    pass_i = torch.sigmoid((config.conflict_radius_m - d.amin(2)) / temperature)
    both = pass_i * pass_i.transpose(-1, -2)
    lag = arrival_j - arrival_i
    first = torch.sigmoid((lag - config.arrival_margin_s) / temperature)
    second = torch.sigmoid((-lag - config.arrival_margin_s) / temperature)
    together = (1 - first - second).clamp_min(1e-6)
    result = torch.stack([1 - both, both * first, both * second, both * together], -1)
    return result / result.sum(-1, keepdim=True).clamp_min(1e-6)


@torch.no_grad()
def relation_targets(future, valid, p0, geometry, config):
    """Supervision only: no future-derived labels are model inputs."""
    d = _distances(future[:, None], p0, geometry["anchor"])[:, 0]
    observed = torch.cat([torch.ones_like(valid[:, :1]), valid], dim=1)
    d = d.masked_fill(~observed[:, :, :, None], 1e6)
    minimum, index = d.min(1)
    arrival = index.to(d.dtype) * config.dt
    both = (minimum <= config.conflict_radius_m)
    both = both & both.transpose(-1, -2)
    lag = arrival.transpose(-1, -2) - arrival
    label = torch.zeros_like(index)
    label = torch.where(both & (lag > config.arrival_margin_s), 1, label)
    label = torch.where(both & (lag < -config.arrival_margin_s), 2, label)
    label = torch.where(both & (lag.abs() <= config.arrival_margin_s), 3, label)
    # Missing future can never become a negative passage label.
    full = valid.all(dim=1)
    mask = geometry["candidate"] & full[:, :, None] & full[:, None, :]
    upper = torch.triu(torch.ones_like(mask, dtype=torch.bool), diagonal=1)
    return label, mask & upper


def consistency_feedback(relation_logits, xy, p0, geometry, config):
    induced = soft_relations(xy, p0, geometry, config)
    hypothesis = relation_logits.softmax(-1)
    discrepancy = 0.5 * (hypothesis - induced).abs().sum(-1)
    candidate = geometry["candidate"][:, None]
    discrepancy = discrepancy * candidate
    feedback = torch.exp(-config.feedback_strength * discrepancy)
    return induced, discrepancy, feedback
