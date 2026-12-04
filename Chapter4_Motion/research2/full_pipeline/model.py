"""Intent-conditioned joint modes, directed reliability gates and geometric feedback.

The implementation borrows mechanisms, not weights, from the cited papers.
Inference only accesses observed fields. Future labels are explicit, separate
arguments to supervised decoding and never required by predict().
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from research2.model import to_local, to_scene
from .config import ModelConfig, LossConfig
from .relations import (SWAP_RELATION, conflict_anchors, relation_targets,
                        consistency_feedback)


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))


def masked_softmax(logits, mask, dim=-1):
    # An entirely absent neighborhood must yield zeros, not NaNs or uniform padding.
    weights = logits.masked_fill(~mask, -1e4).softmax(dim) * mask
    return weights / weights.sum(dim, keepdim=True).clamp_min(1e-8)


def pair_geometry(p, v):
    """[B,...,N,2] -> [B,...,receiver,sender,6]."""
    dp, dv = p.unsqueeze(-3) - p.unsqueeze(-2), v.unsqueeze(-3) - v.unsqueeze(-2)
    dist = dp.norm(dim=-1, keepdim=True)
    closing = -(dp * dv).sum(-1, keepdim=True) / dist.clamp_min(0.1)
    return torch.cat([dp / 20, dv / 10, dist / 20, closing / 10], -1)


class ConditionalRouter(nn.Module):
    def __init__(self, hidden, classes):
        super().__init__()
        self.hidden = hidden
        self.intent_embeddings = nn.Parameter(torch.randn(classes, hidden) * 0.02)
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.relative_bias = mlp(6, hidden // 2, 1)
        self.edge_gate = mlp(2 * hidden + 6, hidden, 1)
        self.micro_neighbor = nn.Linear(2 * hidden, hidden)
        self.micro_intent = nn.Linear(2 * hidden, hidden)
        self.route = mlp(3 * hidden, hidden, 3)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, query, history, intent, quality, agents, geometry, feedback):
        b, k, n, d = query.shape
        historical = history[:, None].expand(-1, k, -1, -1)
        pair = agents[:, None, :, None] & agents[:, None, None, :]
        pair = pair & ~torch.eye(n, dtype=torch.bool, device=query.device)[None, None]
        relative = geometry[:, None].expand(-1, k, -1, -1, -1)
        score = torch.einsum('bkid,bkjd->bkij', self.query(query), self.key(historical)) / math.sqrt(d)
        score = score + self.relative_bias(relative).squeeze(-1)
        attention = masked_softmax(score, pair)
        neighbor = torch.einsum('bkij,bkjd->bkid', attention, self.value(historical))

        # One token per intent category, with the upstream probability as a prior.
        prior = intent.clamp_min(1e-6).log()[:, None]
        category_logits = torch.einsum('bknd,cd->bknc', self.query(query), self.intent_embeddings) / math.sqrt(d)
        intent_token = (category_logits + prior).softmax(-1) @ self.intent_embeddings
        receiver = query[:, :, :, None].expand(-1, -1, -1, n, -1)
        sender = historical[:, :, None].expand(-1, -1, n, -1, -1)
        edge = torch.sigmoid(self.edge_gate(torch.cat([receiver, sender, relative], -1)).squeeze(-1))
        # Quality belongs to the SENDER: a bad upstream condition should not spread.
        strength = edge * quality[:, None, None, :] * feedback * pair
        propagated = torch.einsum('bkij,bkjd->bkid', attention * strength, intent_token)
        conditional = intent_token * quality[:, None, :, None] + propagated

        a = torch.sigmoid(self.micro_neighbor(torch.cat([query, neighbor], -1))) * neighbor
        c = torch.sigmoid(self.micro_intent(torch.cat([query, conditional], -1))) * conditional
        route_logits = self.route(torch.cat([query, neighbor, conditional], -1))
        available = torch.stack([pair.any(-1).expand(-1, k, -1),
                                 (quality[:, None] > 0).expand(-1, k, -1) | (strength.sum(-1) > 0),
                                 torch.ones((b, k, n), dtype=torch.bool, device=query.device)], -1)
        routes = masked_softmax(route_logits, available)
        fused = self.norm(query + routes[..., 0:1] * a + routes[..., 1:2] * c)
        return fused * agents[:, None, :, None], routes, strength


class FullWorldModel(nn.Module):
    def __init__(self, codebook, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        c, d = self.config, self.config.hidden
        if codebook.ndim != 2 or codebook.shape[-1] != 2 or len(codebook) < 2:
            raise ValueError('codebook must have shape [V,2]')
        self.register_buffer('codebook', codebook.float().clone())
        self.encoder = nn.GRU(9, d, batch_first=True)
        self.position = nn.Linear(4, d)
        self.quality_head = mlp(d + c.intent_classes + 3, d, 1)
        self.mode_queries = nn.Parameter(torch.empty(c.modes, d))
        nn.init.orthogonal_(self.mode_queries)
        self.router = ConditionalRouter(d, c.intent_classes)
        self.mode_attention = nn.MultiheadAttention(d, 4, batch_first=True)
        self.mode_norm = nn.LayerNorm(d)
        self.relation_head = mlp(2 * d + 6, d, 4)
        self.mode_score = mlp(d, d, 1)
        self.dynamic_q = nn.Linear(d, d)
        self.dynamic_k = nn.Linear(d, d)
        self.dynamic_v = nn.Linear(d, d)
        self.dynamic_geometry = mlp(6, d // 2, 1)
        self.token_embedding = nn.Embedding(len(codebook) + 1, 16)
        self.decoder = nn.GRUCell(2 * d + 20, d)
        self.token_head = nn.Linear(d, len(codebook))
        self.residual_head = nn.Linear(d, 2)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def encode(self, b, quality_override=None):
        hist, agents = b['hist'], b['agents']
        batch, n, t, _ = hist.shape
        _, hidden = self.encoder(hist.reshape(batch * n, t, 9))
        history = hidden[0].reshape(batch, n, -1) * agents[..., None]
        raw = b['intent'].clamp_min(0)
        available = raw.sum(-1) > 1e-8
        intent = raw / raw.sum(-1, keepdim=True).clamp_min(1e-8)
        intent = torch.where(available[..., None], intent, torch.ones_like(intent) / self.config.intent_classes)
        top = intent.topk(2, dim=-1).values
        entropy = -(intent * intent.clamp_min(1e-8).log()).sum(-1) / math.log(self.config.intent_classes)
        features = torch.cat([history, intent, entropy[..., None], top[..., :1],
                              (top[..., 0] - top[..., 1])[..., None]], -1)
        quality_logits = self.quality_head(features).squeeze(-1)
        quality = quality_logits.sigmoid()
        if quality_override is not None:
            quality = torch.broadcast_to(quality_override, quality.shape).clamp(0, 1)
        quality = quality * available * agents
        base = history + self.position(torch.cat([b['p0'] / 20, b['v0'] / 10], -1))
        query = base[:, None] + self.mode_queries[None, :, None]
        return history, query, intent, quality_logits, quality

    def coordinate_modes(self, query, agents):
        batch, k, n, d = query.shape
        x = query.permute(0, 2, 1, 3).reshape(batch * n, k, d)
        update, _ = self.mode_attention(x, x, x, need_weights=False)
        x = self.mode_norm(x + update).reshape(batch, n, k, d).permute(0, 2, 1, 3)
        return x * agents[:, None, :, None]

    def relation_hypotheses(self, modes, geometry):
        n = modes.shape[2]
        i = modes[:, :, :, None].expand(-1, -1, -1, n, -1)
        j = modes[:, :, None].expand(-1, -1, n, -1, -1)
        g = geometry[:, None].expand(*i.shape[:-1], 6)
        logits = self.relation_head(torch.cat([i, j, g], -1))
        # Swapping receiver/sender swaps precedence; all other classes are symmetric.
        return 0.5 * (logits + logits.transpose(2, 3)[..., SWAP_RELATION])

    def dynamic_context(self, hidden, p, v, agents):
        n, d = hidden.shape[-2:]
        features = hidden + self.position(torch.cat([p / 20, v / 10], -1))
        score = torch.einsum('bid,bjd->bij', self.dynamic_q(features), self.dynamic_k(features)) / math.sqrt(d)
        score = score + self.dynamic_geometry(pair_geometry(p, v)).squeeze(-1)
        pair = agents[:, :, None] & agents[:, None, :]
        pair = pair & ~torch.eye(n, dtype=torch.bool, device=p.device)[None]
        pair = pair & ((p[:, :, None] - p[:, None]).norm(dim=-1) < self.config.max_interaction_distance_m)
        return torch.einsum('bij,bjd->bid', masked_softmax(score, pair), self.dynamic_v(features))

    def decode(self, b, modes, stage='free', teacher_future=None, teacher_valid=None, catk=5):
        if stage not in {'free', 'bc', 'catk'}:
            raise ValueError('stage must be free, bc or catk')
        supervised = stage != 'free'
        if supervised and (teacher_future is None or teacher_valid is None):
            raise ValueError('supervised decoding requires explicit targets')
        batch, k, n, d = modes.shape
        c = self.config
        h0 = modes.reshape(batch * k, n, d)
        hidden = h0
        p, v = (b[key].repeat_interleave(k, 0) for key in ['p0', 'v0'])
        angle = b['angle'].repeat_interleave(k, 0)
        agents = b['agents'].repeat_interleave(k, 0)
        prev = torch.full(agents.shape, len(self.codebook), device=p.device, dtype=torch.long)
        xyz, logits_list, label_list, residuals = [], [], [], []
        for t in range(c.steps):
            context = self.dynamic_context(hidden, p, v, agents)
            inp = torch.cat([h0, context, p / 20, v / 10, self.token_embedding(prev)], -1)
            hidden = self.decoder(inp.reshape(-1, inp.shape[-1]), hidden.reshape(-1, d)).reshape(-1, n, d)
            logits = self.token_head(hidden)
            residual = torch.tanh(self.residual_head(hidden)) * c.residual_bound_m
            probability = logits.softmax(-1)
            if supervised:
                future_t = teacher_future[:, t].repeat_interleave(k, 0)
                valid_t = teacher_valid[:, t].repeat_interleave(k, 0) & agents
                local_target = to_local(future_t - p, angle)
                distance = (local_target[..., None, :] - residual.detach()[..., None, :]
                            - self.codebook).square().sum(-1)
                target = distance.argmin(-1)
            if stage == 'catk':
                top = logits.detach().topk(min(catk, len(self.codebook)), -1).indices
                closest = distance.detach().gather(-1, top).argmin(-1, keepdim=True)
                selected = top.gather(-1, closest).squeeze(-1)
            else:
                selected = probability.argmax(-1)
            hard = F.one_hot(selected, len(self.codebook)).to(probability.dtype)
            # Forward uses a real codeword, backward retains a soft surrogate.
            code = (hard + probability - probability.detach()) @ self.codebook
            displacement = to_scene(code + residual, angle) * agents[..., None]
            predicted = p + displacement
            xyz.append(predicted.reshape(batch, k, n, 2))
            logits_list.append(logits.reshape(batch, k, n, -1))
            residuals.append(residual.reshape(batch, k, n, 2))
            if supervised:
                label_list.append(target.reshape(batch, k, n))
            if stage == 'bc':
                next_p = torch.where(valid_t[..., None], future_t, p)
                prev = torch.where(valid_t, target, prev)
            else:
                next_p = predicted.detach() if supervised else predicted
                prev = selected
            v, p = (next_p - p.detach()) / c.dt, next_p
        result = {'xy': torch.stack(xyz, 2), 'token_logits': torch.stack(logits_list, 2),
                  'residual': torch.stack(residuals, 2)}
        if supervised:
            result['token_target'] = torch.stack(label_list, 2)
        return result

    def forward(self, b, stage='free', teacher_future=None, teacher_valid=None,
                catk=5, quality_override=None):
        c = self.config
        history, base, intent, quality_logits, quality = self.encode(b, quality_override)
        geometry = conflict_anchors(b['p0'], b['v0'], b['agents'], c.steps * c.dt)
        pair_features = pair_geometry(b['p0'], b['v0'])
        feedback = torch.ones((*base.shape[:3], base.shape[2]), device=base.device)
        modes, routes, edges = self.router(base, history, intent, quality, b['agents'], pair_features, feedback)
        modes = self.coordinate_modes(modes, b['agents'])
        relation_logits = self.relation_hypotheses(modes, pair_features)
        decoded = self.decode(b, modes, stage, teacher_future, teacher_valid, catk)
        induced, discrepancy, feedback = consistency_feedback(relation_logits, decoded['xy'], b['p0'], geometry, c)
        coarse_xy, coarse_discrepancy = decoded['xy'], discrepancy
        # Fixed relation hypotheses across feedback passes avoid moving the goalposts.
        for _ in range(c.feedback_rounds):
            applied_feedback = feedback.detach()
            modes, routes, edges = self.router(base, history, intent, quality, b['agents'], pair_features, applied_feedback)
            modes = self.coordinate_modes(modes, b['agents'])
            decoded = self.decode(b, modes, stage, teacher_future, teacher_valid, catk)
            induced, discrepancy, feedback = consistency_feedback(relation_logits, decoded['xy'], b['p0'], geometry, c)
        pooled = (modes * b['agents'][:, None, :, None]).sum(2) / b['agents'].sum(-1).clamp_min(1)[:, None, None]
        return decoded | {'score_logits': self.mode_score(pooled).squeeze(-1),
                          'quality_logits': quality_logits, 'quality': quality,
                          'route_weights': routes, 'edge_strength': edges,
                          'relation_logits': relation_logits, 'geometry': geometry,
                          'induced_relation': induced, 'discrepancy': discrepancy,
                          'feedback': feedback, 'coarse_xy': coarse_xy,
                          'coarse_discrepancy': coarse_discrepancy, 'mode_features': modes}

    @torch.no_grad()
    def predict(self, b):
        return self.forward(b, stage='free')

    def loss(self, b, output, weights=None):
        w, c = weights or LossConfig(), self.config
        valid = b['valid'] & b['agents'][:, None]
        error = (output['xy'] - b['future'][:, None]).norm(dim=-1)
        ade = (error * valid[:, None]).sum((2, 3)) / valid.sum((1, 2)).clamp_min(1)[:, None]
        winner = ade.detach().argmin(-1)  # A SINGLE winning world per scene.
        rows = torch.arange(len(winner), device=winner.device)
        logits = output['token_logits'][rows, winner]
        labels = output['token_target'][rows, winner]
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction='none').reshape_as(valid)
        token = (ce * valid).sum() / valid.sum().clamp_min(1)
        chosen = output['xy'][rows, winner]
        point_loss = F.smooth_l1_loss(chosen, b['future'], reduction='none').sum(-1)
        trajectory = (point_loss * valid).sum() / valid.sum().clamp_min(1)
        score = F.cross_entropy(output['score_logits'], winner)
        known = (b['label'] >= 0) & b['agents']
        quality_target = ((b['intent'].argmax(-1) == b['label']) & (b['intent'].sum(-1) > 0)).float()
        quality = (F.binary_cross_entropy_with_logits(output['quality_logits'], quality_target, reduction='none') * known).sum() / known.sum().clamp_min(1)
        target, relation_mask = relation_targets(b['future'], valid, b['p0'], output['geometry'], c)
        relation_ce = F.cross_entropy(output['relation_logits'][rows, winner].reshape(-1, 4), target.reshape(-1), reduction='none').reshape_as(target)
        relation = (relation_ce * relation_mask).sum() / relation_mask.sum().clamp_min(1)
        pair_mask = torch.triu(output['geometry']['candidate'], diagonal=1)[:, None]
        consistency = (output['discrepancy'] * pair_mask).sum() / (pair_mask.sum() * c.modes).clamp_min(1)
        residual = (output['residual'].square().sum(-1) * valid[:, None]).sum() / (valid.sum() * c.modes).clamp_min(1)
        feature = F.normalize(output['mode_features'], dim=-1)
        similarity = torch.einsum('bknd,blnd->bnkl', feature, feature)
        mode_mask = torch.triu(torch.ones(c.modes, c.modes, dtype=torch.bool, device=chosen.device), diagonal=1)
        diversity_mask = b['agents'][..., None, None] & mode_mask[None, None]
        diversity = (F.relu(similarity - 0.8).square() * diversity_mask).sum() / diversity_mask.sum().clamp_min(1)
        parts = {'token': token, 'trajectory': trajectory, 'score': score, 'quality': quality,
                 'relation': relation, 'consistency': consistency, 'residual': residual,
                 'mode_diversity': diversity}
        total = sum(getattr(w, name) * value for name, value in parts.items())
        return total, parts | {'winner_mode_mean': winner.float().mean()}
