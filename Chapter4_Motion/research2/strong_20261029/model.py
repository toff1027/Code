"""Six coherent scene worlds over pretrained map-aware trajectory proposals."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from research2.full_pipeline.config import ModelConfig
from research2.full_pipeline.model import ConditionalRouter, pair_geometry, mlp
from research2.full_pipeline.relations import conflict_anchors, consistency_feedback, relation_targets, SWAP_RELATION


class WorldBlock(nn.Module):
    def __init__(self, d, heads=8):
        super().__init__()
        self.social = nn.MultiheadAttention(d, heads, batch_first=True, dropout=.1)
        self.modes = nn.MultiheadAttention(d, heads, batch_first=True, dropout=.1)
        self.ff = nn.Sequential(nn.Linear(d, d * 4), nn.GELU(), nn.Dropout(.1), nn.Linear(d * 4, d))
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(3)])

    def forward(self, x, mask, attention=True):
        b, k, n, d = x.shape
        if not attention:
            # Retain the token-wise FFN; remove both social and mode exchange.
            return (x + self.ff(self.norms[2](x))) * mask[:, None, :, None]
        flat = x.reshape(b * k, n, d)
        padded = (~mask[:, None].expand(-1, k, -1)).reshape(b * k, n)
        y = self.norms[0](flat)
        flat = flat + self.social(y, y, y, key_padding_mask=padded, need_weights=False)[0]
        x = flat.reshape(b, k, n, d).permute(0, 2, 1, 3).reshape(b * n, k, d)
        y = self.norms[1](x)
        x = x + self.modes(y, y, y, need_weights=False)[0]
        x = x + self.ff(self.norms[2](x))
        return x.reshape(b, n, k, d).permute(0, 2, 1, 3) * mask[:, None, :, None]


class JointRefiner(nn.Module):
    def __init__(self, hidden=256, layers=6, ablation='full'):
        super().__init__()
        if ablation not in ('full', 'no_intent_router', 'no_joint_attention', 'no_consistency_feedback'):
            raise ValueError(ablation)
        self.ablation = ablation
        self.hidden, self.layers = hidden, layers
        self.config = ModelConfig(hidden=hidden, modes=6, steps=60, dt=.1)
        self.history = nn.GRU(10, hidden, num_layers=2, dropout=.1, batch_first=True)
        self.map_encoder = mlp(7, hidden, hidden)
        self.proposal_encoder = mlp(25, hidden, hidden)
        self.proposal_key = nn.Linear(hidden, hidden)
        self.query = nn.Linear(hidden, hidden)
        self.intent = mlp(hidden, hidden, 6)
        self.quality = mlp(hidden + 7, hidden, 1)
        self.position = mlp(4, hidden, hidden)
        self.world_query = nn.Parameter(torch.empty(6, hidden))
        nn.init.orthogonal_(self.world_query)
        self.router = ConditionalRouter(hidden, 6)
        self.blocks = nn.ModuleList([WorldBlock(hidden) for _ in range(layers)])
        self.relation = mlp(hidden * 2 + 6, hidden, 4)
        self.refine = mlp(hidden, hidden, 12 * 2)
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)
        self.score = mlp(hidden, hidden, 1)
        self.register_buffer('mode_prior', torch.eye(6) * 4)

    def decode(self, x, proposal_feature, b):
        logits = torch.einsum('bknd,bnmd->bknm', self.query(x), self.proposal_key(proposal_feature)) / math.sqrt(self.hidden)
        logits = logits + b['base_logits'].log_softmax(-1)[:, None] + self.mode_prior[None, :, None]
        soft = logits.softmax(-1)
        hard = F.one_hot(soft.argmax(-1), 6).to(soft.dtype)
        choose = hard + soft - soft.detach()
        base = torch.einsum('bknm,bnmtc->bkntc', choose, b['base'])
        knots = self.refine(x).reshape(*x.shape[:3], 12, 2)
        delta = F.interpolate(knots.reshape(-1, 12, 2).transpose(1, 2), size=60,
                              mode='linear', align_corners=True).transpose(1, 2).reshape(*x.shape[:3], 60, 2)
        ramp = torch.linspace(1 / 60, 1, 60, device=x.device)
        delta = delta.tanh() * 5 * ramp[None, None, None, :, None]
        return (base + delta).permute(0, 1, 3, 2, 4), delta, logits

    def forward(self, b):
        # This function deliberately never reads future, valid, label, or category.
        hist, agents = b['hist'], b['agents']
        batch, n = hist.shape[:2]
        _, state = self.history(hist.reshape(batch * n, 50, 10))
        history = state[-1].reshape(batch, n, self.hidden)
        road = self.map_encoder(b['road']) * b['road_valid'][..., None]
        road = road.sum(2) / b['road_valid'].sum(2).clamp_min(1)[..., None]
        history = (history + road + self.position(torch.cat([b['p0'] / 50, b['v0'] / 10], -1))) * agents[..., None]
        intent_logits = self.intent(history)
        intent = intent_logits.softmax(-1)
        entropy = -(intent * intent.clamp_min(1e-8).log()).sum(-1, keepdim=True)
        quality_logits = self.quality(torch.cat([history, intent.detach(), entropy.detach()], -1)).squeeze(-1)
        quality = quality_logits.sigmoid() * agents
        relative = (b['base'][:, :, :, 4::5] - b['p0'][:, :, None, None]) / 50
        features = torch.cat([relative.flatten(-2), b['base_logits'].softmax(-1)[..., None]], -1)
        pf = self.proposal_encoder(features)
        query = history[:, None] + pf.permute(0, 2, 1, 3) + self.world_query[None, :, None]
        geometry = conflict_anchors(b['p0'], b['v0'], agents, 6.)
        pair = pair_geometry(b['p0'], b['v0'])
        feedback = torch.ones(batch, 6, n, n, device=hist.device)
        x, routes, edges = self.route(query, history, intent, quality, agents, pair, feedback)
        for block in self.blocks:
            x = block(x, agents, attention=self.ablation != 'no_joint_attention')
        pi = x[:, :, :, None].expand(-1, -1, -1, n, -1)
        pj = x[:, :, None].expand(-1, -1, n, -1, -1)
        rel = self.relation(torch.cat([pi, pj, pair[:, None].expand(-1, 6, -1, -1, -1)], -1))
        rel = .5 * (rel + rel.transpose(2, 3)[..., SWAP_RELATION])
        xy, delta, selection = self.decode(x, pf, b)
        _, before, feedback = consistency_feedback(rel, xy, b['p0'], geometry, self.config)
        if self.ablation == 'no_consistency_feedback':
            feedback = torch.ones_like(feedback)
        x, routes, edges = self.route(x, history, intent, quality, agents, pair, feedback.detach())
        x = self.blocks[-1](x, agents, attention=self.ablation != 'no_joint_attention')
        xy, delta, selection = self.decode(x, pf, b)
        _, after, _ = consistency_feedback(rel, xy, b['p0'], geometry, self.config)
        pooled = (x * agents[:, None, :, None]).sum(2) / agents.sum(1).clamp_min(1)[:, None, None]
        score = self.score(pooled).squeeze(-1)
        return {'xy': xy, 'score': score, 'intent_logits': intent_logits,
                'quality_logits': quality_logits, 'relation_logits': rel, 'geometry': geometry,
                'before': before, 'after': after, 'delta': delta,
                'routes': routes, 'edges': edges, 'selection': selection}

    def route(self, query, history, intent, quality, agents, pair, feedback):
        if self.ablation == 'no_intent_router':
            b, k, n, _ = query.shape
            routes = query.new_zeros(b, k, n, 3)
            routes[..., 2] = 1
            return query * agents[:, None, :, None], routes, query.new_zeros(b, k, n, n)
        return self.router(query, history, intent, quality, agents, pair, feedback)

    def loss(self, b, out):
        valid = b['valid'].transpose(1, 2) & b['agents'][:, None]
        target = b['future'].transpose(1, 2)
        error = (out['xy'] - target[:, None]).norm(dim=-1)
        ade = (error * valid[:, None]).sum((2, 3)) / valid.sum((1, 2)).clamp_min(1)[:, None]
        endpoint = valid[:, -1]
        fde = (error[:, :, -1] * endpoint[:, None]).sum(-1) / endpoint.sum(-1).clamp_min(1)[:, None]
        winner = fde.detach().argmin(-1)
        rows = torch.arange(len(winner), device=winner.device)
        selected = out['xy'][rows, winner]
        reg = F.smooth_l1_loss(selected, target, reduction='none').sum(-1)
        trajectory = (reg * valid).sum() / valid.sum().clamp_min(1)
        end_loss = fde[rows, winner].mean()
        # Soft costs supervise ranking of ALL six scene worlds, not separate actor winners.
        cost_target = (-(fde.detach() + ade.detach()) / 1.).softmax(-1)
        score = -(cost_target * out['score'].log_softmax(-1)).sum(-1).mean()
        known = b['agents'] & (b['label'] >= 0)
        intent = (F.cross_entropy(out['intent_logits'].transpose(1, 2), b['label'].clamp_min(0), reduction='none') * known).sum() / known.sum().clamp_min(1)
        correct = (out['intent_logits'].detach().argmax(-1) == b['label']).float()
        quality = (F.binary_cross_entropy_with_logits(out['quality_logits'], correct, reduction='none') * known).sum() / known.sum().clamp_min(1)
        label, mask = relation_targets(target, valid, b['p0'], out['geometry'], self.config)
        relation = (F.cross_entropy(out['relation_logits'][rows, winner].permute(0, 3, 1, 2), label, reduction='none') * mask).sum() / mask.sum().clamp_min(1)
        pair = torch.triu(out['geometry']['candidate'], 1)[:, None]
        consistency = (out['after'] * pair).sum() / (pair.sum() * 6).clamp_min(1)
        drift = (out['delta'].square().sum(-1) * b['agents'][:, None, :, None]).sum() / (b['agents'].sum() * 6 * 60).clamp_min(1)
        smooth = (out['delta'][..., 2:, :] - 2 * out['delta'][..., 1:-1, :] + out['delta'][..., :-2, :]).square().mean()
        parts = dict(trajectory=trajectory, endpoint=end_loss, score=score, intent=intent,
                     quality=quality, relation=relation, consistency=consistency, drift=drift, smooth=smooth)
        intent_weight = 0 if self.ablation == 'no_intent_router' else .1
        consistency_weight = 0 if self.ablation == 'no_consistency_feedback' else .02
        loss = trajectory + .5 * end_loss + .5 * score + intent_weight * (intent + quality) + .1 * relation + consistency_weight * consistency + .01 * drift + .1 * smooth
        return loss, parts
