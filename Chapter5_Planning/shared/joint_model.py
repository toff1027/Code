"""CPU prototype of the three jointly trainable blocks; inputs are already encoded."""
import math

import torch
from torch import nn
import torch.nn.functional as F


class EventIntent(nn.Module):
    """Soft event slots over each actor's history plus shared observed context."""
    def __init__(self, d, modes, slots=4):
        super().__init__()
        self.history = nn.Linear(6, d)
        self.time = nn.Linear(1, d)
        self.slots = nn.Parameter(torch.randn(slots, d) / math.sqrt(d))
        self.pool = nn.MultiheadAttention(d, 4, batch_first=True)
        self.intent = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, modes))
        self.quality = nn.Linear(d, 1)
        self.prior = nn.Parameter(torch.zeros(modes))

    def forward(self, history, context):
        b, n, h, _ = history.shape
        t = torch.linspace(-1, 0, h, device=history.device, dtype=history.dtype)
        memory = self.history(history) + self.time(t[:, None])[None, None]
        query = self.slots[None, None] + context[:, None, None, :]
        query = query.expand(b, n, -1, -1).flatten(0, 1)
        events, _ = self.pool(query, memory.flatten(0, 1), memory.flatten(0, 1), need_weights=False)
        actor = events.mean(1).reshape(b, n, -1)
        confidence = self.quality(actor).sigmoid()
        p = confidence * self.intent(actor).softmax(-1) + (1 - confidence) * self.prior.softmax(-1)
        return actor, p


class ActionResponse(nn.Module):
    """Common motion and candidate-specific response in ego coordinates."""
    def __init__(self, d, horizon, modes):
        super().__init__()
        self.horizon = horizon
        self.modes = modes
        self.plan = nn.Sequential(nn.Linear(2 * horizon, d), nn.GELU(), nn.Linear(d, d))
        self.propose = nn.Linear(d, 2 * horizon)
        self.common = nn.Linear(d, modes * horizon * 2)
        self.response = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, modes * horizon * 2))

    def forward(self, actor, context, history, anchors, refine=False, *, plan_context=None):
        b, k, t, _ = anchors.shape
        n = actor.shape[1]
        code = self.plan(anchors.flatten(-2) / 10) + context[:, None]
        plans = anchors
        if refine:
            residual = self.propose(code).reshape_as(anchors).tanh()
            plans = anchors + 0.5 * residual
            code = self.plan(plans.flatten(-2) / 10) + context[:, None]
        if plan_context is not None:
            code = code + plan_context
        expand_actor = actor[:, None].expand(-1, k, -1, -1)
        expand_plan = code[:, :, None].expand(-1, -1, n, -1)
        delta = self.response(torch.cat([expand_actor, expand_plan], -1)).reshape(b, k, n, self.modes, t, 2)
        delta = delta - delta[:, :1]
        common = self.common(actor).reshape(b, n, self.modes, t, 2)
        steps = torch.arange(1, t + 1, device=history.device, dtype=history.dtype) * 0.5
        last = history[:, :, -1]
        nominal = last[..., None, :2] + steps[None, None, :, None] * last[..., None, 2:4]
        future = nominal[:, None, :, None] + common[:, None] + delta
        return plans, future


class RiskPlanning(nn.Module):
    """Smooth clearance and learned calibration followed by soft trajectory selection."""
    def __init__(self, d):
        super().__init__()
        self.calibrate = nn.Sequential(nn.Linear(d + 2, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, context, plans, future, intent, radii):
        sep = future - plans[:, :, None, None]
        # The small prototype approximates vehicle footprints with discs.
        gap = (sep.square().sum(-1) + 1e-6).sqrt() - radii[:, None, :, None, None]
        occupied = torch.sigmoid(-gap / 0.4)
        point_risk = (occupied * intent[:, None, :, :, None]).sum(dim=3)
        near = point_risk[..., :2].amax(dim=(2, 3))
        all_steps = point_risk.amax(dim=(2, 3))
        feature = torch.stack([near, all_steps], dim=-1)
        ctx = context[:, None].expand(-1, plans.shape[1], -1)
        raw = torch.logit(all_steps.clamp(1e-5, 1 - 1e-5))
        risk = raw + self.calibrate(torch.cat([ctx, feature], -1)).squeeze(-1)
        progress = plans[:, :, -1, 0] / 20
        cost = torch.sigmoid(risk) + 0.5 * near - 0.2 * progress
        return risk, -cost


class JointDrivingModel(nn.Module):
    def __init__(self, d=64, horizon=5, modes=2):
        super().__init__()
        self.intent = EventIntent(d, modes)
        self.response = ActionResponse(d, horizon, modes)
        self.planning = RiskPlanning(d)

    def forward(self, history, context, anchors, radii, *, refine=False):
        actor, p = self.intent(history, context)
        plans, future = self.response(actor, context, history, anchors, refine=refine)
        risk, scores = self.planning(context, plans, future, p, radii)
        return dict(intent=p, future=future, plans=plans, risk_logits=risk, scores=scores)


def main():
    torch.manual_seed(12)
    torch.set_num_threads(1)
    model = JointDrivingModel()
    history = torch.randn(2, 2, 8, 6)
    history[..., 0] += 4
    history[..., 1] += 2
    context = torch.randn(2, 64)
    speeds = torch.tensor([4.0, 2.4, 1.2])
    t = torch.arange(1, 6) * 0.5
    x = (speeds[:, None] * t[None]).expand(2, -1, -1)
    anchors = torch.stack([x, torch.zeros_like(x)], -1)
    radii = torch.full((2, 2), 2.4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    out = model(history, context, anchors, radii, refine=True)
    # Backpropagate only the planning objective to verify the complete chain.
    loss = F.cross_entropy(out['scores'], torch.tensor([1, 2]))
    loss.backward()
    norms = {}
    for n in ('intent', 'response', 'planning'):
        params = list(getattr(model, n).parameters())
        norms[n] = math.sqrt(sum(float(p.grad.square().sum()) for p in params if p.grad is not None))
        assert math.isfinite(norms[n]) and norms[n] > 0
    assert model.response.propose.weight.grad.norm().item() > 0
    opt.step()
    with torch.no_grad():
        after = F.cross_entropy(model(history, context, anchors, radii, refine=True)['scores'],
                                torch.tensor([1, 2]))
    assert after.item() < loss.item()
    print('Planning gradients:', norms)
    print(f'One optimizer step on synthetic inputs: {loss.item():.6f} -> {after.item():.6f}')


if __name__ == '__main__':
    main()
