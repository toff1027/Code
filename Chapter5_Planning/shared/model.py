"""Three trainable prototype modules. Intent labels describe observable motion."""
import itertools
import torch
from torch import nn
import torch.nn.functional as F


class IntentMemory(nn.Module):
    def __init__(self, hidden=64, classes=4):
        super().__init__()
        self.temporal = nn.GRU(8, hidden, batch_first=True)
        self.relations = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.intent_head = nn.Linear(hidden, classes)

    def forward(self, history):
        batch, actors, steps, features = history.shape
        _, hidden = self.temporal(history.reshape(batch * actors, steps, features))
        memory = hidden[0].reshape(batch, actors, -1)
        related, _ = self.relations(memory, memory, memory)
        memory = memory + related
        logits = self.intent_head(memory)
        return memory, logits, logits.softmax(-1)


class ConditionalFuture(nn.Module):
    def __init__(self, hidden=64, horizon=5, classes=4):
        super().__init__()
        self.horizon = horizon
        self.classes = classes
        self.plan_encoder = nn.Linear(horizon * 2, hidden)
        self.world_encoder = nn.Linear(horizon * 1024, hidden)
        self.intent_embedding = nn.Embedding(classes, hidden)
        self.interaction = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.decoder = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                     nn.Linear(hidden, horizon * 2))

    def forward(self, memory, probabilities, plan, world, current):
        batch, actors, hidden = memory.shape
        combinations = torch.tensor(list(itertools.product(range(self.classes), repeat=actors)),
                                    device=memory.device)
        modes = len(combinations)
        selected = probabilities[:, None].expand(-1, modes, -1, -1).gather(
            -1, combinations[None, :, :, None].expand(batch, -1, -1, 1)).squeeze(-1)
        weights = selected.prod(-1)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        context = self.plan_encoder(plan.flatten(1) / 20) + self.world_encoder(world.flatten(1))
        query = (memory[:, None] + context[:, None, None] +
                 self.intent_embedding(combinations)[None])
        query = query.reshape(batch * modes, actors, hidden)
        related, _ = self.interaction(query, query, query)
        residual = self.decoder(query + related).reshape(batch, modes, actors, self.horizon, 2)
        time = torch.arange(1, self.horizon + 1, device=memory.device) * .5
        nominal = current[:, :, None, :2] + current[:, :, None, 2:4] * time[None, None, :, None]
        prediction = nominal[:, None] + residual
        return prediction, weights, combinations


def weighted_tail_mean(costs, weights, fraction=.25):
    ordered, indices = costs.sort(dim=-1, descending=True)
    mass = weights.gather(-1, indices)
    before = mass.cumsum(-1) - mass
    tail_mass = torch.minimum(mass, (fraction - before).clamp_min(0))
    return (ordered * tail_mass).sum(-1) / fraction


class RiskSelector(nn.Module):
    def __init__(self):
        super().__init__()
        self.correction = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, future, weights, plan, actor_radii, ego_radius):
        # Conservative enclosing-circle geometry, not an exact OBB collision test.
        distance = torch.linalg.vector_norm(future - plan[:, None, None], dim=-1)
        clearance = distance - actor_radii[:, None, :, None] - ego_radius[:, None, None, None]
        minimum = clearance.flatten(2).amin(-1)
        soft_collision = torch.sigmoid(-clearance).flatten(2).mean(-1)
        displacement = torch.linalg.vector_norm(future[..., -1, :] - future[..., 0, :], dim=-1).mean(-1)
        features = torch.stack([minimum / 10, soft_collision, displacement / 20], -1)
        logits = -minimum / 2 + self.correction(features).squeeze(-1)
        branch_probability = logits.sigmoid()
        collision_probability = (weights * branch_probability).sum(-1)
        cost = 20 * branch_probability - plan[:, -1, 0:1] / 20
        expected = (weights * cost).sum(-1)
        tail = weighted_tail_mean(cost, weights)
        return dict(score=expected + tail, probability=collision_probability,
                    expected=expected, tail=tail, clearance=minimum)

    def select(self, scores, probabilities, fallback_index, threshold=.5):
        admissible = probabilities < threshold
        filtered = scores.masked_fill(~admissible, float('inf'))
        fallback = ~admissible.any(-1)
        selected = filtered.argmin(-1)
        selected = torch.where(fallback, torch.full_like(selected, fallback_index), selected)
        return selected, fallback


class ThreeModules(nn.Module):
    def __init__(self):
        super().__init__()
        self.intent = IntentMemory()
        self.future = ConditionalFuture()
        self.risk = RiskSelector()

    def forward(self, history, plan, world, current, radii, ego_radius):
        memory, logits, probabilities = self.intent(history)
        future, weights, combinations = self.future(memory, probabilities, plan, world, current)
        risk = self.risk(future, weights, plan, radii, ego_radius)
        return dict(logits=logits, intent=probabilities, future=future, weights=weights,
                    combinations=combinations, **risk)
