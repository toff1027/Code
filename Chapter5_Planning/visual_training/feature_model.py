"""Trainable feature adapters around the three-module state model."""
from torch import cat, nn

from state_model import TrainedJointModel


MODALITIES = {
    'state': (),
    'vision': ('vision',),
    'world': ('world_candidates',),
    'both': ('vision', 'world_candidates'),
}


class TemporalAdapter(nn.Module):
    def __init__(self, width, output, bottleneck=16):
        super().__init__()
        self.encode = nn.Sequential(nn.LayerNorm(width, elementwise_affine=False),
                                    nn.Linear(width, bottleneck), nn.GELU())
        self.fuse = nn.Linear(2 * bottleneck, output)
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)

    def forward(self, sequence):
        tokens = self.encode(sequence)
        trend = tokens[..., -1, :] - tokens[..., 0, :]
        return .25 * self.fuse(cat((tokens.mean(dim=-2), trend), dim=-1)).tanh()


class VisualJointModel(TrainedJointModel):
    def __init__(self, modality, width=896, d=64):
        super().__init__(d=d)
        if modality not in MODALITIES:
            raise ValueError(f'Unknown input modality {modality}')
        self.modality = modality
        self.feature_keys = MODALITIES[modality]
        self.vision = TemporalAdapter(width, d) if 'vision' in self.feature_keys else None
        self.world = TemporalAdapter(width, d) if 'world_candidates' in self.feature_keys else None

    def forward(self, history, context, anchors, boxes, ego_box, *, vision=None, world_candidates=None):
        scene = self.vision(vision) if self.vision is not None else None
        candidate = self.world(world_candidates) if self.world is not None else None
        return super().forward(history, context, anchors, boxes, ego_box,
                               scene_context=scene, candidate_context=candidate)
