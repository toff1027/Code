"""Serializable model and training settings for the complete pipeline."""
from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    hidden: int = 64
    modes: int = 6
    steps: int = 12
    dt: float = 0.5
    intent_classes: int = 6
    residual_bound_m: float = 1.0
    feedback_rounds: int = 1
    feedback_strength: float = 2.0
    conflict_radius_m: float = 2.0
    arrival_margin_s: float = 0.5
    relation_temperature: float = 0.5
    max_interaction_distance_m: float = 50.0

    def __post_init__(self):
        if self.hidden < 8 or self.hidden % 4:
            raise ValueError("hidden must be >=8 and divisible by 4")
        if self.modes < 2 or self.steps < 2 or self.dt <= 0:
            raise ValueError("invalid mode count or prediction horizon")
        if self.intent_classes != 6:
            raise ValueError("v1 requires the frozen six-class intent schema")
        if self.feedback_rounds < 0 or self.feedback_strength < 0:
            raise ValueError("invalid feedback configuration")
        if min(self.residual_bound_m, self.conflict_radius_m,
               self.relation_temperature, self.max_interaction_distance_m) <= 0:
            raise ValueError("scales must be positive")

    def to_dict(self):
        return asdict(self)


@dataclass
class LossConfig:
    token: float = 1.0
    trajectory: float = 0.2
    score: float = 0.2
    quality: float = 0.2
    relation: float = 0.2
    consistency: float = 0.05
    residual: float = 0.002
    mode_diversity: float = 0.005

    def to_dict(self):
        return asdict(self)
