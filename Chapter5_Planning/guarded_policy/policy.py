"""Shared longitudinal constraints and one-at-a-time replacements for learned ranking."""
import numpy as np
import torch

from dataset import observed_features, ACTIONS
from evaluate import tensor
from prediction import predict
from rules import TimeToCollision

ARMS = ('longitudinal', 'guarded_rule', 'full', 'fixed_intent', 'shared_forecast', 'geometry_only')


class Policy:
    def __init__(self, arm, heading, model, risk, constraints):
        self.arm = arm
        self.model = model
        self.risk = risk
        self.constraints = constraints
        self.longitudinal = TimeToCollision('longitudinal_25', heading)
        self.twod = TimeToCollision('ttc_25', heading)

    @torch.inference_mode()
    def __call__(self, history, candidates):
        longitudinal = self.longitudinal(history, candidates)
        if self.arm == 'longitudinal':
            return longitudinal
        ttc = longitudinal['ttc_s']
        heading = longitudinal['lane_heading_rad']
        bound = 0
        if self.arm != 'diagnostic':
            if ttc is not None and ttc <= self.constraints['only_brake_s']:
                bound = 2
            elif ttc is not None and ttc <= self.constraints['at_least_slower_s']:
                bound = 1
        result = dict(longitudinal_ttc_s=ttc, lane_heading_rad=heading, allowed=list(ACTIONS[bound:]))
        if self.arm == 'guarded_rule':
            ruled = self.twod(history,candidates)
            result['choice'] = ACTIONS[max(bound,ACTIONS.index(ruled['choice']))]
            return result
        if self.arm == 'diagnostic' and history[-1]['step'] == 0:
            return dict(**result,choice='brake', forced=True)
        row = observed_features(history,candidates)
        centers, weights, _ = predict(self.model,row)
        if self.arm == 'fixed_intent':
            p = self.constraints['fixed_cutin_prior']
            weights = [1-p,p]
        if self.arm == 'shared_forecast':
            centers = np.repeat(centers[:1],3,axis=0)
        future = np.stack([centers,np.broadcast_to(row['far'],centers.shape)],axis=2)
        current = np.tile([[*row['pos'],*row['velocity']],[*row['far'],0,0]],(3,1,1))
        weights_tensor = tensor(np.tile(weights,(3,1)))
        risk = self.risk(tensor(future),weights_tensor,tensor(row['plan']),tensor(current),
                         tensor(np.tile(row['history'],(3,1,1,1))),tensor(np.tile(row['boxes'],(3,1,1))),
                         tensor(np.tile(row['ego_box'],(3,1))))
        scores = risk['score']
        probabilities = risk['probability']
        if self.arm == 'geometry_only':
            probabilities = (weights_tensor*(risk['clearance'] <= 0)).sum(-1)
            scores = -tensor(row['plan'][:,-1,0])
        masked = torch.arange(3) < bound
        chosen, _ = self.risk.select(scores.masked_fill(masked,float('inf'))[None],probabilities[None],
                                     fallback_index=2,threshold=self.constraints['risk_threshold'])
        return dict(**result, choice=ACTIONS[int(chosen)], cutin_probability=weights[1],
                    risk=probabilities.tolist(), scores=scores.tolist())
