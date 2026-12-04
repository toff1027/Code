"""Screen for near-term predicted box overlap, then choose progress within the same bounds."""
import numpy as np
import torch

from dataset import ACTIONS, observed_features
from evaluate import tensor
from geometry_ext import box_gap
from policy import Policy
from prediction import predict


class ScreenPolicy(Policy):
    def __init__(self, horizon_s, heading, model, risk, constraints, *, ablation=None):
        super().__init__('screen', heading, model, risk, constraints)
        self.horizon_s = horizon_s
        self.ablation = ablation
        self.time_mask = tensor(np.concatenate([np.linspace(i*.5,(i+1)*.5,6) for i in range(5)])) <= horizon_s+1e-6

    @torch.inference_mode()
    def __call__(self, history, candidates):
        longitudinal = self.longitudinal(history,candidates)
        ttc = longitudinal['ttc_s']
        allowed = 0
        if ttc is not None and ttc <= self.constraints['only_brake_s']:
            allowed = 2
        elif ttc is not None and ttc <= self.constraints['at_least_slower_s']:
            allowed = 1
        row = observed_features(history,candidates)
        centers, weights, _ = predict(self.model,row)
        if self.ablation == 'fixed_intent':
            p = self.constraints['fixed_cutin_prior']
            weights = [1.-p,p]
        if self.ablation == 'shared_forecast':
            centers = np.repeat(centers[:1],len(ACTIONS),axis=0)
        obstacle = np.stack([centers,np.broadcast_to(row['far'],centers.shape)],axis=2)
        current = np.tile([[*row['pos'],*row['velocity']],[*row['far'],0,0]],(3,1,1))
        gap = box_gap(tensor(obstacle),tensor(row['plan']),tensor(current),tensor(np.tile(row['history'],(3,1,1,1))),
                      tensor(np.tile(row['boxes'],(3,1,1))),tensor(np.tile(row['ego_box'],(3,1))))
        overlaps = gap[...,self.time_mask].flatten(2).amin(-1) <= 0
        probabilities = (tensor(weights)*overlaps).sum(-1)
        valid = (torch.arange(3)>=allowed) & (probabilities < self.constraints['risk_threshold'])
        scores = -tensor(row['plan'][:,-1,0])
        choice = int(scores.masked_fill(~valid,float('inf')).argmin()) if valid.any() else 2
        return dict(choice=ACTIONS[choice], allowed=list(ACTIONS[allowed:]), horizon_s=self.horizon_s,
                    risk=probabilities.tolist(), longitudinal_ttc_s=ttc, lane_heading_rad=longitudinal['lane_heading_rad'])
