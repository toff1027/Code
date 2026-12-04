"""Same-checkpoint risk calibration and candidate ranking."""

import torch

from rules import TimeToCollision
from state_model import ACTIONS, TrainedJointModel, infer

ARMS=('longitudinal','raw','safe_geometry','safe_learned')


def calibrate(logit, cfg):
    return (logit*cfg['slope']+cfg['bias']).sigmoid()


def select(scores, risks=None, threshold=None):
    if risks is None:
        return scores.argmax(-1)
    valid=risks<=threshold
    return torch.where(valid.any(-1),scores.masked_fill(~valid,-torch.inf).argmax(-1),
                       torch.full_like(valid.any(-1),2,dtype=torch.long))


def load_models(weight):
    ckpt=torch.load(weight,map_location='cpu',weights_only=True)
    assert ckpt['variant']=='joint'
    a,b=TrainedJointModel('joint').eval(),TrainedJointModel('geometric_rank').eval()
    for model in (a,b):
        model.load_state_dict(ckpt['state'])
    return a,b


class SafetyPolicy:
    def __init__(self, arm, heading, models, cfg):
        self.arm=arm
        self.rule=TimeToCollision('longitudinal_25',heading)
        self.joint,self.geometry=models
        self.cfg=cfg

    def __call__(self, history, candidates):
        base=self.rule(history,candidates)
        if self.arm=='longitudinal':
            return base
        if base['choice']=='brake':
            return dict(base,longitudinal_override=True)
        learned=infer(self.joint,history,candidates)
        geom=infer(self.geometry,history,candidates)['scores'] if self.arm=='safe_geometry' else learned['scores']
        scores=torch.tensor(geom)
        if self.arm=='raw':
            a=int(select(scores))
            return dict(base,choice=ACTIONS[a],longitudinal_override=False,scores=geom)
        r=torch.tensor(learned['risk']).clamp(1e-6,1-1e-6).logit()
        risk=calibrate(r,self.cfg)
        a=int(select(scores,risk,self.cfg['threshold']))
        return dict(base,choice=ACTIONS[a],longitudinal_override=False,scores=geom,
                    risk=risk.tolist(),no_candidate_passed=bool((risk>self.cfg['threshold']).all()))
