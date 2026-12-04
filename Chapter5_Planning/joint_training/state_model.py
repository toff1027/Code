"""Three differentiable modules for state-input joint training on fixed physical anchors."""
import numpy as np
import torch
from torch import nn

from dataset import ACTIONS, observed_features
from geometry_ext import box_gap
from joint_model import EventIntent, ActionResponse


VARIANTS = ('joint', 'fixed_intent', 'shared_response', 'geometric_rank')


def inputs(rows, plans):
    r = observed_features(rows, plans)
    history = r['history'][:1, :, :6].copy()
    history[..., :2] *= 30
    history[..., 2:4] *= 10
    return dict(history=history, context=r['x'][0,:-3], anchors=r['plan'],
                boxes=r['boxes'][:1], ego_box=r['ego_box'])


class OutcomePlanning(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(d+4, d),nn.GELU(),nn.Linear(d,2))
        time = (torch.arange(5)[:,None]+torch.linspace(0,1,6))*.5
        self.register_buffer('near',time.flatten()<=1.000001)

    def forward(self, context, history, anchors, future, p, boxes, ego_box, geometric, candidate_context=None):
        b,k,t,_ = anchors.shape
        def per_candidate(q):
            return q[:,None].expand(b,k,*q.shape[1:]).flatten(0,1)
        future = future.permute(0,1,3,2,4,5).flatten(0,1)
        gap = box_gap(future,anchors.flatten(0,1),per_candidate(history[:,:,-1,:4]),per_candidate(history),
                      per_candidate(boxes),per_candidate(ego_box)).reshape(b,k,2,1,-1)
        contact = torch.sigmoid((.5-gap)/.35)
        weighted = (contact*p.permute(0,2,1)[:,None,:,:,None]).sum(2)
        near = weighted[...,self.near].amax((-1,-2))
        full = weighted.amax((-1,-2))
        progress = anchors[:,:,-1,0] / 20
        geometric_cost = full + .45*near - .25*progress
        raw = torch.logit(full.clamp(1e-5,1-1e-5))
        if geometric:
            return raw,-geometric_cost
        detail = torch.stack([near,full,progress,gap.amin((2,3,4)).clamp(-6,6)/6],dim=-1)
        plan_context = context[:,None].expand(-1,k,-1)
        if candidate_context is not None:
            plan_context = plan_context + candidate_context
        adj = self.head(torch.cat([plan_context,detail],dim=-1))
        logits = raw + adj[...,0]
        score = -geometric_cost + .6*(full-logits.sigmoid()) + adj[...,1]
        return logits,score


class TrainedJointModel(nn.Module):
    def __init__(self, variant='joint', d=64):
        super().__init__()
        self.variant = variant
        self.context = nn.Sequential(nn.Linear(11,d),nn.GELU(),nn.LayerNorm(d))
        self.intent = EventIntent(d,2)
        self.response = ActionResponse(d,5,2)
        self.planning = OutcomePlanning(d)
        self.register_buffer('history_scale',torch.tensor([12.,4.,8.,4.,1.,1.]))

    def forward(self, history, context, anchors, boxes, ego_box, *, scene_context=None, candidate_context=None):
        ctx = self.context(context)
        if scene_context is not None:
            ctx = ctx + scene_context
        actor,p = self.intent(history/self.history_scale,ctx)
        if self.variant=='fixed_intent':
            p = torch.full_like(p,.5)
        condition = {} if candidate_context is None else {'plan_context': candidate_context}
        plans,future = self.response(actor,ctx,history,anchors,**condition)
        if self.variant=='shared_response':
            future = future[:,:1].expand_as(future)
        risk,scores = self.planning(ctx,history,plans,future,p,boxes,ego_box,self.variant=='geometric_rank',
                                   candidate_context)
        return dict(p=p[:,0],future=future[:,:,0],risk=risk,scores=scores)


@torch.inference_mode()
def infer(model, rows, candidates):
    d = {k:torch.as_tensor(np.asarray(v),dtype=torch.float32)[None] for k,v in inputs(rows,candidates).items()}
    r = model(**d)
    return dict(scores=r['scores'][0].tolist(),risk=r['risk'][0].sigmoid().tolist(),
                cutin_probability=float(r['p'][0,1]))
