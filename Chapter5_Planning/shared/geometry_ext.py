"""Trainable motion modules with shared oriented-box risk geometry."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
import torch.nn.functional as F
from model import IntentMemory,ConditionalFuture,weighted_tail_mean

def wrap(x):return torch.atan2(x.sin(),x.cos())

def box_gap(future,plan,current,history,actor_boxes,ego_box,actor_box_headings=None):
    """Signed SAT separation of padded OBBs, sampled every .1s (not Euclidean distance).
    Box layout: half-length, half-width, offset-x, offset-y, relative heading.
    Default headings use observed constant yaw rate, clipped to +/- .8rad/s.
    Optional [batch, mode, actor, horizon] headings include the box yaw offset.
    """
    b,k,n,h,_=future.shape
    # Linear interpolation from the observed current position includes t=0.
    actor0=current[:,:,:2][:,None,: ,None].expand(-1,k,-1,-1,-1)
    a=torch.cat([actor0,future],3); e=torch.cat([torch.zeros_like(plan[:,:1]),plan],1)
    frac=torch.linspace(0,1,6,device=plan.device)
    apos=(a[:,:,:,:-1,:,None]+(a[:,:,:,1:]-a[:,:,:,:-1])[...,None]*frac).permute(0,1,2,3,5,4).reshape(b,k,n,-1,2)
    epos=(e[:,:-1,:,None]+(e[:,1:]-e[:,:-1])[...,None]*frac).permute(0,1,3,2).reshape(b,-1,2)
    t=(torch.arange(h,device=plan.device)[:,None]+frac)*.5;t=t.flatten()
    dyaw=wrap(torch.atan2(history[:,:,-1,4],history[:,:,-1,5])-torch.atan2(history[:,:,0,4],history[:,:,0,5])).clamp(-.8,.8)
    ay=actor_boxes[:,:,4][:,None,:,None]+dyaw[:,None,:,None]*t
    if actor_box_headings is not None:
        if actor_box_headings.shape != (b,k,n,h):
            raise ValueError("Expected one box heading per forecast point")
        initial=actor_boxes[:,None,:,4:5].expand(-1,k,-1,-1)
        yaw_points=torch.cat([initial,actor_box_headings],-1)
        intervals=wrap(yaw_points[...,1:]-yaw_points[...,:-1])
        ay=(yaw_points[...,:-1,None]+intervals[...,None]*frac).flatten(-2)
    de=e[:,1:]-e[:,:-1];ey=torch.atan2(de[...,1],de[...,0]).repeat_interleave(6,1)
    ay=ay.expand(-1,k,-1,-1);ey=ey[:,None,None].expand(-1,k,n,-1)
    def axes(y):return torch.stack([torch.stack([y.cos(),y.sin()],-1),torch.stack([-y.sin(),y.cos()],-1)],-2)
    A=axes(ay);E=axes(ey);directions=torch.cat([A,E],-2)
    ac=apos+actor_boxes[:,None,:,None,2:3]*A[...,0,:]+actor_boxes[:,None,:,None,3:4]*A[...,1,:]
    ec=epos[:,None,None]+ego_box[:,None,None,None,2:3]*E[...,0,:]+ego_box[:,None,None,None,3:4]*E[...,1,:]
    delta=ac-ec
    # Projection radii onto both boxes' axes. Expand each half extent by .1m.
    pa=(directions*A[...,0,None,:]).sum(-1).abs()*(actor_boxes[:,None,:,None,0:1]+.1)+(directions*A[...,1,None,:]).sum(-1).abs()*(actor_boxes[:,None,:,None,1:2]+.1)
    pe=(directions*E[...,0,None,:]).sum(-1).abs()*(ego_box[:,None,None,None,0:1]+.1)+(directions*E[...,1,None,:]).sum(-1).abs()*(ego_box[:,None,None,None,1:2]+.1)
    gap=((delta[...,None,:]*directions).sum(-1).abs()-pa-pe).amax(-1)
    return gap

class FutureV3(ConditionalFuture):
    def forward(self,memory,probabilities,plan,world,current,history):
        raw,weights,combos=super().forward(memory,probabilities,plan,world,current)
        t=torch.arange(1,6,device=plan.device)*.5
        cv=current[:,:,None,:2]+current[:,:,None,2:]*t[None,None,:,None]
        residual=raw-cv[:,None]
        # Intent-conditioned kinematic prior; learned residual refines it rather than
        # inventing a large global translation for stopped or opposite-direction cars.
        velocity=current[:,:,2:];speed=velocity.norm(dim=-1)
        body=torch.atan2(history[:,:,-1,4],history[:,:,-1,5])
        heading=torch.where(speed>.3,torch.atan2(velocity[...,1],velocity[...,0]),body)
        rate=wrap(body-torch.atan2(history[:,:,0,4],history[:,:,0,5])).clamp(-.8,.8)
        modes=combos.shape[0];mode=combos[None].expand(current.shape[0],-1,-1)
        acc=torch.where(mode==0,-speed[:,None]/1.5,torch.where(mode==1,-torch.ones_like(mode)*2.,torch.where(mode==3,torch.ones_like(mode)*1.2,torch.zeros_like(mode))))
        steps=(torch.arange(25,device=plan.device)+.5)*.1
        v=(speed[:,None,:,None]+acc[:,:,:,None]*steps).clamp_min(0)
        angle=heading[:,None,:,None]+rate[:,None,:,None]*steps
        delta=torch.stack([v*angle.cos(),v*angle.sin()],-1)*.1
        prior=current[:,None,:,None,:2]+delta.cumsum(3)[:,:,:,[4,9,14,19,24]]
        predicted=prior+2*torch.tanh(residual/2)
        return predicted,weights,combos

class OBBRisk(nn.Module):
    def __init__(self):
        super().__init__();self.log_temperature=nn.Parameter(torch.tensor(-1.38629436));self.correction=nn.Sequential(nn.Linear(3,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.correction[-1].weight);nn.init.zeros_(self.correction[-1].bias)
    def forward(self,future,weights,plan,current,history,actor_boxes,ego_box,actor_box_headings=None):
        gap=box_gap(future,plan,current,history,actor_boxes,ego_box,actor_box_headings)
        minimum=gap.flatten(2).amin(-1);soft=torch.sigmoid(-gap/.3).flatten(2).mean(-1)
        features=torch.stack([minimum.clamp(-10,10)/10,soft,torch.linalg.vector_norm(future[...,-1,:]-future[...,0,:],dim=-1).mean(-1)/20],-1)
        correction=.5*torch.tanh(self.correction(features).squeeze(-1))
        temperature=self.log_temperature.exp().clamp(.05,.7)
        branch=torch.sigmoid(-minimum/temperature+correction)
        probability=(weights*branch).sum(-1)
        cost=20*branch-plan[:,-1,0:1]/20
        expected=(weights*cost).sum(-1);tail=weighted_tail_mean(cost,weights)
        return dict(probability=probability,score=expected+tail,expected=expected,tail=tail,clearance=minimum,branch_probability=branch)
    def select(self,scores,probabilities,fallback_index=2,threshold=.5):
        valid=torch.isfinite(scores)&torch.isfinite(probabilities)&(probabilities<threshold)
        selected=scores.masked_fill(~valid,float('inf')).argmin(-1);fallback=~valid.any(-1)
        return torch.where(fallback,torch.full_like(selected,fallback_index),selected),fallback

class ModulesV3(nn.Module):
    def __init__(self):
        super().__init__();self.intent=IntentMemory();self.future=FutureV3();self.risk=OBBRisk()
    def forward(self,history,plan,world,current,actor_boxes,ego_box):
        memory,logits,probs=self.intent(history)
        future,weights,combos=self.future(memory,probs,plan,world,current,history)
        risk=self.risk(future,weights,plan,current,history,actor_boxes,ego_box)
        return dict(logits=logits,intent=probs,future=future,weights=weights,combinations=combos,**risk)
