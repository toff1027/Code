"""Train jointly using CARLA counterfactual trajectories and physical decision outcomes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from check_pairs import ACTIONS, MIN_CLEARANCE, pre_state_error
from dataset import features
from state_model import VARIANTS, TrainedJointModel, inputs


def read(p):
    return json.loads(p.read_text())


def write(p, v):
    p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False))


def physical(c):
    post=c['rows'][20:]
    assert [r['step'] for r in c['rows']]==list(range(-20,51))
    assert not any(e['step']<=0 for e in c['collisions'])
    return bool(c['collisions']),min(r['clearance'] for r in post),post[-1]['route_s']-post[0]['route_s']


def build(arc):
    protocol=read(arc/'protocol.json')
    logs=read(arc/'results/scores.json')
    base_split={x['id']:x['split'] for x in protocol['bases']}
    phases={}
    for split in ('train','validation','test'):
        rec=[]
        for logged in logs[split]['rows']:
            assert base_split[logged['base']]==split
            root=arc/'data'/logged['group']
            paths=read(root/'plan.json')['candidates']
            clips={a:read(root/a/'clip.json') for a in ACTIONS}
            assert max(pre_state_error(clips).values())<=1e-4
            history=clips['official']['rows'][:21]
            d=inputs(history,paths)
            true=features(history,paths,clips)['true_xy']
            collide,margin,progress=map(list,zip(*(physical(clips[a]) for a in ACTIONS)))
            safe=np.asarray([not c and q>=MIN_CLEARANCE for c,q in zip(collide,margin)])
            for i,a in enumerate(ACTIONS):
                outcome=logged['outcomes'][a]
                assert (collide[i],margin[i],progress[i],bool(safe[i])) == (
                    outcome['collided'],outcome['clearance'],outcome['progress'],outcome['safe'])
            rec.append(dict(**d,true=true,mode=logged['mode'],safe=safe,collision=collide,progress=progress,
                            acceptable=[a in logged['winners'] for a in ACTIONS],group=logged['group'],
                            base=logged['base'],phase=logged['phase']))
        phases[split]=rec
    assert [len(phases[s]) for s in phases]==[72,32,40]
    # Pre-onset paired scenes must have indistinguishable input tensors.
    for rows in phases.values():
        pre={r['group']:r for r in rows if r['phase']=='before'}
        for name,row in pre.items():
            twin=pre[name.rsplit('/',1)[0]+('/cutin' if row['mode']==0 else '/parallel')]
            for k in ('history','context','anchors','boxes','ego_box'):
                np.testing.assert_allclose(row[k],twin[k],atol=1e-5,rtol=0)
    return phases


INPUTS=('history','context','anchors','boxes','ego_box')


def batch(rows):
    return {k:torch.from_numpy(np.asarray([r[k] for r in rows],dtype=np.float32))
            for k in (*INPUTS,'true','mode','safe','collision','progress','acceptable')}


def loss(out,b,variant,planning_only=False):
    # Rank by safety category first, then measured progress within a category.
    utility=3*b['safe']-3*b['collision']+b['progress'].clamp(-25,35)/20
    diff=utility[:,:,None]-utility[:,None,:]
    prefer=diff>.025
    s=out['scores']
    rel=s[:,:,None]-s[:,None,:]
    rank=(F.softplus(-rel)[prefer]).mean() if prefer.any() else rel.sum()*0
    target=utility>=utility.amax(1,keepdim=True)-.025
    target=target/target.sum(1,keepdim=True)
    plan=-(s.log_softmax(-1)*target).sum(-1).mean()
    if planning_only:
        return rank+plan
    mode=b['mode'].long()
    pp=out['p'].gather(1,mode[:,None]).clamp_min(1e-6)
    intent=-pp.log().mean()
    idx=mode[:,None,None,None,None].expand(-1,3,1,5,2)
    future=out['future'].gather(2,idx).squeeze(2)
    traj=F.smooth_l1_loss(future,b['true'])
    delta=F.smooth_l1_loss(future[:,1:]-future[:,:1],b['true'][:,1:]-b['true'][:,:1])
    risk=F.binary_cross_entropy_with_logits(out['risk'],1-b['safe'])
    return intent+traj+.6*delta+.8*risk+.5*rank+.6*plan


def forward(model,b):
    return model(**{k:b[k] for k in INPUTS})


@torch.inference_mode()
def evaluate(model,rows):
    b=batch(rows)
    return evaluation_rows(forward(model,b),b,rows)


def evaluation_rows(o,b,rows):
    chosen=o['scores'].argmax(-1)
    p=o['p'][:,1]
    risky=o['risk'].sigmoid()
    ade=((o['future']-b['true'][:,:,None]).norm(dim=-1)*o['p'][:,None,:,None]).sum(2).mean((1,2))
    mode=b['mode'].long()
    future=o['future'].gather(2,mode[:,None,None,None,None].expand(-1,3,1,5,2)).squeeze(2)
    diff=(future[:,1:]-future[:,:1]-(b['true'][:,1:]-b['true'][:,:1])).norm(dim=-1).mean((1,2))
    choice_ids=chosen.tolist()
    return [dict(group=r['group'],base=r['base'],phase=r['phase'],mode=r['mode'],p=float(p[i]),
                 ade=float(ade[i]),response_error=float(diff[i]),
                 choice=ACTIONS[a],safe=bool(r['safe'][a]),collided=bool(r['collision'][a]),
                 progress=float(r['progress'][a]),eligible=bool(any(r['acceptable'])),
                 hit=bool(r['acceptable'][a]),risks=risky[i].tolist(),
                 risk_brier=float(((risky[i]-(1-b['safe'][i]))**2).mean().item()))
            for i,(r,a) in enumerate(zip(rows,choice_ids))]


def summarize(rows):
    d={}
    for phase in ('before','after','all'):
        subset=[r for r in rows if phase=='all' or phase==r['phase']]
        mean=lambda k: float(np.mean([r[k] for r in subset]))
        score=np.array([r['p'] for r in subset])
        label=np.array([r['mode'] for r in subset])
        margin=score[label==1,None]-score[None,label==0]
        d[phase]=dict(n=len(subset),collisions=sum(r['collided'] for r in subset),safe=sum(r['safe'] for r in subset),
                      eligible=sum(r['eligible'] for r in subset),hit=sum(r['hit'] for r in subset),
                      progress_m=mean('progress'),ade_m=mean('ade'),response_mae_m=mean('response_error'),
                      auc=float(((margin>0)+.5*(margin==0)).mean()),intent_brier=float(((score-label)**2).mean()),
                      risk_brier=mean('risk_brier'))
    return d


def run_variant(rows, variant, dest, epochs, seed=1):
    torch.manual_seed(seed)
    g=torch.Generator().manual_seed(seed+100)
    model=TrainedJointModel(variant)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    train,val=batch(rows['train']),batch(rows['validation'])
    best=float('inf')
    path=dest/f'{variant}.pt'
    for epoch in range(1,epochs+1):
        model.train()
        for ids in torch.randperm(len(rows['train']),generator=g).split(18):
            sub={k:v[ids] for k,v in train.items()}
            l=loss(forward(model,sub),sub,variant)
            opt.zero_grad()
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),4.)
            opt.step()
        model.eval()
        with torch.no_grad():
            value=loss(forward(model,val),val,variant).item()
        if value<best:
            best=value
            torch.save(dict(variant=variant,state=model.state_dict(),epoch=epoch,validation=best),path)
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(ckpt['state'])
    model.eval()
    gnorm={}
    if variant=='joint':
        loss(forward(model,train),train,variant,planning_only=True).backward()
        for k in ('intent','response','planning'):
            gnorm[k]=float(sum(p.grad.square().sum() for p in getattr(model,k).parameters() if p.grad is not None).sqrt())
            assert gnorm[k]>0
    outputs=evaluate(model,rows['test'])
    print(variant,ckpt['epoch'],summarize(outputs)['all'],flush=True)
    return dict(epoch=ckpt['epoch'],val_loss=best,planning_grad=gnorm,summary=summarize(outputs),rows=outputs,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--epochs',type=int,default=140)
    p.add_argument('--seed',type=int,default=1)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=build(args.archive)
    args.dest.mkdir(parents=True,exist_ok=True)
    result={v:run_variant(rows,v,args.dest,args.epochs,args.seed) for v in VARIANTS}
    write(args.dest/'results.json',dict(seed=args.seed,epochs=args.epochs,splits={s:len(c) for s,c in rows.items()},models=result))


if __name__=='__main__':
    main()
