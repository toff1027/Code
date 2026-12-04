"""Fit only on the original validation split; test four scoring policies on identical inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from fit import batch, build, forward
from safety_policy import calibrate, load_models, select
from state_model import ACTIONS


GRID=(.15,.25,.35,.45,.55,.65,.75,.85)


@torch.no_grad()
def predictions(models, rows):
    b=batch(rows)
    a,g=(forward(m,b) for m in models)
    return b,a['risk'],a['scores'],g['scores']


def result(rows,b,choices):
    idx=torch.arange(len(rows))
    return dict(n=len(rows),collisions=int(b['collision'][idx,choices].sum()),
                safe=int(b['safe'][idx,choices].sum()),progress=float(b['progress'][idx,choices].mean()),
                rows=[dict(group=r['group'],action=ACTIONS[i],safe=bool(b['safe'][j,i]),
                           collided=bool(b['collision'][j,i]),progress=float(b['progress'][j,i]))
                      for j,(r,i) in enumerate(zip(rows,choices.tolist()))])


def diagnose(rows, fixed, passed):
    raw=fixed['raw']['rows']
    gated=fixed['safe_learned']['rows']
    raw_misranked=[]
    gated_misranked=[]
    all_collide=[]
    phases={}
    for phase in ('before','after'):
        items=[(r,a,b) for r,a,b in zip(rows,raw,gated) if r['phase']==phase]
        phases[phase]=dict(count=len(items),raw_collision=sum(a['collided'] for _,a,_ in items),
                           gated_collision=sum(b['collided'] for _,_,b in items),
                           gated_collision_with_safe_alternative=sum(b['collided'] and any(r['safe']) for r,_,b in items))
        for r,a,b in items:
            if any(r['safe']):
                if a['collided']:
                    raw_misranked.append(r['group'])
                if b['collided']:
                    gated_misranked.append(r['group'])
            if b['collided'] and all(r['collision']):
                all_collide.append(r['group'])
    return dict(candidate_count={i:int((passed.sum(-1)==i).sum()) for i in range(len(ACTIONS)+1)},
                phases=phases,raw_misranked=sorted(raw_misranked),gated_misranked=sorted(gated_misranked),
                gated_failures_all_candidates_collided=sorted(all_collide),
                rank_changed_after_gating=sum(a['action']!=b['action'] for a,b in zip(gated,fixed['safe_geometry']['rows'])))


def fit_platt(logits, target):
    x=logits.detach()
    raw=torch.zeros(2,requires_grad=True)
    opt=torch.optim.LBFGS([raw],max_iter=80,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        slope=raw[0].exp()
        loss=F.binary_cross_entropy_with_logits(x*slope+raw[1],target)+.02*raw.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    return dict(slope=raw[0].detach().exp().item(),bias=raw[1].detach().item())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('weight',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    models=load_models(args.weight)
    rows=build(args.archive)
    val=rows['validation']
    b,x,a,g=predictions(models,val)
    target=1-b['safe']
    cfg=fit_platt(x,target)
    val_raw=x.sigmoid()
    risk=calibrate(val_raw.clamp(1e-6,1-1e-6).logit(),cfg)
    audit={}
    for t in GRID:
        r=[result(val,b,select(z,risk,t)) for z in (a,g)]
        audit[t]=dict(collisions=max(q['collisions'] for q in r),safe=min(q['safe'] for q in r),
                      progress=sum(q['progress'] for q in r)/2)
    def order(k):
        a=audit[k]
        return a['collisions'],-a['safe'],-a['progress'],k
    cfg.update(threshold=min(GRID,key=order),weight_sha256=hashlib.sha256(args.weight.read_bytes()).hexdigest(),
               val_groups=len(val),val_grid=audit)
    test=rows['test']
    b,x,a,g=predictions(models,test)
    # Reproduce the portable runtime conversion from probability back to log odds.
    p=calibrate(x.sigmoid().clamp(1e-6,1-1e-6).logit(),cfg)
    t=cfg['threshold']
    fixed={k:result(test,b,i) for k,i in [('raw',select(a)),('same_geometry',select(g)),
                                         ('safe_geometry',select(g,p,t)),('safe_learned',select(a,p,t))]}
    gated=dict(val_brier_raw=float((val_raw-target).square().mean()),
               val_brier_calibrated=float((risk-target).square().mean()),test_no_feasible=int((p>t).all(-1).sum()),
               test_cases=fixed)
    args.out.mkdir(parents=True,exist_ok=True)
    diagnosis=diagnose(test,fixed,p<=t)
    for n,v in [('calibration.json',cfg),('fixed_test.json',gated),('错排核查.json',diagnosis)]:
        (args.out/n).write_text(json.dumps(v,indent=2,allow_nan=False))
    print(cfg)
    for k,v in fixed.items():
        print(k,{a:b for a,b in v.items() if a!='rows'})


if __name__=='__main__':
    main()
