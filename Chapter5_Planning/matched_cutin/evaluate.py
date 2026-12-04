"""Compare three heading rules on identical fitted center paths, probabilities and candidates."""
import hashlib
import json
import pickle
from pathlib import Path
import sys
import numpy as np
import torch

from dataset import ACTIONS,PHASES,load_blocks,read,wrap
from prediction import tune,predict
from geometry_ext import OBBRisk

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
HEADINGS=('historical','tangent','supervised')


def tensor(x):
    return torch.as_tensor(np.asarray(x),dtype=torch.float32)


@torch.inference_mode()
def judge(net,r,centers,probs,heading,kind):
    far=r['far']
    future=np.stack([centers,np.broadcast_to(far,centers.shape)],axis=2)
    current=np.tile([[*r['pos'],*r['velocity']],[*far,0,0]],(3,1,1))
    # The far, unoccupied slot is fixed for all three heading rules.
    arg=None
    if kind!='historical':
        arg=tensor(np.stack([heading+r['box_yaw'],np.zeros_like(heading)],axis=2))
    args=(tensor(future),tensor(np.tile(probs,(3,1))),tensor(r['plan']),tensor(current),
          tensor(np.tile(r['history'],(3,1,1,1))),tensor(np.tile(r['boxes'],(3,1,1))),
          tensor(np.tile(r['ego_box'],(3,1))))
    out=net(*args,actor_box_headings=arg)
    if kind=='historical':
        hist=tensor(np.stack([heading+r['box_yaw'],np.zeros_like(heading)],axis=2))
        # Linear interpolation of the historical extrapolation must recover the native scorer.
        exact=net(*args,actor_box_headings=hist)
        torch.testing.assert_close(exact['probability'],out['probability'],atol=2e-5,rtol=2e-4)
    choice,_=net.select(out['score'][None],out['probability'][None],2)
    return ACTIONS[int(choice)],out['probability'].tolist()


def metrics(records,method):
    labelled=[r for r in records if r['winners']]
    correct=sum(r[method]['choice'] in r['winners'] for r in labelled)
    return dict(correct=correct,labelled=len(labelled),count=len(records),
                collisions=sum(r['outcomes'][r[method]['choice']]['collided'] for r in records),
                safe=sum(r['outcomes'][r[method]['choice']]['safe'] for r in records),
                progress=np.mean([r['outcomes'][r[method]['choice']]['progress'] for r in records]).item(),
                wrong_brakes=sum('official' in r['winners'] and 'brake' not in r['winners'] and r[method]['choice']=='brake' for r in records),
                yaw_mae_deg=np.mean([r[method]['yaw_mae_deg'] for r in records]).item() if method in HEADINGS else None)


def paired_interval(records):
    bases=sorted({r['base'] for r in records})
    counts=[]
    for base in bases:
        b=[r for r in records if r['base']==base and r['winners']]
        improvement=sum(int(r['supervised']['choice'] in r['winners'])-int(r['historical']['choice'] in r['winners']) for r in b)
        counts.append([improvement,len(b)])
    arr=np.array(counts);rng=np.random.default_rng(1)
    samples=arr[rng.integers(len(bases),size=(20000,len(bases)))].sum(1)
    valid=samples[:,1]>0;diff=100*samples[valid,0]/samples[valid,1]
    return list(np.quantile(diff,[.025,.975])) if len(diff) else None


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False))


def main():
    torch.set_num_threads(2);protocol=read(HERE/'protocol.json')
    results=HERE/'results';results.mkdir(exist_ok=True)
    rows,qa=load_blocks(HERE/'data',protocol)
    write(results/'audit.json',qa)
    splits={s:[r for r in rows if r['split']==s] for s in ('train','validation','test')}
    assert all(splits.values())
    model,params=tune(splits['train'],splits['validation'])
    (results/'forecaster.pkl').write_bytes(pickle.dumps(model,protocol=4))
    write(results/'fit.json',dict(regularization=params,seed=1,model_sha256=hashlib.sha256((results/'forecaster.pkl').read_bytes()).hexdigest()))
    weights=torch.load(ROOT/'modules_proto/v3/seed1/results/modules_v3.pt',weights_only=False,map_location='cpu')['state_dict']
    risk=OBBRisk().eval()
    risk.load_state_dict({k[5:]:v for k,v in weights.items() if k.startswith('risk.')})
    refs=read(results/'v3_reference.json')
    all_results={}
    for subset,items in splits.items():
        records=[]
        for r in items:
            xy,probs,heads=predict(model,r)
            ade=float((np.linalg.norm(xy-r['true_xy'][:,None],axis=-1)*np.array(probs)[None,:,None]).sum(1).mean())
            row=dict(base=r['base'],phase=r['phase'],mode=r['mode'],group=r['group'],winners=r['outcome']['winners'],
                     outcomes=r['outcome']['actions'],cutin_probability=probs[1],expected_ADE=ade,v3=refs[r['group']])
            for kind,head in heads.items():
                choice,p=judge(risk,r,xy,probs,head,kind)
                # Expected absolute angular error over hypotheses, then actions and five future times.
                ang=np.abs(wrap(head-r['true_yaw'][:,None]))*np.array(probs)[None,:,None]
                row[kind]=dict(choice=choice,risk=p,yaw_mae_deg=float(np.degrees(ang.sum(1).mean())))
            records.append(row)
        summary={}
        for phase in PHASES:
            sub=[r for r in records if r['phase']==phase]
            cut=np.array([r['cutin_probability'] for r in sub if r['mode']==1])
            keep=np.array([r['cutin_probability'] for r in sub if r['mode']==0])
            diff=cut[:,None]-keep[None,:]
            auc=float((np.mean(diff>0)+.5*np.mean(diff==0)))
            if phase=='before':
                for b in sorted({r['base'] for r in sub}):
                    k,c=[r for r in sub if r['base']==b]
                    assert k['cutin_probability']==c['cutin_probability'] and all(k[m]['choice']==c[m]['choice'] for m in (*HEADINGS,'v3'))
            summary[phase]=dict(metrics={m:metrics(sub,m) for m in ('v3',*HEADINGS)},
                                predicted_cutin_AUC=auc,expected_ADE_m=float(np.mean([r['expected_ADE'] for r in sub])),
                                accuracy_difference_pp_95pct_paired_bootstrap=paired_interval(sub))
        all_results[subset]=dict(summary=summary,rows=records)
    write(results/'scores.json',all_results)
    print('EVALUATION_DONE',json.dumps(all_results['test']['summary']),flush=True)


if __name__=='__main__':main()
