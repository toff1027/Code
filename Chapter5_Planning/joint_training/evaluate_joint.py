"""Audit shared candidate branches and replay learned decisions against the trained weights."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from analyze import episode,paired,summarize,write
from check_pairs import pre_state_error
from evaluate_guarded import audit
from rules import TimeToCollision
from state_model import ACTIONS,TrainedJointModel,infer


def read(p):
    return json.loads(p.read_text())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--images',action='store_true')
    p.add_argument('--weights',type=Path)
    args=p.parse_args()
    root=args.root
    torch.set_num_threads(1)
    protocol=read(root/'protocol.json')
    arms=protocol['arms']
    models={}
    for arm,sha in read(root/'weights.json').items():
        weight=(args.weights or root)/f'{arm}.pt'
        assert hashlib.sha256(weight.read_bytes()).hexdigest()==sha
        model=TrainedJointModel(arm).eval()
        model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True)['state'])
        models[arm]=model
    groups={};records=[];audits=[];counts=Counter()
    maximum=0.; n=0
    for conf in protocol['test']:
        base=root/'data/test'/conf['id']
        initial=read(base/'plan.json')
        aligned={}
        group={}
        for mode in ('parallel','cutin'):
            refs={}
            group[mode]={}
            for arm in arms:
                location=base/mode/arm
                clip=read(location/'clip.json')
                origin=audit(clip,location,refs,initial,args.images,expected_map=conf['town'])
                aligned[mode,arm]=clip
                refs[arm]=clip
                counts['reused' if origin['reused'] else 'physical']+=1
                audits.append(dict(base=conf['id'],mode=mode,arm=arm,**origin))
                overrides=0
                for event in clip['decisions']:
                    d=event['decision']
                    t=event['step']
                    rows=clip['rows'][t:t+21]
                    candidates=event['bundle']['candidates']
                    r=TimeToCollision('longitudinal_25',lambda _:d['lane_heading_rad'])(rows,candidates)
                    assert (r['ttc_s'] is None)==(d['ttc_s'] is None)
                    if r['ttc_s'] is not None:
                        assert abs(r['ttc_s']-d['ttc_s'])<1e-8
                    if arm=='longitudinal' or r['choice']=='brake':
                        assert d['choice']==r['choice']
                        overrides+=int(r['choice']=='brake')
                    else:
                        checked=infer(models[arm],rows,candidates)
                        idx=max(range(len(ACTIONS)),key=checked['scores'].__getitem__)
                        assert d['choice']==ACTIONS[idx],(location,t,d['choice'],idx)
                        for k in checked:
                            maximum=max(maximum,float(np.max(np.abs(np.array(d[k])-checked[k]))))
                    n+=1
                scores=episode(clip)
                group[mode][arm]=scores
                records.append(dict(base=conf['id'],town=conf['town'],mode=mode,arm=arm,overrides=overrides,**scores))
        assert max(pre_state_error(aligned).values())<=1e-4
        for arm in arms:
            assert aligned['parallel',arm]['decisions'][0]['decision']==aligned['cutin',arm]['decisions'][0]['decision']
        groups.setdefault(conf['town'],[]).append(group)
    all_cases=[item for cases in groups.values() for item in cases]
    rng=np.random.default_rng(1)
    g=list(map(len,groups.values()))
    samples=np.hstack([rng.integers(k,size=(20000,k))+off for k,off in zip(g,np.cumsum([0,*g[:-1]]))])
    modes=('parallel','cutin')
    stats={town:{m:{a:summarize(cases,m,a) for a in arms} for m in modes}
           for town,cases in [('all',all_cases),*groups.items()]}
    deltas={a:{m:{k:paired(all_cases,m,k,'joint',a,samples) for k in ('collided','safe','progress_m','brake_s')} for m in modes}
            for a in ('longitudinal','geometric_rank')}
    assert n==len(all_cases)*2*len(arms)*8 and maximum<1e-4
    out=root/'results'
    out.mkdir(exist_ok=True)
    write(out/'comparison.json',dict(bases=len(all_cases),counts=dict(counts),summary=stats,deltas=deltas,
                                    replayed=n,max_numeric_error=maximum,shared_updates=sum(len(a['shared']) for a in audits)))
    write(out/'audit.json',audits)
    write(out/'episodes.json',records)
    fields=['base','town','mode','arm','collided','safe','clearance_m','progress_m','brake_s','overrides','first_choice','first_collision_s']
    with (out/'episodes.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        w.writeheader()
        w.writerows(records)
    print('VERIFIED',len(all_cases),dict(counts),n,'decisions, maximum discrepancy',maximum,flush=True)


if __name__=='__main__':
    main()
