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
from safety_policy import SafetyPolicy, load_models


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
    cfg=read(root/'calibration.json')
    digest=read(root/'weights.json')['joint']
    weight=(args.weights or root)/'joint.pt'
    assert hashlib.sha256(weight.read_bytes()).hexdigest()==digest==cfg['weight_sha256']
    models=load_models(weight)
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
                    replay=SafetyPolicy(arm,lambda _:d['lane_heading_rad'],models,cfg)(rows,candidates)
                    assert replay.keys()==d.keys()
                    for k,v in replay.items():
                        if isinstance(v,(float,list)):
                            maximum=max(maximum,float(np.max(np.abs(np.array(d[k])-v))))
                        else:
                            assert d[k]==v,(location,t,k,d[k],v)
                    overrides+=int(bool(d.get('longitudinal_override',arm=='longitudinal' and d['choice']=='brake')))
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
    pairs=[('safe_learned',a) for a in ('longitudinal','raw','safe_geometry')]
    deltas={a+'-'+b:{m:{k:paired(all_cases,m,k,a,b,samples) for k in ('collided','safe','progress_m','brake_s')}
                     for m in modes} for a,b in pairs}
    assert n==len(all_cases)*2*len(arms)*8 and maximum<1e-4
    out=root/'results'
    out.mkdir(exist_ok=True)
    indexed={(x['base'],x['mode'],x['arm']):x for x in records}
    agreement={m:sum(indexed[c['id'],m,'safe_learned']['choices']==indexed[c['id'],m,'safe_geometry']['choices']
                    for c in protocol['test']) for m in modes}
    write(out/'comparison.json',dict(agreement=agreement,bases=len(all_cases),counts=dict(counts),summary=stats,deltas=deltas,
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
