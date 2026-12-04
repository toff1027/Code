"""Validate frame alignment and report the locked candidate on each test map."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from analyze import episode, paired, summarize, write
from check_pairs import pre_state_error
from evaluate_guarded import audit

MODES=('parallel','cutin')
CONTROL=('longitudinal','guarded_rule','full','geometry_only')


def read(path):
    return json.loads(path.read_text())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('previous',type=Path)
    p.add_argument('--images',action='store_true')
    args=p.parse_args()
    manifest=read(args.root/'protocol.json')
    choice=read(args.root/'selection.json')
    winner=choice['selected']
    assert winner in manifest['screened_variants']
    arms=(*CONTROL,winner)
    audited,findings,subgroups=[],[],{}
    counts=Counter()
    for stage in ('development','test'):
        for conf in manifest[stage]:
            base = args.root/'data'/stage/conf['id']
            initial=read(base/'plan.json')
            aligned,group={},{}
            for mode in MODES:
                refs = {}
                if stage=='development':
                    refs = {a:read(args.previous/'data/test'/conf['id']/mode/a/'clip.json') for a in CONTROL}
                group[mode]={}
                for arm in (manifest['screened_variants'] if stage=='development' else arms):
                    path=base/mode/arm
                    clip=read(path/'clip.json')
                    town=conf.get('town','Town03')
                    origin=audit(clip,path,refs,initial,args.images,expected_map=town)
                    aligned[mode,arm]=clip
                    refs[arm]=clip
                    counts[(stage,'reused' if origin['reused'] else 'physical')]+=1
                    audited.append(dict(stage=stage,town=town,base=conf['id'],mode=mode,arm=arm,**origin))
                    if stage=='test':
                        metrics=episode(clip)
                        group[mode][arm]=metrics
                        findings.append(dict(town=town,base=conf['id'],mode=mode,arm=arm,**metrics))
            assert max(pre_state_error(aligned).values())<=1e-4,conf['id']
            for arm in (manifest['screened_variants'] if stage=='development' else arms):
                assert aligned['parallel',arm]['decisions'][0]['decision']==aligned['cutin',arm]['decisions'][0]['decision']
            if stage=='test':
                subgroups.setdefault(conf['town'],[]).append(group)
    groups=[g for subset in subgroups.values() for g in subset]
    n=len(groups)
    rng=np.random.default_rng(1)
    shape = [len(g) for g in subgroups.values()]
    offsets=np.cumsum([0,*shape[:-1]])
    indices=np.hstack([rng.integers(k,size=(20000,k))+start for k,start in zip(shape,offsets)])
    summary={town:{m:{a:summarize(rows,m,a) for a in arms} for m in MODES}
             for town,rows in [('pooled',groups),*subgroups.items()]}
    contrasts={a:{m:{k:paired(groups,m,k,winner,a,indices) for k in ('collided','safe','progress_m','brake_s')}
                  for m in MODES} for a in CONTROL}
    counts={k:{v:counts[k,v] for v in ('physical','reused')} for k in ('development','test')}
    result=dict(bases=n,counts=counts,selection=choice,summary=summary,contrasts=contrasts,
                shared_candidate_times=sum(len(r['shared']) for r in audited))
    dest=args.root/'results'
    dest.mkdir(exist_ok=True)
    write(dest/'comparison.json',result)
    write(dest/'audit.json',audited)
    write(dest/'episodes.json',findings)
    fields=['town','base','mode','arm','collided','safe','clearance_m','progress_m','brake_s','stationary_s',
            'first_collision_s','first_choice','switches']
    with (dest/'episodes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(findings)
    print('VERIFIED',n,'formal bases',counts,choice['selected'],flush=True)


if __name__=='__main__':
    main()
