"""Verify the final ablations against the same test starts and candidate histories."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from analyze import episode,paired,summarize,write
from check_pairs import pre_state_error
from evaluate_guarded import audit

MODES=('parallel','cutin')


def read(path):
    return json.loads(path.read_text())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('study',type=Path)
    parser.add_argument('--images',action='store_true')
    args=parser.parse_args()
    protocol=read(args.study/'protocol.json')
    winner=read(args.study/'selection.json')['selected']
    arms=read(args.root/'ablation_protocol.json')['arms']
    groups,findings,audited=[],[],[]
    counts=Counter()
    maps=Counter()
    for conf in protocol['test']:
        root=args.root/'data'/conf['id']
        prior=args.study/'data/test'/conf['id']
        plan=read(prior/'plan.json')
        town=conf['town']
        maps[town]+=1
        group={}
        for mode in MODES:
            refs={a:read(prior/mode/a/'clip.json') for a in (winner,*protocol['reference'])}
            group[mode]={winner:episode(refs[winner])}
            for arm in arms:
                path=root/mode/arm
                clip=read(path/'clip.json')
                origin=audit(clip,path,refs,plan,args.images,expected_map=town)
                assert max(pre_state_error({'a':clip,'b':refs[winner]}).values())<=1e-4
                refs[arm]=clip
                counts['reused' if origin['reused'] else 'physical']+=1
                audited.append(dict(town=town,base=conf['id'],mode=mode,arm=arm,**origin))
                group[mode][arm]=episode(clip)
                findings.append(dict(town=town,base=conf['id'],mode=mode,arm=arm,**group[mode][arm]))
        groups.append(group)
    n=len(groups)
    rng=np.random.default_rng(1)
    shape=list(maps.values())
    offsets=np.cumsum([0,*shape[:-1]])
    indices=np.hstack([rng.integers(k,size=(20000,k))+offset for k,offset in zip(shape,offsets)])
    summary={m:{a:summarize(groups,m,a) for a in (winner,*arms)} for m in MODES}
    effects={a:{m:{k:paired(groups,m,k,winner,a,indices)
                   for k in ('collided','safe','progress_m','brake_s')} for m in MODES} for a in arms}
    out=args.root/'results'
    out.mkdir(exist_ok=True)
    write(out/'comparison.json',dict(bases=n,selected=winner,counts=dict(counts),summary=summary,effects=effects))
    write(out/'audit.json',audited)
    fields=['town','base','mode','arm','collided','safe','clearance_m','progress_m','brake_s','first_choice','switches']
    with (out/'episodes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(findings)
    print('ABLATION_VERIFIED',n,dict(counts),flush=True)


if __name__=='__main__':
    main()
