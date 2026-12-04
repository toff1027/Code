"""Verify the completed experiments and compute policy-outcome contrasts by initial state."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analyze import episode, paired, summarize, write
from check_pairs import pre_state_error
from evaluate_ttc import checked_prefix
from policy import ARMS

MODES = ('parallel','cutin')


def read(path):
    return json.loads(path.read_text())


def selected(event):
    name = event['decision']['choice']
    return name,event['bundle']['candidates'][name]


def audit(clip, path, refs, initial, images, *, expected_map='Town03'):
    name = path.name
    rows,decisions = clip['rows'],clip['decisions']
    origin = read(path/'origin.json')
    assert name == clip['action'] and clip['kind'] == path.parent.name
    assert clip['map'].split('/')[-1] == expected_map
    assert [r['step'] for r in rows] == list(range(-20,81))
    assert [r['frame']-rows[0]['frame'] for r in rows] == list(range(101))
    assert [d['step'] for d in decisions] == list(range(0,80,10))
    assert decisions[0]['bundle'] == initial
    assert not any(e['step'] <= 0 for e in clip['collisions'])
    for event in decisions:
        decision = event['decision']
        if 'allowed' in decision:
            assert decision['choice'] in decision['allowed']
    if origin['reused']:
        assert not origin['shared']
        reference = refs[origin['reused']]
        assert clip['rows'] == reference['rows'] and clip['collisions'] == reference['collisions']
        assert [d['bundle'] for d in decisions] == [d['bundle'] for d in reference['decisions']]
        assert [selected(d) for d in decisions] == [selected(d) for d in reference['decisions']]
        return origin
    if images:
        frames = [r for r in rows if 'rgb' in r]
        assert [r['step'] for r in frames] == list(range(-20,81,5))
        assert all((path/r['rgb']).stat().st_size>0 for r in frames)
    prior = refs.copy()
    for i,event in enumerate(decisions):
        step = event['step']
        if i:
            prior = {k:v for k,v in prior.items() if selected(decisions[i-1]) == selected(v['decisions'][i-1])}
        source = origin['shared'].get(str(step))
        assert source == next(iter(prior),None)
        if source:
            other = refs[source]
            assert event['bundle'] == other['decisions'][i]['bundle']
            checked_prefix(clip,other,step)
    return origin


def evaluate(args):
    root = args.root.resolve()
    out = root/'results'
    out.mkdir(exist_ok=True)
    protocol = read(root/'protocol.json')
    previous = read(args.rolling/'protocol.json')
    dimensions = ('site_index','ego_speed','other_speed','gap','transition_s')
    signatures = lambda configs:{tuple(c[k] for k in dimensions) for c in configs}
    assert not signatures(previous['bases']) & signatures(protocol['test'])
    assert len(signatures(protocol['test'])) == len(protocol['test'])
    assert protocol['diagnostic'] == [c for c in previous['bases'] if c['id'] in ('new003','new023')]
    diagnostic, groups, audits, findings = [], [], [], []
    for phase in ('diagnostic','test'):
        for conf in protocol[phase]:
            base = root/'data'/phase/conf['id']
            initial = read(base/'plan.json')
            group, aligned = {}, {}
            for mode in MODES:
                refs = {}
                if phase=='diagnostic':
                    old = args.rolling/'data'/conf['id']/mode
                    refs = {a:read(old/a/'clip.json') for a in ('rolling','once','direct')}
                    refs['longitudinal_archive'] = read(args.ttc/'data'/conf['id']/mode/'longitudinal_25/clip.json')
                    expected = refs['rolling']['decisions'][0]['decision']['choice']
                    assert expected == 'official'
                for arm in ('diagnostic',) if phase=='diagnostic' else ARMS:
                    path = base/mode/arm
                    clip = read(path/'clip.json')
                    origin = audit(clip,path,refs,initial,args.images)
                    audits.append(dict(phase=phase,base=conf['id'],mode=mode,arm=arm,**origin))
                    aligned[mode,arm] = clip
                    refs[arm] = clip
                if phase=='diagnostic':
                    assert refs['diagnostic']['decisions'][0]['decision']['forced']
                    assert not any(d['decision'].get('forced') for d in refs['diagnostic']['decisions'][1:])
                    diagnostic.append(dict(base=conf['id'],mode=mode,outcomes={a:episode(refs[a]) for a in
                                           ('rolling','diagnostic','longitudinal_archive')}))
                    assert max(pre_state_error({'a':refs['rolling'],'b':refs['diagnostic']}).values()) <= 1e-4
                else:
                    group[mode] = {a:episode(refs[a]) for a in ARMS}
                    for arm in ARMS:
                        findings.append(dict(base=conf['id'],mode=mode,arm=arm,stratum=conf['stratum'],**group[mode][arm]))
            assert max(pre_state_error(aligned).values()) <= 1e-4, conf['id']
            if phase=='test':
                for arm in ARMS:
                    assert aligned['parallel',arm]['decisions'][0]['decision'] == aligned['cutin',arm]['decisions'][0]['decision']
                groups.append(group)
    n = len(groups)
    indices = np.random.default_rng(1).integers(n,size=(20000,n))
    summary = {m:{a:summarize(groups,m,a) for a in ARMS} for m in ('all',*MODES)}
    contrasts,discordance = {},{}
    for a in (key for key in ARMS if key!='full'):
        contrasts[a] = {m:{k:paired(groups,m,k,'full',a,indices)
                          for k in ('collided','safe','progress_m','brake_s')} for m in summary}
        discordance[a] = {}
        for m in MODES:
            pairs = [(g[m][a]['collided'],g[m]['full']['collided']) for g in groups]
            discordance[a][m] = dict(full_avoids=pairs.count((1,0)),full_adds=pairs.count((0,1)))
    counts = {p:{'reused':sum(bool(a['reused']) for a in audits if a['phase']==p),
                 'physical':sum(a['reused'] is None for a in audits if a['phase']==p)}
              for p in ('diagnostic','test')}
    result = dict(bases=n,counts=counts,diagnostic=diagnostic,summary=summary,contrasts=contrasts,
                  discordance=discordance,common_bundle_frames=sum(len(a['shared']) for a in audits))
    write(out/'comparison.json',result)
    write(out/'audit.json',audits)
    write(out/'episodes.json',findings)
    fields = ['base','mode','arm','stratum','collided','safe','clearance_m','progress_m','brake_s',
              'stationary_s','first_collision_s','first_choice','switches']
    with (out/'episodes.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        w.writeheader()
        w.writerows(findings)
    print('VERIFIED',n,'TEST BASES',counts,flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('rolling',type=Path)
    p.add_argument('ttc',type=Path)
    p.add_argument('--images',action='store_true')
    evaluate(p.parse_args())


if __name__ == '__main__':
    main()
