"""Audit shared candidates and report physical, paired rule comparisons."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from analyze import episode, paired, summarize, write
from check_pairs import pre_state_error

from rules import RULES, TimeToCollision

MODES = ('parallel','cutin')
REFERENCES = ('rolling','once','direct')
ARMS = (*REFERENCES, *RULES)


def read(path):
    return json.loads(path.read_text())


def checked_prefix(left, right, until):
    """Both policies reached this candidate before any divergence in executed controls."""
    left, right = left['rows'],right['rows']
    for start in range(0,21+until,21):
        pair = {k:{'rows': rows[start:min(start+21,21+until)]} for k,rows in [('a',left),('b',right)]}
        assert max(pre_state_error(pair).values()) <= 1e-4
    for a,b in zip(left[:20+until],right[:20+until]):
        assert max(abs(i-j) for i,j in zip(a['control'],b['control'])) <= 1e-5


def check_episode(path, clip, initial, name, mode, references, images):
    assert clip['action'] == name and clip['kind'] == mode
    assert clip['map'].split('/')[-1] == 'Town03'
    assert not any(e['step'] <= 0 for e in clip['collisions'])
    rows = clip['rows']
    decisions = clip['decisions']
    assert [r['step'] for r in rows] == list(range(-20,81))
    assert [r['frame']-rows[0]['frame'] for r in rows] == list(range(101))
    assert [j['step'] for j in decisions] == list(range(0,80,10))
    assert decisions[0]['bundle'] == initial
    assert [r['step'] for r in rows if 'rgb' in r] == list(range(-20,81,5))
    if images:
        assert all((path/r['rgb']).stat().st_size>0 for r in rows if 'rgb' in r)
    sources = read(path/'shared.json')
    prior_refs = references.copy()
    for item in decisions:
        k = item['step']
        recorded = item['decision']
        rule = TimeToCollision(name, lambda s: recorded['lane_heading_rad'])
        assert rule(rows[k:k+21],item['bundle']['candidates']) == recorded
        if k:
            prior = decisions[k//10-1]
            family = prior['decision']['choice']
            prior_refs = {a: ref for a,ref in prior_refs.items()
                          if family == ref['decisions'][k//10-1]['decision']['choice']
                          and prior['bundle']['candidates'][family] ==
                              ref['decisions'][k//10-1]['bundle']['candidates'][family]}
        source = sources.get(str(k))
        assert source == next(iter(prior_refs), None)
        if source:
            assert item['bundle'] == references[source]['decisions'][k//10]['bundle']
            checked_prefix(clip,references[source],k)
    return sources


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('reference',type=Path)
    p.add_argument('--images',action='store_true')
    args = p.parse_args()
    out = args.root/'results'
    out.mkdir(exist_ok=True)
    protocol = read(args.root/'protocol.json')
    past = read(args.reference/'protocol.json')
    assert protocol['bases'] == past['bases'] and protocol['parameters'] == RULES
    groups, findings, audit = [], [], []
    for conf in protocol['bases']:
        name = conf['id']
        cache = args.reference/'data'/name
        initial = read(cache/'plan.json')
        metrics = {}
        for mode in MODES:
            references = {a:read(cache/mode/a/'clip.json') for a in REFERENCES}
            clips = references.copy()
            for rule in RULES:
                path = args.root/'data'/name/mode/rule
                clip = read(path/'clip.json')
                assert clip['site'] == references['rolling']['site']
                sources = check_episode(path, clip, initial, rule, mode, clips, args.images)
                audit.append(dict(base=name,mode=mode,rule=rule,original_candidate_sources=sources))
                clips[rule] = clip
            scores = {a:episode(clip) for a,clip in clips.items()}
            for arm,r in scores.items():
                r['extra_brake'] = (int(r['brake_ticks'] >= scores['direct']['brake_ticks']+6)
                                     if mode=='parallel' and scores['direct']['safe'] else None)
                findings.append(dict(base=name,mode=mode,arm=arm,**r))
            metrics[mode] = scores
        groups.append(metrics)
    n = len(groups)
    ids = np.random.default_rng(1).integers(n,size=(20000,n))
    summary = {mode:{a:summarize(groups,mode,a) for a in ARMS} for mode in ('all',*MODES)}
    eligible = [g for g in groups if g['parallel']['direct']['safe']]
    for a in ARMS:
        summary['parallel'][a]['extra_brake_count'] = sum(g['parallel'][a]['extra_brake'] for g in eligible)
    contrasts = {rule:{mode:{k:paired(groups,mode,k,'rolling',rule,ids)
                              for k in ('collided','safe','progress_m','brake_s')} for mode in summary} for rule in RULES}
    discordance = {}
    for rule in RULES:
        discordance[rule] = {}
        for m in MODES:
            pairs = [(g[m][rule]['collided'],g[m]['rolling']['collided']) for g in groups]
            discordance[rule][m] = dict(rolling_avoids=pairs.count((1,0)),rolling_adds=pairs.count((0,1)),
                                         both=pairs.count((1,1)),neither=pairs.count((0,0)))
    result = dict(bases=n,new_rollouts=len(audit),summary=summary,contrasts=contrasts,
                  discordance=discordance,parallel_direct_safe=len(eligible),
                  replayed_decisions=sum(len(r['choices']) for r in findings if r['arm'] in RULES),
                  shared_candidate_updates=sum(len(a['original_candidate_sources']) for a in audit))
    write(out/'comparison.json',result)
    write(out/'audit.json',audit)
    write(out/'episodes.json',findings)
    fields = ['base','mode','arm','collided','safe','clearance_m','progress_m','brake_s','stationary_s',
              'first_collision_s','first_choice','switches','extra_brake']
    with (out/'episodes.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(findings)
    print('VERIFIED',n,'BASES,',len(audit),'NEW PHYSICAL ROLLOUTS,',result['replayed_decisions'],'RULE DECISIONS',flush=True)


if __name__ == '__main__':
    main()
