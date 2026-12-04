"""Audit physics episodes, compare policies on paired configurations and resample by base."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from check_pairs import pre_state_error, LIMITS

ARMS = ('direct', 'once', 'rolling')
MODES = ('parallel', 'cutin')
DT = .05


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))


def episode(clip):
    rows = clip['rows']
    post = rows[20:]
    controls = [r['control'] for r in post[:-1]]
    events = [e for e in clip['collisions'] if e['step'] > 0]
    clearance = min(r['clearance'] for r in post)
    choices = [e['decision']['choice'] for e in clip['decisions']]
    return dict(
        collided=int(bool(events)), safe=int(not events and clearance >= .5),
        clearance_m=clearance, progress_m=post[-1]['route_s'] - post[0]['route_s'],
        brake_ticks=sum(c[2] >= .5 for c in controls),
        brake_s=DT*sum(c[2] >= .5 for c in controls),
        stationary_s=DT*sum(math.hypot(r['ego']['vx'], r['ego']['vy']) < .5 for r in post[:-1]),
        switches=sum(x != y for x, y in zip(choices, choices[1:])),
        first_collision_s=min((e['step']*DT for e in events), default=None),
        first_choice=choices[0], choices=choices,
        cutin_p=[e['decision'].get('cutin_probability') for e in clip['decisions']],
        collision_objects=sorted({e['other'] for e in events}))


def audit(base, clips, *, images):
    issues = []
    initial = read(base/'plan.json')
    first_scores = []
    for (mode, arm), clip in clips.items():
        rows, decisions = clip['rows'], clip['decisions']
        assert [r['step'] for r in rows] == list(range(-20, 81))
        assert [r['frame']-rows[0]['frame'] for r in rows] == list(range(101))
        assert [e['step'] for e in decisions] == list(range(0, 80, 10))
        assert decisions[0]['bundle'] == initial
        assert clip['action'] == arm and clip['kind'] == mode
        assert clip['map'].split('/')[-1] == 'Town03'
        pics = [r for r in rows if 'rgb' in r]
        assert [r['step'] for r in pics] == list(range(-20, 81, 5))
        if images:
            assert all((base/mode/arm/r['rgb']).stat().st_size > 0 for r in pics)
        choices = [e['decision']['choice'] for e in decisions]
        assert set(choices) <= {'official', 'slower', 'brake'}
        if arm == 'direct':
            assert choices == ['official'] * 8
        else:
            first_scores.append(decisions[0]['decision'])
        if arm == 'once':
            assert choices == [choices[0]] * 8
        if any(e['step'] <= 0 for e in clip['collisions']):
            issues.append(f'{mode}/{arm}: pre-decision collision')
    error = pre_state_error(clips)
    warm = {mode: pre_state_error({arm: {'rows': clips[mode, arm]['rows'][20:31]}
                                   for arm in ('once', 'rolling')}) for mode in MODES}
    if len({s['choice'] for s in first_scores}) > 1:
        issues.append('initial risk choices differ')
    for name, errors in [('initial', error), *warm.items()]:
        if any(errors[k] > v for k, v in LIMITS.items()):
            issues.append(f'{name}: physical prefix mismatch')
    first_refresh_delta = {}
    for mode in MODES:
        once, rolling = (clips[mode, a]['decisions'][1]['bundle']['candidates'] for a in ('once', 'rolling'))
        first_refresh_delta[mode] = max(float(np.linalg.norm(np.array(points)-rolling[k], axis=1).max())
                                        for k, points in once.items())
    return dict(base=base.name, reasons=issues, initial_error=error, first_half_s_error=warm,
                first_refresh_plan_max_delta_m=first_refresh_delta,
                initial_p_spread=float(np.ptp([s['cutin_probability'] for s in first_scores])))


def summarize(groups, mode, arm):
    rows = [g[m][arm] for g in groups for m in (MODES if mode == 'all' else [mode])]
    return dict(n=len(rows), collisions=sum(r['collided'] for r in rows), safe=sum(r['safe'] for r in rows),
                **{k:float(np.mean([r[k] for r in rows])) for k in
                   ('progress_m', 'brake_s', 'clearance_m', 'stationary_s', 'switches')})


def paired(groups, mode, metric, treatment, reference, indices):
    per_base = np.array([np.mean([g[m][treatment][metric]-g[m][reference][metric]
                                  for m in (MODES if mode=='all' else [mode])]) for g in groups])
    values = np.quantile(per_base[indices].mean(1), [.025, .975])
    return {'difference':float(per_base.mean()), 'ci95':values.tolist()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--images', action='store_true')
    args = p.parse_args()
    root = args.root.resolve()
    protocol = read(root/'protocol.json')
    out = root/'results'
    out.mkdir(exist_ok=True)
    groups, audits, all_rows = [], [], []
    for conf in protocol['bases']:
        base = root/'data'/conf['id']
        clips = {(m, a): read(base/m/a/'clip.json') for m in MODES for a in ARMS}
        check = audit(base, clips, images=args.images)
        audits.append(check)
        group = {m:{a:episode(clips[m,a]) for a in ARMS} for m in MODES}
        for m in MODES:
            for a in ARMS:
                row = group[m][a]
                row['extra_brake'] = (int(row['brake_ticks'] >= group[m]['direct']['brake_ticks']+6)
                                      if m=='parallel' and group[m]['direct']['safe'] else None)
                all_rows.append(dict(base=base.name, site=clips[m,a]['site'], mode=m, arm=a,
                                     valid=not check['reasons'], **row))
        if not check['reasons']:
            groups.append(group)
    write(out/'audit.json', audits)
    write(out/'episodes.json', all_rows)
    compact = ['base','site','mode','arm','valid','collided','safe','clearance_m','progress_m','brake_s','stationary_s',
               'extra_brake','first_collision_s','first_choice','switches']
    with (out/'episodes.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=compact, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(all_rows)
    if not groups:
        raise ValueError('Every paired base failed quality controls')
    n = len(groups)
    rng = np.random.default_rng(1)
    indices = rng.integers(n, size=(20000,n))
    summary = {m:{a:summarize(groups,m,a) for a in ARMS} for m in ('all', *MODES)}
    contrasts = {}
    for tr, ref in [('rolling','direct'),('rolling','once'),('once','direct')]:
        contrasts[tr+'-'+ref] = {m:{k:paired(groups,m,k,tr,ref,indices)
                                     for k in ('collided','safe','progress_m','brake_s')} for m in summary}
    eligible = [g for g in groups if g['parallel']['direct']['safe']]
    extra = {a:sum(g['parallel'][a]['extra_brake'] for g in eligible) for a in ARMS}
    extra_diff = None
    if eligible:
        sub = rng.integers(len(eligible), size=(20000,len(eligible)))
        extra_diff = paired(eligible,'parallel','extra_brake','rolling','once',sub)
    behavior = {}
    for m in MODES:
        rows = [g[m]['rolling'] for g in groups]
        hesitant = [r for r in rows if r['first_choice'] != 'official']
        behavior[m] = dict(start_conservative=len(hesitant),ever_resume=sum('official' in r['choices'][1:] for r in hesitant),
                           switched=sum(r['switches']>0 for r in rows),cutin_p_mean=np.mean([r['cutin_p'] for r in rows],axis=0).tolist())
    discordance = {}
    for mode in MODES:
        discordance[mode] = {}
        for ref in ('once','direct'):
            pairs = [(g[mode][ref]['collided'],g[mode]['rolling']['collided']) for g in groups]
            discordance[mode][ref] = {'avoid':pairs.count((1,0)), 'introduce':pairs.count((0,1)),
                                      'both_collide':pairs.count((1,1)), 'both_clear':pairs.count((0,0))}
    result = dict(discordance=discordance,bases=n,planned_bases=len(protocol['bases']),rows=len(all_rows),summary=summary,contrasts=contrasts,
                  eligible_parallel=len(eligible),extra_brakes=extra,extra_difference=extra_diff,behavior=behavior)
    write(out/'comparison.json',result)
    print('VERIFIED',n,'/',len(protocol['bases']),'bases;',len(all_rows),'episodes', flush=True)


if __name__=='__main__':
    main()
