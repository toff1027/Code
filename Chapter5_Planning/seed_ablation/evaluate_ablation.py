"""Audit frozen checkpoints and measure module effects on identical CARLA trajectories."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from calibration import fit_platt
from evaluate import predict
from fit import batch, build, evaluate, forward, read, summarize, write
from safety_policy import calibrate, select
from state_model import ACTIONS, VARIANTS, TrainedJointModel


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_archive(archive, protocol, rows):
    for path, expected in protocol['archive_sha256'].items():
        assert digest(archive / path) == expected, path
    manifest = {}
    split_bases = {}
    for split, items in rows.items():
        split_bases[split] = sorted({item['base'] for item in items})
        for item in items:
            root = Path('data') / item['group']
            for path in [root / 'plan.json', *(root / a / 'clip.json' for a in ACTIONS)]:
                manifest[str(path)] = digest(archive / path)
    assert sum(map(len, split_bases.values())) == len(set().union(*map(set, split_bases.values())))
    source_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return dict(split_bases=split_bases, counts={k: len(v) for k, v in rows.items()},
                physics_archive_sha256=source_hash, physics_archive_files=len(manifest))


def physical_outcome(path, protocol):
    clip = read(path)
    post = clip['rows'][20:]
    assert [r['step'] for r in post] == list(range(51))
    dt = post[1]['time'] - post[0]['time']
    collided = bool(clip['collisions'])
    clearance = min(r['clearance'] for r in post)
    return dict(collided=collided, clearance_m=clearance,
                safe=not collided and clearance >= protocol['min_clearance_m'],
                progress_m=post[-1]['route_s'] - post[0]['route_s'],
                brake_s=dt * sum(r['control'][2] >= protocol['brake_control_threshold'] for r in post[:-1]),
                low_speed_s=dt * sum(math.hypot(r['ego']['vx'], r['ego']['vy']) < protocol['low_speed_mps']
                                     for r in post[:-1]))


def load_physics(data, groups, protocol):
    return {group: {a: physical_outcome(data / group / a / 'clip.json', protocol) for a in actions}
            for group, actions in groups.items()}


@torch.no_grad()
def candidate_outputs(model, items):
    return forward(model, batch(items))


def policy_selection(outputs, cfg):
    risk = calibrate(outputs['risk'].sigmoid().clamp(1e-6, 1 - 1e-6).logit(), cfg)
    return risk, select(outputs['scores'], risk, cfg['threshold'])


def selection_rows(groups, names, choices, physics, risks=None, threshold=None):
    rows = []
    for i, (group, selected) in enumerate(zip(groups, choices.tolist())):
        base, phase, mode = group.split('/')
        action = names[selected]
        candidates = [physics[group][a] for a in names]
        passed = None if risks is None else int((risks[i, :len(names)] <= threshold).sum())
        rows.append(dict(group=group, base=base, phase=phase, mode=mode, choice=action,
                         covered=any(item['safe'] for item in candidates), risk_pass=passed,
                         **physics[group][action]))
    return rows


def summarize_choices(rows):
    groups = {'all': rows}
    for mode in ('parallel', 'cutin'):
        groups[mode] = [row for row in rows if row['mode'] == mode]
        for phase in ('before', 'after'):
            groups[f'{phase}_{mode}'] = [row for row in groups[mode] if row['phase'] == phase]
    return {name: dict(n=len(subset), covered=sum(r['covered'] for r in subset),
                       safe=sum(r['safe'] for r in subset), collisions=sum(r['collided'] for r in subset),
                       **{k: float(np.mean([r[k] for r in subset]))
                          for k in ('progress_m', 'brake_s', 'low_speed_s')})
            for name, subset in groups.items()}


def ablation(seed_dir, variant, training, dataset, physics, protocol):
    path = seed_dir / f'{variant}.pt'
    saved = training[variant]
    assert digest(path) == saved['sha256']
    ckpt = torch.load(path, weights_only=True, map_location='cpu')
    assert ckpt['variant'] == variant and ckpt['epoch'] == saved['epoch']
    model = TrainedJointModel(variant).eval()
    model.load_state_dict(ckpt['state'])
    validation, test = dataset['validation'], dataset['test']
    val = candidate_outputs(model, validation)
    cfg = fit_platt(val['risk'], 1 - batch(validation)['safe'])
    cfg['threshold'] = protocol['risk_threshold']
    out = candidate_outputs(model, test)
    risk, gated_idx = policy_selection(out, cfg)
    raw = evaluate(model, test)
    for a, b in zip(raw, saved['rows']):
        assert a['group'] == b['group'] and a['choice'] == b['choice']
        np.testing.assert_allclose([a['ade'], a['response_error'], a['p']],
                                   [b['ade'], b['response_error'], b['p']], atol=1e-5, rtol=1e-5)
    groups = [r['group'] for r in raw]
    rows = dict(raw=selection_rows(groups, ACTIONS, out['scores'].argmax(-1), physics),
                gated=selection_rows(groups, ACTIONS, gated_idx, physics, risk, cfg['threshold']))
    calibration = dict(calibration=cfg)
    if variant == 'joint':
        geometry = TrainedJointModel('geometric_rank').eval()
        geometry.load_state_dict(ckpt['state'])
        geometric = candidate_outputs(geometry, test)
        for key in ('future', 'p'):
            torch.testing.assert_close(geometric[key], out[key], atol=0, rtol=0)
        idx = select(geometric['scores'], risk, cfg['threshold'])
        rows['same_geometry'] = selection_rows(groups, ACTIONS, idx, physics, risk, cfg['threshold'])
        geometric_val = candidate_outputs(geometry, validation)
        geometric_cfg = fit_platt(geometric_val['risk'], 1 - batch(validation)['safe'])
        geometric_cfg['threshold'] = cfg['threshold']
        geometric_risk, idx = policy_selection(geometric, geometric_cfg)
        rows['same_geometry_risk'] = selection_rows(groups, ACTIONS, idx, physics, geometric_risk, cfg['threshold'])
        calibration['geometry_calibration'] = geometric_cfg
    test_labels = 1 - batch(test)['safe']
    metrics = dict(epoch=ckpt['epoch'], validation_loss=ckpt['validation'], sha256=saved['sha256'],
                   planning_grad=saved['planning_grad'], **calibration, prediction=summarize(raw),
                   calibrated_risk_brier=float((risk - test_labels).square().mean()),
                   choices={k: summarize_choices(v) for k, v in rows.items()})
    return metrics, rows, model


def expand_diagnostic(model, physical, plans, histories, cfg):
    groups = list(plans)
    names = tuple(next(iter(plans.values())))
    assert names[:len(ACTIONS)] == ACTIONS
    raw, score = zip(*(predict(model, histories[g], plans[g], ACTIONS, baseline_atol=3e-5,
                              baseline_rtol=1e-5) for g in groups))
    risk = calibrate(torch.stack(raw).sigmoid().clamp(1e-6, 1 - 1e-6).logit(), cfg)
    scores = torch.stack(score)
    rows = {}
    for name, library in [('original', ACTIONS), ('expanded', names)]:
        n = len(library)
        choice = select(scores[:, :n], risk[:, :n], cfg['threshold'])
        rows[name] = selection_rows(groups, library, choice, physical, risk, cfg['threshold'])
    return {k: summarize_choices(v) for k, v in rows.items()}, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('archive', type=Path)
    p.add_argument('diagnostic', type=Path)
    p.add_argument('root', type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    protocol = read(args.root / 'protocol.json')
    assert tuple(protocol['variants']) == VARIANTS and tuple(protocol['original_candidates']) == ACTIONS
    dataset = build(args.archive)
    archive = frozen_archive(args.archive, protocol, dataset)
    test_groups = {r['group']: ACTIONS for r in dataset['test']}
    physical = load_physics(args.archive / 'data', test_groups, protocol)
    diag_groups = {}
    for base in read(args.diagnostic / 'protocol.json')['bases']:
        assert base in archive['split_bases']['test']
        for phase in ('before', 'after'):
            for mode in ('cutin', 'parallel'):
                group = f'{base}/{phase}/{mode}'
                diag_groups[group] = read(args.diagnostic / 'data' / group / 'plan.json')['candidates']
    diag = load_physics(args.diagnostic / 'data', diag_groups, protocol)
    histories = {g: read(args.diagnostic / 'data' / g / 'official' / 'clip.json')['rows'][:21] for g in diag}
    all_metrics, selections = {}, []
    for seed in protocol['seeds']:
        seed_dir = args.root / f'seed_{seed}'
        training = read(seed_dir / 'results.json')
        assert training['splits'] == archive['counts']
        assert training['seed'] == seed and training['epochs'] == protocol['epochs']
        metrics = {}
        for variant in VARIANTS:
            result, rows, model = ablation(seed_dir, variant, training['models'], dataset, physical, protocol)
            metrics[variant] = result
            selections.extend(dict(seed=seed, model=variant, arm=arm, source='original_archive', **row)
                              for arm, values in rows.items() for row in values)
            if variant == 'joint':
                diag_result, diag_rows = expand_diagnostic(model, diag, diag_groups, histories, result['calibration'])
                original_choices = {row['group']: row['choice'] for row in rows['gated']}
                assert all(original_choices[row['group']] == row['choice'] for row in diag_rows['original'])
                selections.extend(dict(seed=seed, model=variant, arm=arm, source='task2_diagnostic', **row)
                                  for arm, values in diag_rows.items() for row in values)
        all_metrics[str(seed)] = dict(models=metrics, task2_diagnostic=diag_result)
        print('VERIFIED seed', seed, flush=True)
    assert len(selections) == len(protocol['seeds']) * (
        (2 * len(VARIANTS) + 2) * archive['counts']['test'] + 2 * len(diag))
    write(args.root / 'comparison.json', dict(archive=archive, seeds=all_metrics))
    with (args.root / 'decisions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(selections[0]))
        writer.writeheader()
        writer.writerows(selections)


if __name__ == '__main__':
    main()
