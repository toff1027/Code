"""Lock a feature configuration on validation, then replay fixed CARLA candidates."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from calibration import fit_platt
from evaluate_ablation import frozen_archive, load_physics, selection_rows, summarize_choices
from feature_model import MODALITIES
from fit import evaluation_rows, read, summarize, write
from safety_policy import calibrate, select
from state_model import ACTIONS
from train_features import load_model, prepared, run_model, sha


def rank_valid(models, seeds, modalities):
    def key(arm):
        results = [models[str(seed)][arm] for seed in seeds]
        def avg(group, section, metric):
            return float(np.mean([r[group][section][metric] for r in results]))
        return (avg('gated', 'all', 'collisions'), -avg('gated', 'all', 'safe'),
                -avg('gated', 'parallel', 'progress_m'), avg('prediction', 'all', 'ade_m'),
                len(MODALITIES[arm]), modalities.index(arm))
    return sorted(modalities, key=key)


@torch.no_grad()
def evaluation(model, items, batch, physics, cfg):
    outputs = run_model(model, batch)
    groups = [r['group'] for r in items]
    labels = 1 - batch['safe']
    risk = calibrate(outputs['risk'].sigmoid().clamp(1e-6, 1 - 1e-6).logit(), cfg)
    raw = evaluation_rows(outputs, batch, items)
    raw_choice = outputs['scores'].argmax(-1)
    gated_choice = select(outputs['scores'], risk, cfg['threshold'])
    choices = dict(raw=selection_rows(groups, ACTIONS, raw_choice, physics),
                   gated=selection_rows(groups, ACTIONS, gated_choice, physics, risk, cfg['threshold']))
    for policy, rows in choices.items():
        before = {r['base']: r for r in rows if r['phase'] == 'before' and r['mode'] == 'parallel'}
        for row in rows:
            if row['phase'] == 'before' and row['mode'] == 'cutin':
                assert row['choice'] == before[row['base']]['choice']
    return dict(prediction=summarize(raw), calibrated_risk_brier=float((risk-labels).square().mean()),
                **{k:summarize_choices(v) for k,v in choices.items()}), choices


def models_for_run(args, protocol, train_data):
    records = {}
    for seed in protocol['seeds']:
        seed_dir = args.root / f'seed_{seed}'
        training = read(seed_dir / 'training.json')
        assert training['seed'] == seed and training['split_counts'] == train_data['counts']
        baseline = args.state_reference / f'seed_{seed}' / 'joint.pt'
        prior = torch.load(baseline, map_location='cpu', weights_only=True)
        records[str(seed)] = {}
        for mode in protocol['modalities']:
            path = seed_dir / f'{mode}.pt'
            meta = training['models'][mode]
            assert sha(path) == meta['sha256']
            model, ckpt = load_model(path)
            assert ckpt['seed'] == seed and ckpt['modality'] == mode
            assert ckpt['epoch'] == meta['epoch'] and ckpt['validation_loss'] == meta['validation_loss']
            assert len(meta['epochs']) == protocol['epochs']
            max_diff = None
            if mode == 'state':
                assert prior['epoch'] == ckpt['epoch']
                assert abs(prior['validation'] - ckpt['validation_loss']) <= 1e-5
                assert prior['state'].keys() == ckpt['state'].keys()
                max_diff = max(float((prior['state'][k].float() - v.float()).abs().max())
                               for k, v in ckpt['state'].items())
                assert max_diff <= 1e-5, (seed, max_diff)
            summary = {k:v for k,v in meta.items() if k != 'epochs'}
            records[str(seed)][mode] = (model, dict(**summary, state_reference_parameter_delta=max_diff))
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('archive', type=Path)
    p.add_argument('cache', type=Path)
    p.add_argument('state_reference', type=Path)
    p.add_argument('--lock-only', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    protocol = read(args.root / 'protocol.json')
    data, batches = prepared(args.archive, args.cache, protocol)
    archive = frozen_archive(args.archive, protocol, data)
    assert archive['physics_archive_sha256'] == protocol['physics_archive_sha256']
    models = models_for_run(args, protocol, archive)
    val_items, val = data['validation'], batches['validation']
    config_path = args.root / 'selection_lock.json'
    if args.lock_only:
        val_physics = load_physics(args.archive / 'data', {r['group']: ACTIONS for r in val_items}, protocol)
        configs, metrics = {}, {}
        for seed, modes in models.items():
            configs[seed], metrics[seed] = {}, {}
            for mode, (model, info) in modes.items():
                with torch.no_grad():
                    logits = run_model(model, val)['risk']
                cfg = fit_platt(logits, 1 - val['safe'])
                cfg.update(threshold=protocol['risk_threshold'], weight_sha256=info['sha256'])
                configs[seed][mode] = cfg
                metrics[seed][mode], _ = evaluation(model, val_items, val, val_physics, cfg)
        ranking = rank_valid(metrics, protocol['seeds'], protocol['modalities'])
        feature_arm = next(mode for mode in ranking if mode != 'state')
        write(config_path, dict(validation_ranking=ranking, closed_loop_seed=1,
                                closed_loop_arms=['state', feature_arm], calibration=configs, validation=metrics))
        print('LOCKED_ON_VALIDATION', ranking, 'closed loop state and', feature_arm, flush=True)
        return

    lock = read(config_path)
    ranking = rank_valid(lock['validation'], protocol['seeds'], protocol['modalities'])
    assert ranking == lock['validation_ranking']
    items, test = data['test'], batches['test']
    test_physics = load_physics(args.archive / 'data', {r['group']: ACTIONS for r in items}, protocol)
    all_metrics, decisions = {}, []
    for seed, modes in models.items():
        all_metrics[seed] = {}
        for mode, (model, info) in modes.items():
            cfg = lock['calibration'][seed][mode]
            assert cfg['weight_sha256'] == info['sha256'] and cfg['threshold'] == protocol['risk_threshold']
            summary, rows = evaluation(model, items, test, test_physics, cfg)
            all_metrics[seed][mode] = dict(training=info, **summary)
            decisions.extend(dict(seed=int(seed), modality=mode, policy=policy, **row)
                             for policy, values in rows.items() for row in values)
        print('VERIFIED seed', seed, flush=True)
    assert len(decisions) == len(models) * len(protocol['modalities']) * len(items) * 2
    write(args.root / 'comparison.json', dict(archive=archive, features=protocol['feature_sha256'],
                                              selection_lock_sha256=sha(config_path), test=all_metrics))
    with (args.root / 'decisions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)


if __name__ == '__main__':
    main()
