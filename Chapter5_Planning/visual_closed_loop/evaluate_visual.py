"""Audit inputs and decisions, then measure paired 4-second closed-loop outcomes."""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from analyze import episode, paired, summarize, write
from check_pairs import pre_state_error
from closed_policy import ARMS, ClosedPolicy, digest, load_locked, read
from evaluate_guarded import audit


MODES = ('parallel', 'cutin')


def image_match(location, rows, expected):
    import cv2
    assert len(rows) == len(expected) == 5
    for row, checksum in zip(rows, expected):
        image = cv2.imread(str(location / row['rgb']), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        assert hashlib.sha256(rgb.tobytes()).hexdigest() == checksum, (location, row['step'])


def policy_replay(models, configs, protocol, arm, events, rows):
    maximum = 0.
    choices = Counter()
    for event in events:
        saved = event['decision']
        index = event['step']
        bundle = event['bundle']
        policy = ClosedPolicy(arm, lambda _: saved['lane_heading_rad'], models, configs,
                              protocol['common_brake_floor_s'])
        restored = policy.decide_bundle(rows[index:index+21], bundle)
        assert restored.keys() == saved.keys()
        for key, value in restored.items():
            other = saved[key]
            if isinstance(value, (float, list)):
                maximum = max(maximum, float(np.abs(np.asarray(value) - np.asarray(other)).max()))
            else:
                assert value == other, (arm, index, key, value, other)
        choices['ttc_override'] += int(saved['override'])
        choices['risk_fallback'] += int(saved.get('fallback', False))
        choices['learned'] += int('scores' in saved)
    return maximum, dict(choices)


def bootstrap_stratified(groups):
    rng = np.random.default_rng(1)
    samples = []
    offset = 0
    for items in groups.values():
        n = len(items)
        samples.append(rng.integers(n, size=(20000,n)) + offset)
        offset += n
    return np.hstack(samples)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--images', action='store_true')
    args = p.parse_args()
    root = args.root
    protocol = read(root/'protocol.json')
    assert tuple(protocol['arms']) == ARMS
    torch.set_num_threads(1)
    models, configs = load_locked(root/'locked', protocol)
    provenance = read(root/'weights.json')
    assert provenance['training'] == {k: configs[k]['weight_sha256'] for k in models}
    assert provenance['model_provenance'] == digest(root/'model_hashes.txt')
    groups, records, audits = {}, [], []
    counts = Counter()
    numeric, decisions, shared, generated = 0., 0, 0, 0
    for conf in protocol['test']:
        base = root/'data/test'/conf['id']
        initial = read(base/'plan.json')
        aligned = {}
        group = {}
        for mode in MODES:
            refs = {}
            group[mode] = {}
            for arm in ARMS:
                location = base/mode/arm
                clip = read(location/'clip.json')
                origin = audit(clip, location, refs, initial, args.images, expected_map=conf['town'])
                aligned[mode,arm] = clip
                refs[arm] = clip
                audits.append(dict(base=conf['id'], town=conf['town'], mode=mode, arm=arm, **origin))
                counts['reused' if origin['reused'] else 'physical'] += 1
                shared += len(origin['shared'])
                maximum, stats = policy_replay(models, configs, protocol, arm, clip['decisions'], clip['rows'])
                numeric = max(numeric, maximum)
                for event in clip['decisions']:
                    index = event['step']
                    saved = event['bundle']['observed_rgb_sha256']
                    assert len(saved) == 5 and all(len(h) == 64 for h in saved)
                    new_input = not origin['reused'] and (
                        (index == 0 and mode == 'parallel' and arm == ARMS[0]) or
                        (index > 0 and str(index) not in origin['shared']))
                    if new_input:
                        generated += 1
                        if args.images:
                            image_match(location, clip['rows'][index:index+21:5], saved)
                decisions += len(clip['decisions'])
                metrics = episode(clip)
                group[mode][arm] = metrics
                records.append(dict(base=conf['id'], town=conf['town'], stratum=conf['stratum'], mode=mode,
                                    arm=arm, **stats, **metrics))
        assert max(pre_state_error(aligned).values()) <= 1e-4
        for arm in ARMS:
            assert aligned['parallel', arm]['decisions'][0]['decision'] == aligned['cutin', arm]['decisions'][0]['decision']
        groups.setdefault((conf['town'], conf['stratum']), []).append(group)
    all_cases = [g for subgroup in groups.values() for g in subgroup]
    n = len(all_cases)
    assert decisions == n * len(MODES) * len(ARMS) * 8 and numeric < 1e-4
    samples = bootstrap_stratified(groups)
    towers = [('all', all_cases)]
    for town in sorted({t for t, _ in groups}):
        towers.append((town, [g for (t, _), sub in groups.items() if t == town for g in sub]))
    summaries = {label:{mode:{arm:summarize(items, mode, arm) for arm in ARMS} for mode in MODES}
                 for label, items in towers}
    contrasts = [('both', a) for a in ARMS if a != 'both']
    contrasts.append(('official_guarded','official'))
    differences = {a+'-'+b:{mode:{k:paired(all_cases, mode, k, a, b, samples)
                                 for k in ('collided', 'safe', 'progress_m','brake_s')}
                            for mode in MODES} for a,b in contrasts}
    discordance = {}
    for a,b in contrasts:
        discordance[a+'-'+b] = {}
        for m in MODES:
            rows = [g[m] for g in all_cases]
            counts_diff = {}
            for k in ('collided', 'safe'):
                changed = Counter((x[a][k], x[b][k]) for x in rows)
                counts_diff[k] = dict(first_only=changed[(1,0)], second_only=changed[(0,1)])
            discordance[a+'-'+b][m] = counts_diff
    out = root/'results'
    out.mkdir(exist_ok=True)
    write(out/'comparison.json', dict(bases=n, counts=dict(counts), summary=summaries, contrasts=differences,
                                     discordance=discordance, replayed=decisions, max_numeric_error=numeric,
                                     shared_updates=shared, generated_feature_bundles=generated))
    write(out/'audit.json', audits)
    write(out/'episodes.json', records)
    if args.images:
        write(out/'image_audit.json', dict(generated_feature_bundles=generated, verified_rgb_references=generated*5))
    cols = ['base','town','stratum','mode','arm','collided','safe','clearance_m','progress_m',
            'brake_s','stationary_s','first_collision_s','first_choice','ttc_override','risk_fallback','learned']
    with (out/'episodes.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=cols, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    print('VERIFIED', n, dict(counts), decisions, 'decisions;', generated, 'feature bundles;', 'error', numeric, flush=True)


if __name__ == '__main__':
    main()
