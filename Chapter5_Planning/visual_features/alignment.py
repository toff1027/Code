"""Audit matched archives and construct a manifest of decision-time observations."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from check_pairs import ACTIONS, MIN_CLEARANCE, pre_state_error


SPLITS = ('train', 'validation', 'test')
CAMERA_STEPS = (-20, -15, -10, -5, 0)
CAMERA_SHAPE = (512, 1024, 3)
DT = .05
SOURCE_HASH = 'a2dfdaa480d9717a45b16f77ac0f446c7944ded799279964b562cd0dbcaefbdb'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def label_match(clip, expected):
    assert all(event['step'] > 0 for event in clip['collisions'])
    rows = clip['rows']
    assert [r['step'] for r in rows] == list(range(-20, 51))
    assert [r['frame'] - rows[0]['frame'] for r in rows] == list(range(71))
    post = rows[20:]
    clearance = min(r['clearance'] for r in post)
    progress = post[-1]['route_s'] - post[0]['route_s']
    collided = bool(clip['collisions'])
    assert (collided, clearance, progress, not collided and clearance >= MIN_CLEARANCE) == (
        expected['collided'], expected['clearance'], expected['progress'], expected['safe'])
    for i in (30, 40, 50, 60, 70):
        assert rows[i]['time'] == (i - 20) * DT


def forward_archive(archive):
    protocol = read(archive / 'protocol.json')
    labels = read(archive / 'results/scores.json')
    base_splits = {v['id']: v['split'] for v in protocol['bases']}
    rows, source = {}, {}
    split_bases = {}
    max_error = {k: 0. for k in ('position_m', 'velocity_mps', 'yaw_deg')}
    for split in SPLITS:
        split_bases[split] = []
        for item in labels[split]['rows']:
            group = item['group']
            base, phase, mode = group.split('/')
            assert split == base_splits[base] and group not in rows
            assert (item['base'], item['phase'], item['mode']) == (base, phase, int(mode == 'cutin'))
            split_bases[split].append(base)
            folder = Path('data') / group
            plan_path = folder / 'plan.json'
            bundle = read(archive / plan_path)
            source[str(plan_path)] = sha(archive / plan_path)
            assert list(bundle['candidates']) == list(ACTIONS)
            assert np.asarray(bundle['target_points']).shape == (2, 2)
            for plan in bundle['candidates'].values():
                assert np.asarray(plan).shape == (10, 2) and np.isfinite(plan).all()
            clips = {}
            for action in ACTIONS:
                clip_path = folder / action / 'clip.json'
                source[str(clip_path)] = sha(archive / clip_path)
                clip = clips[action] = read(archive / clip_path)
                assert clip['action'] == action and clip['kind'] == mode and clip['map'].endswith('/Town03')
                label_match(clip, item['outcomes'][action])
            for key, value in pre_state_error(clips).items():
                max_error[key] = max(max_error[key], value)
            history = [r for r in clips['official']['rows'][:21] if 'rgb' in r]
            assert tuple(r['step'] for r in history) == CAMERA_STEPS
            anchor = history[-1]['frame']
            cameras = []
            for row in history:
                assert row['frame'] == anchor + row['step']
                assert row['time'] == row['step'] * DT
                assert row['rgb'] == f"rgb_{row['step'] + 20:03d}.jpg"
                relative = folder / 'official' / row['rgb']
                image = cv2.imread(str(archive / relative), cv2.IMREAD_COLOR)
                assert image is not None and image.shape == CAMERA_SHAPE, relative
                cameras.append(dict(path=str(relative), sha256=sha(archive / relative),
                                    frame=row['frame'], step=row['step'], time_s=row['time'],
                                    vx=row['ego']['vx'], vy=row['ego']['vy'], yaw_deg=row['ego']['yaw']))

            # An observable history is identical before the maneuver branches.
            canonical = f'{base}/before/parallel' if phase == 'before' else group
            rows[group] = dict(group=group, base=base, split=split, observation=canonical,
                               plan=str(plan_path), camera=cameras)
    fingerprint = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    assert fingerprint == SOURCE_HASH, fingerprint
    assert max(max_error.values()) <= 1e-4
    assert [len(set(split_bases[s])) for s in SPLITS] == [18, 8, 10]
    counts = {s: sum(v['split'] == s for v in rows.values()) for s in SPLITS}
    assert list(counts.values()) == [72, 32, 40]
    assert sum(map(len, map(set, split_bases.values()))) == len(set().union(*map(set, split_bases.values())))

    matching_bytes = []
    for v in rows.values():
        shared = rows[v['observation']]
        assert v['split'] == shared['split']
        if v is not shared:
            assert read(archive / v['plan']) == read(archive / shared['plan'])
            for x, y in zip(v['camera'], shared['camera']):
                assert (x['step'], x['vx'], x['vy'], x['yaw_deg']) == (y['step'], y['vx'], y['vy'], y['yaw_deg'])
                matching_bytes.append(x['sha256'] == y['sha256'])
    observations = [r['group'] for r in rows.values() if r['group'] == r['observation']]
    assert len(matching_bytes) == 180 and len(observations) == 108

    return dict(archive_sha256=fingerprint, candidate_names=list(ACTIONS), groups=list(rows.values()),
                observations=observations, split_counts=counts,
                split_bases={s: sorted(set(v)) for s, v in split_bases.items()},
                camera_rows_checked=len(rows)*len(CAMERA_STEPS),
                canonical_camera_rows=len(observations)*len(CAMERA_STEPS),
                physical_labels_checked=len(rows)*len(ACTIONS), maximum_prefix_error=max_error,
                before_fork_image_pairs=len(matching_bytes), before_fork_byte_identical=sum(matching_bytes))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = forward_archive(args.archive)
    write(args.output, data)
    print('ALIGNMENT_DONE', data['split_counts'], data['camera_rows_checked'], 'frames', flush=True)


if __name__ == '__main__':
    main()
