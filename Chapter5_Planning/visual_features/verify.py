"""Verify cache shape, action conditioning, time alignment and training-data joins."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cache import VisualFeatureCache


def read(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cache', type=Path)
    p.add_argument('archive', type=Path)
    args = p.parse_args()
    manifest = read(args.cache / 'alignment.json')
    schema = read(args.cache / 'feature_schema.json')
    if schema['image_times_s'] != [-1., -.75, -.5, -.25, 0.] or schema['world_times_s'] != [.5, 1., 1.5, 2., 2.5]:
        raise ValueError('Feature time grid mismatch')
    cache = VisualFeatureCache(args.cache)
    expected_groups = manifest['groups']
    assert cache.group_ids == tuple(r['group'] for r in expected_groups)
    assert tuple(cache.observation_ids) == tuple(manifest['observations'])
    assert cache.candidate_names == tuple(manifest['candidate_names']) == ('official', 'slower', 'brake')
    actual = read(args.archive / 'results/scores.json')
    split_samples = {}
    for split, count in manifest['split_counts'].items():
        expected = [r['group'] for r in expected_groups if r['split'] == split]
        assert expected == [r['group'] for r in actual[split]['rows']] and len(expected) == count
        batch = cache.batch(expected)
        vision, world = batch['vision'], batch['world_candidates']
        assert vision.shape[:2] == (count, 5) and vision.shape[3] == 4
        assert world.shape[:3] == (count, 3, 5) and vision.shape[-1] == world.shape[-1]
        assert np.isfinite(vision).all() and np.isfinite(world).all()
        split_samples[split] = dict(groups=count, observations=len({cache.group_index[g] for g in expected}),
                                    vision_batch_shape=list(vision.shape), world_batch_shape=list(world.shape))
    for r in expected_groups:
        index = cache.group_index[r['group']]
        assert cache.observation_ids[index] == r['observation']
        assert [f['time_s'] for f in r['camera']] == schema['image_times_s']
    for value in cache.features.values():
        assert np.isfinite(value).all()
    vision = cache.features['vision'].astype(np.float32)
    world = cache.features['world_candidates'].astype(np.float32)
    nav = cache.features['world_navigation']
    assert nav.shape == (len(vision), 5, vision.shape[-1])
    assert cache.features['world_actions'].shape == (len(vision), 4, 5, 3)
    assert cache.features['world_latents'].shape[:3] == (len(vision), 3, 5)
    vision_change = np.abs(vision[:, -1] - vision[:, 0]).mean(axis=(1, 2, 3))
    world_change = np.abs(world[:, 0] - world[:, 2]).mean(axis=(1, 2))
    assert (vision_change > 0).all() and (world_change > 0).all()
    archive_hash = hashlib.sha256((args.cache / 'feature_cache.npz').read_bytes()).hexdigest()
    result = dict(splits=split_samples, first_last_vision_median_abs=float(np.median(vision_change)),
                  official_brake_world_median_abs=float(np.median(world_change)),
                  visual_frames_checked=manifest['camera_rows_checked'],
                  observed_groups=len(expected_groups), unique_observations=len(vision),
                  paired_observations_shared=manifest['before_fork_image_pairs']//5,
                  physical_labels_checked=manifest['physical_labels_checked'], sha256=archive_hash)
    (args.cache/'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print('VERIFIED', result, flush=True)


if __name__ == '__main__':
    main()
