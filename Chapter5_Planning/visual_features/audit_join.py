"""Check imported cache alignment and a real training minibatch on CPU."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from cache import VisualFeatureCache
from fit import batch, build, forward, loss, read
from state_model import TrainedJointModel


def validate_world_inputs(cache, manifest, archive):
    errors = []
    for item in manifest['groups']:
        index = cache.group_index[item['group']]
        if item['group'] != item['observation']:
            continue
        plan = read(archive / item['plan'])['candidates']
        actions = cache.features['world_actions'][index, :3]
        for name, strides in zip(cache.candidate_names, actions):
            yaw = 0.
            x, y = 0., 0.
            positions = []
            for dx, dy, turn in strides:
                c, s = math.cos(yaw), math.sin(yaw)
                x += dx * c - dy * s
                y += dx * s + dy * c
                yaw += turn
                positions.append((x, y))
            errors.append(float(np.max(np.abs(np.asarray(positions) - np.asarray(plan[name])[1::2]))))
        old, now = item['camera'][-2:]
        dt = now['time_s'] - old['time_s']
        before, current = [math.hypot(r['vx'], r['vy']) for r in (old, now)]
        yaw_diff = math.radians((now['yaw_deg'] - old['yaw_deg'] + 180) % 360 - 180)
        yaw_rate = yaw_diff / dt
        expected = np.array([current, (current - before) / dt, current * yaw_rate, yaw_rate])
        np.testing.assert_allclose(cache.features['world_ego_state'][index], expected, atol=1e-5, rtol=0)
    assert len(errors) == 324 and max(errors) < 1e-5
    return max(errors)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cache', type=Path)
    p.add_argument('archive', type=Path)
    args = p.parse_args()
    torch.manual_seed(1)
    torch.set_num_threads(1)
    manifest = read(args.cache / 'alignment.json')
    verification = read(args.cache / 'verification.json')
    cache = VisualFeatureCache(args.cache)
    dataset = build(args.archive)
    for split, rows in dataset.items():
        expected = [item['group'] for item in manifest['groups'] if item['split'] == split]
        assert [r['group'] for r in rows] == expected
        assert all(len(cache.batch(expected, keys=(key,))[key]) == len(rows)
                   for key in ('vision', 'world_candidates'))
    world_error = validate_world_inputs(cache, manifest, args.archive)
    rows = dataset['train'][:18]
    data = batch(rows)
    features = cache.batch([r['group'] for r in rows])
    vision = torch.from_numpy(features['vision']).mean(dim=(1, 2, 3))
    world = torch.from_numpy(features['world_candidates']).mean(dim=(1, 2))
    def adapter(feature):
        return torch.nn.Sequential(torch.nn.LayerNorm(feature.shape[-1]),
                                   torch.nn.Linear(feature.shape[-1], data['context'].shape[-1]))
    visual_adapter, world_adapter = adapter(vision), adapter(world)
    trial = dict(data, context=data['context'] + .1 * (visual_adapter(vision) + world_adapter(world)))
    model = TrainedJointModel()
    output = forward(model, trial)
    assert output['scores'].shape == (len(rows), 3)
    value = loss(output, data, 'joint', planning_only=True)
    value.backward()
    modules = dict(vision=visual_adapter, world=world_adapter, intent=model.intent,
                   response=model.response, planning=model.planning)
    grads = {key: float(sum(p.grad.square().sum() for p in module.parameters()
                            if p.grad is not None).sqrt()) for key, module in modules.items()}
    assert all(math.isfinite(v) and v > 0 for v in grads.values())
    print(json.dumps(dict(groups_checked={s: len(rows) for s, rows in dataset.items()},
                          world_candidate_roundtrip_max_m=world_error, batch_size=len(rows),
                          score_shape=list(output['scores'].shape), loss=float(value.detach()),
                          gradients=grads, feature_cache_sha256=verification['sha256']),
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
