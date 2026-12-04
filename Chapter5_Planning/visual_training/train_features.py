"""Matched state, camera, world-feature and combined-feature training."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from cache import VisualFeatureCache
from feature_model import MODALITIES, VisualJointModel
from fit import INPUTS, batch, build, loss, read, write
from state_model import ACTIONS


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepared(archive, directory, protocol):
    assert all(sha(archive / name) == value for name, value in protocol['archive_sha256'].items())
    assert sha(directory / 'feature_cache.npz') == protocol['feature_sha256']
    data = build(archive)
    cache = VisualFeatureCache(directory)
    keys = tuple(row['group'] for rows in data.values() for row in rows)
    assert keys == cache.group_ids
    assert cache.candidate_names == tuple(protocol['rank_candidates']) == ACTIONS
    align = read(directory / 'alignment.json')
    assert align['archive_sha256'] == protocol['physics_archive_sha256']
    examples = {}
    for split, rows in data.items():
        groups = [row['group'] for row in rows]
        feature = cache.batch(groups)
        # Mean pool spatial cells once. The adapters keep the temporal axis and world candidate order.
        examples[split] = dict(batch(rows),
                               vision=torch.from_numpy(feature['vision'].mean(axis=(2, 3))),
                               world_candidates=torch.from_numpy(feature['world_candidates']))
        b = examples[split]
        assert b['vision'].shape == (len(rows), 5, 896)
        assert b['world_candidates'].shape == (len(rows), 3, 5, 896)
        for i, row in enumerate(rows):
            reference = row['group'].replace('/before/cutin', '/before/parallel')
            if reference != row['group']:
                j = groups.index(reference)
                for key in ('vision', 'world_candidates'):
                    torch.testing.assert_close(b[key][i], b[key][j], atol=0, rtol=0)
    return data, examples


def run_model(model, samples):
    return model(**{key: samples[key] for key in (*INPUTS, *model.feature_keys)})


def load_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = VisualJointModel(checkpoint['modality']).eval()
    model.load_state_dict(checkpoint['state'])
    return model, checkpoint


def run_training(examples, dest, protocol, seed, modality):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 100)
    model = VisualJointModel(modality)
    train, val = examples['train'], examples['validation']
    optimizer_cfg = protocol['optimizer']
    opt = torch.optim.AdamW(model.parameters(), lr=optimizer_cfg['lr'],
                            weight_decay=optimizer_cfg['weight_decay'])
    best = float('inf')
    path = dest / f'{modality}.pt'
    track = []
    keys = tuple(k for k in train if k not in {'vision', 'world_candidates'} or k in model.feature_keys)
    for epoch in range(1, protocol['epochs'] + 1):
        model.train()
        losses = []
        for ids in torch.randperm(len(train['mode']), generator=g).split(protocol['batch_size']):
            sub = {key: train[key][ids] for key in keys}
            value = loss(run_model(model, sub), sub, 'joint')
            opt.zero_grad()
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), optimizer_cfg['max_gradient_norm'])
            opt.step()
            losses.append(float(value.detach()))
        model.eval()
        with torch.no_grad():
            validation = float(loss(run_model(model, val), val, 'joint'))
        assert np.isfinite(validation)
        track.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), validation_loss=validation))
        if validation < best:
            best = validation
            torch.save(dict(seed=seed, modality=modality, state=model.state_dict(),
                            epoch=epoch, validation_loss=best), path)
    model, checkpoint = load_model(path)
    loss(run_model(model, train), train, 'joint', planning_only=True).backward()
    norms = {}
    for name in ('intent', 'response', 'planning', 'vision', 'world'):
        module = getattr(model, name)
        if module is not None:
            norm = float(sum(p.grad.square().sum() for p in module.parameters() if p.grad is not None).sqrt())
            assert np.isfinite(norm) and norm > 0
            norms[name] = norm
    summary = dict(epoch=checkpoint['epoch'], validation_loss=best, sha256=sha(path), planning_grad=norms,
                   parameter_count=sum(p.numel() for p in model.parameters()))
    print('CHECKPOINT', seed, modality, summary['epoch'], round(best, 6), flush=True)
    return dict(**summary, epochs=track)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('archive', type=Path)
    p.add_argument('cache', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('protocol', type=Path)
    p.add_argument('--seed', type=int, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    protocol = read(args.protocol)
    assert args.seed in protocol['seeds'] and list(MODALITIES) == protocol['modalities']
    dataset, examples = prepared(args.archive, args.cache, protocol)
    args.dest.mkdir(parents=True, exist_ok=True)
    reports = {mode: run_training(examples, args.dest, protocol, args.seed, mode) for mode in MODALITIES}
    write(args.dest / 'training.json', dict(seed=args.seed,
          split_counts={key: len(v) for key, v in dataset.items()}, models=reports))


if __name__ == '__main__':
    main()
