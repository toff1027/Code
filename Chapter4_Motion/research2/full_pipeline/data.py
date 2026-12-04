"""Load the immutable AV2 pilot and preserve its out-of-fold intent protocol."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

REQUIRED = ('hist', 'p0', 'v0', 'angle', 'agents', 'intent', 'future', 'valid', 'label')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_data(folder, config, max_train=0, max_val=0):
    folder = Path(folder)
    audit = json.loads((folder / 'audit.json').read_text())
    if 'out-of-fold' not in audit.get('intent_training', ''):
        raise ValueError('The input needs a documented out-of-fold training intent protocol')
    scenes = json.loads((folder / 'scenes.json').read_text())
    if {s['id'] for s in scenes['train']} & {s['id'] for s in scenes['val']}:
        raise ValueError('Train/validation scenes overlap')
    arrays = {}
    for split, limit in [('train', max_train), ('val', max_val)]:
        with np.load(folder / f'{split}.npz', allow_pickle=False) as source:
            arr = {key: source[key].copy() for key in REQUIRED}
        count, n, _, features = arr['hist'].shape
        if features != 9 or arr['future'].shape != (count, config.steps, n, 2):
            raise ValueError(f'{split}: incompatible history or prediction shape')
        if len(scenes[split]) != count or abs(audit['dt'] - config.dt) > 1e-8:
            raise ValueError(f'{split}: metadata mismatch')
        if arr['intent'].shape != (count, n, config.intent_classes):
            raise ValueError(f'{split}: intent schema mismatch')
        for key, value in arr.items():
            if not np.isfinite(value).all():
                raise ValueError(f'{split}/{key}: non-finite input')
        if not arr['agents'].any(1).all() or not arr['valid'].any((1, 2)).all():
            raise ValueError(f'{split}: empty scene')
        if np.any(arr['valid'] & ~arr['agents'][:, None]):
            raise ValueError(f'{split}: padded actor has future targets')
        if (arr['intent'] < 0).any():
            raise ValueError('Intent probabilities must be nonnegative')
        total = arr['intent'].sum(-1)[arr['agents']]
        if not np.all(np.isclose(total, 1, atol=1e-4) | np.isclose(total, 0)):
            raise ValueError('Intent probabilities must sum to one, or zero if missing')
        if limit:
            arr = {key: value[:limit] for key, value in arr.items()}
        arrays[split] = arr
    book = np.load(folder / 'codebook.npy', allow_pickle=False)
    provenance = {'input_directory': str(folder.resolve()), 'audit': audit,
                  'input_sha256': {name: sha256(folder / name) for name in
                                   ['train.npz', 'val.npz', 'codebook.npy', 'audit.json', 'scenes.json']},
                  'used_scenes': {s: len(a['hist']) for s, a in arrays.items()},
                  'scene_ids': {s: [r['id'] for r in scenes[s]][:len(arrays[s]['hist'])]
                                for s in ['train', 'val']}}
    return arrays, book, provenance


def tensor_batch(arr, index, device):
    return {key: torch.from_numpy(value[index]).to(device) for key, value in arr.items()}


def corrupt_conditions(batch, rate):
    """Training-only condition dropout / confident class substitution, no GT use."""
    if not 0 <= rate <= 1:
        raise ValueError('corruption rate must be in [0,1]')
    result = dict(batch)
    p = batch['intent'].clone()
    affected = (torch.rand(p.shape[:-1], device=p.device) < rate) & batch['agents']
    missing = affected & (torch.rand(p.shape[:-1], device=p.device) < 0.25)
    original = p.argmax(-1)
    offset = torch.randint(1, p.shape[-1], original.shape, device=p.device)
    alternative = (original + offset) % p.shape[-1]
    wrong = torch.nn.functional.one_hot(alternative, p.shape[-1]).to(p.dtype) * 0.94 + 0.06 / p.shape[-1]
    p = torch.where(affected[..., None], wrong, p)
    p = torch.where(missing[..., None], torch.zeros_like(p), p)
    result['intent'] = p
    return result
