"""Inference-only interface: an observation NPZ needs no future or label fields."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .evaluate import load_checkpoint
from .relations import RELATION_NAMES

OBSERVATION_KEYS = ('hist', 'p0', 'v0', 'angle', 'agents', 'intent')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model, _ = load_checkpoint(args.checkpoint, args.device)
    with np.load(args.input, allow_pickle=False) as source:
        arrays = {key: source[key] for key in OBSERVATION_KEYS}
    if not arrays['agents'].dtype == np.bool_:
        raise ValueError('agents must be a boolean presence mask')
    if any(not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError('non-finite observed input')
    if (arrays['intent'] < 0).any():
        raise ValueError('negative intent probability')
    total = arrays['intent'].sum(-1)
    if not np.all(np.isclose(total, 1, atol=1e-4) | np.isclose(total, 0)):
        raise ValueError('intent must sum to one or zero (missing)')
    collected = {}
    for start in range(0, len(arrays['hist']), args.batch_size):
        b = {key: torch.from_numpy(value[start:start + args.batch_size]).to(args.device)
             for key, value in arrays.items()}
        result = model.predict(b)
        values = {key: result[key] for key in ['xy', 'quality', 'route_weights', 'edge_strength', 'discrepancy', 'feedback']}
        values.update(probability=result['score_logits'].softmax(-1),
                      relation_probability=result['relation_logits'].softmax(-1),
                      relation_candidate=result['geometry']['candidate'],
                      conflict_anchor=result['geometry']['anchor'])
        for key, value in values.items():
            collected.setdefault(key, []).append(value.cpu().numpy())
    np.savez_compressed(out, **{key: np.concatenate(value) for key, value in collected.items()})
    metadata = {'input_fields': list(OBSERVATION_KEYS), 'uses_future': False,
                'shape_order': 'scene, joint_mode, time, actor, xy',
                'dt': model.config.dt, 'relation_classes': RELATION_NAMES,
                'relation_unknown': 'relation_candidate=false; ignore its class probabilities',
                'scores': 'learned scene-mode scores; not calibrated probabilities',
                'scope': 'geometric trajectory prototype, not a closed-loop driving policy'}
    out.with_suffix('.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(json.dumps({'output': str(out), 'scenes': len(arrays['hist']), 'K': model.config.modes}), flush=True)


if __name__ == '__main__':
    main()
