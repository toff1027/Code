"""Execute validation-locked rankings and comparable controls in a shared roll-out."""
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from feature_model import VisualJointModel
from rules import TimeToCollision
from safety_policy import calibrate, select
from state_model import ACTIONS, inputs


ARMS = ('official', 'official_guarded', 'longitudinal', 'state', 'both')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(tensor, dtype):
    return base64.b64encode(np.asarray(tensor, dtype=dtype).tobytes()).decode('ascii')


def decode(bundle):
    arrays = bundle['feature_inputs']
    specs = {'vision': ((5, 896), '<f4'), 'world_candidates': ((3, 5, 896), '<f2')}
    result = {}
    for key, (shape, dtype) in specs.items():
        array = np.frombuffer(base64.b64decode(arrays[key], validate=True), dtype=dtype)
        result[key] = array.reshape(shape).astype(np.float32, copy=True)
        assert np.isfinite(result[key]).all()
    return result


def load_locked(root, protocol):
    path = root / 'selection_lock.json'
    assert digest(path) == protocol['trained_lock_sha256']
    lock = read(path)
    seed = lock['closed_loop_seed']
    assert lock['closed_loop_arms'] == ['state', 'both'] and seed == protocol['seed_model']
    configs = lock['calibration'][str(seed)]
    models = {}
    for arm in lock['closed_loop_arms']:
        path = root / f'seed_{seed}' / f'{arm}.pt'
        assert digest(path) == configs[arm]['weight_sha256']
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
        assert ckpt['seed'] == seed and ckpt['modality'] == arm
        models[arm] = VisualJointModel(arm).eval()
        models[arm].load_state_dict(ckpt['state'])
    return models, configs


class ClosedPolicy:
    def __init__(self, arm, heading, models, configs, floor):
        self.arm = arm
        self.route_rule = TimeToCollision('longitudinal_25', heading)
        assert self.route_rule.rule['brake_s'] == floor
        self.models = models
        self.configs = configs

    @torch.inference_mode()
    def decide_bundle(self, history, bundle):
        plans = bundle['candidates']
        rule = self.route_rule(history, plans)
        override = rule['choice'] == 'brake'
        if self.arm == 'official':
            return dict(rule, choice='official', override=False)
        if self.arm == 'official_guarded':
            return dict(rule, choice='brake' if override else 'official', override=override)
        if self.arm == 'longitudinal' or override:
            return dict(rule, override=override)
        model = self.models[self.arm]
        observed = inputs(history, plans)
        if model.feature_keys:
            observed.update(decode(bundle))
        out = model(**{k: torch.as_tensor(v, dtype=torch.float32)[None] for k, v in observed.items()})
        scores = out['scores'][0]
        cfg = self.configs[self.arm]
        raw_risk = out['risk'][0].sigmoid().clamp(1e-6, 1 - 1e-6).logit()
        risk = calibrate(raw_risk, cfg)
        idx = int(select(scores, risk, cfg['threshold']))
        return dict(rule, choice=ACTIONS[idx], override=False, scores=scores.tolist(),
                    risk=risk.tolist(), probability=float(out['p'][0, 1]),
                    fallback=bool((risk > cfg['threshold']).all()))
