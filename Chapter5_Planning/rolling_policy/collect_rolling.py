"""Paired physical evaluation of direct, once-selected, and rolling action families."""
import hashlib
import json
import pickle
import time
from pathlib import Path

import carla
import torch
from dataset import observed_features
from prediction import predict
from evaluate import judge
from geometry_ext import OBBRisk
from collect import DT, run_branch, write
from collect_matched import npc_policy
from planner import FrozenPlanner
from sites import find_sites

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARMS = ('direct', 'once', 'rolling')
MODES = ('parallel', 'cutin')


class Selector:
    def __init__(self, arm, model, risk):
        self.arm = arm
        self.model = model
        self.risk = risk
        self.initial = None

    def __call__(self, history, candidates):
        if self.arm == 'direct':
            return {'choice': 'official'}
        if self.arm == 'once' and self.initial is not None:
            return {'choice': self.initial}
        row = observed_features(history, candidates)
        centers, probabilities, headings = predict(self.model, row)
        choice, risk = judge(self.risk, row, centers, probabilities, headings['historical'], 'historical')
        if self.initial is None:
            self.initial = choice
        return dict(choice=choice, cutin_probability=probabilities[1], risk=risk)


def main():
    protocol = json.loads((HERE / 'protocol.json').read_text())
    old = ROOT / 'matched_cutin_seed1'
    raw = (old / 'results/forecaster.pkl').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == protocol['predictor_sha256']
    model = pickle.loads(raw)
    checkpoint = ROOT / 'modules_proto/v3/seed1/results/modules_v3.pt'
    parameters = torch.load(checkpoint, weights_only=False, map_location='cpu')['state_dict']
    risk = OBBRisk().eval()
    risk.load_state_dict({k[5:]: v for k, v in parameters.items() if k.startswith('risk.')})
    root = HERE / 'data'
    root.mkdir(exist_ok=True)
    client = carla.Client('127.0.0.1', 34890)
    client.set_timeout(65)
    world = client.get_world()
    if world.get_map().name.split('/')[-1] != 'Town03':
        world = client.load_world('Town03')
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    settings.substepping = True
    settings.max_substep_delta_time = .01
    settings.max_substeps = 10
    world.apply_settings(settings)
    world.set_weather(carla.WeatherParameters.ClearNoon)
    straight, _ = find_sites(world)
    planner = FrozenPlanner()
    write(HERE/'weights.json',dict(predictor=protocol['predictor_sha256'], risk_checkpoint=hashlib.sha256(checkpoint.read_bytes()).hexdigest()))
    for conf in protocol['bases']:
        base = root / conf['id']
        base.mkdir(exist_ok=True)
        key, lane, width = straight[conf['site_index'] % len(straight)]
        spec = dict(lane=lane, other_lane=lane, offset=width, site=str(key), ego_s=3.,
                    ego_speed=conf['ego_speed'], other_speed=conf['other_speed'], transition_s=conf['transition_s'],
                    other_s=3+conf['ego_speed']-conf['other_speed']+conf['gap'])
        path = base / 'plan.json'
        initial = json.loads(path.read_text()) if path.exists() else None
        for mode in MODES:
            for arm in ARMS:
                out = base / mode / arm
                if (out/'clip.json').exists() and path.exists():
                    continue
                if out.exists():
                    out.rename(out.with_name(f'{arm}_partial_{time.time_ns()}'))
                print('BEGIN', conf['id'], mode, arm, flush=True)
                initial = run_branch(client, world, planner, spec, mode, arm, out, initial,
                                     npc_policy=npc_policy, decision_policy=Selector(arm, model, risk),
                                     refresh_ticks=10, duration_ticks=80)
                if not path.exists():
                    write(path, initial)
        print('BASE_DONE', conf['id'], flush=True)
    print('COLLECTION_DONE', flush=True)


if __name__ == '__main__':
    main()
