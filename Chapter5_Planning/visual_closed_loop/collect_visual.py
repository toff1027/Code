"""Run five policies on paired new Town03 and Town04 traffic starts."""
import hashlib
import math
from pathlib import Path

import carla
import numpy as np
import torch

from closed_policy import ARMS, ClosedPolicy, digest, encode, load_locked
from collect import write
from collect_screen import MODES, config, find_sites, read, run_one, spec_for
from extract import FrozenFeatures
from planner import FrozenPlanner
from state_model import ACTIONS

HERE = Path(__file__).resolve().parent


class ObservedPlanner(FrozenPlanner):
    def __init__(self):
        super().__init__()
        self.features = FrozenFeatures(agent=self.agent)

    @torch.inference_mode()
    def predict(self, samples, targets, command):
        bundle = super().predict(samples, targets, command)
        assert len(samples) == 5 and command == 4
        images = [rgb for rgb, _, _ in samples]
        history = [dict(vx=speed, vy=0., yaw_deg=math.degrees(yaw)) for _, speed, yaw in samples]
        vision = self.features.vision(images, bundle['prompt'], verify=False).astype(np.float32).mean(axis=(1, 2))
        world = self.features.world(images, history, bundle, ACTIONS, verify=False)['world_candidates']
        bundle['feature_inputs'] = {'vision': encode(vision, '<f4'),
                                    'world_candidates': encode(world, '<f2')}
        bundle['observed_rgb_sha256'] = [hashlib.sha256(image.tobytes()).hexdigest() for image in images]
        return bundle


def main():
    protocol = read(HERE/'protocol.json')
    assert tuple(protocol['arms']) == ARMS and protocol['replan_s'] == .5 and protocol['horizon_s'] == 4.
    weight_root = HERE/'locked'
    models, configs = load_locked(weight_root, protocol)
    provenance = dict(training={k: configs[k]['weight_sha256'] for k in models})
    model_files = HERE.parent/'visual_features/model_hashes.txt'
    official = HERE.parent.parent/'runtime_checkpoints/safedrive_vla/model.ckpt'
    expected = next(line.split()[0] for line in model_files.read_text().splitlines()
                    if line.split()[-1] == 'ckpts/safedrive-vla/safedrive_vla/model.ckpt')
    actual = digest(official)
    assert expected == actual
    provenance['official_checkpoint'] = actual
    provenance['model_provenance'] = digest(model_files)
    write(HERE/'weights.json',provenance)
    torch.set_num_threads(1)
    client = carla.Client('127.0.0.1',34890)
    client.set_timeout(90)
    planner = ObservedPlanner()
    print('MODEL_READY', flush=True)
    world = client.get_world()
    sites = None
    for conf in protocol['test']:
        if sites is None or world.get_map().name.split('/')[-1] != conf['town']:
            if world.get_map().name.split('/')[-1] != conf['town']:
                world = client.load_world(conf['town'])
            config(world)
            sites, _ = find_sites(world)
        spec = spec_for(conf, sites)
        root = HERE/'data/test'/conf['id']
        root.mkdir(parents=True, exist_ok=True)
        plan = root/'plan.json'
        initial = read(plan) if plan.exists() else None
        for mode in MODES:
            references = {}
            for arm in ARMS:
                policy = ClosedPolicy(arm, lambda s: spec['lane'].pose(s)[1], models, configs,
                                      protocol['common_brake_floor_s'])
                initial = run_one(client, world, planner, spec, conf, root, initial, mode, arm,
                                  policy, references)
                if not plan.exists():
                    write(plan, initial)
        print('BASE_DONE', conf['id'], flush=True)
    print('COLLECTION_DONE', flush=True)


if __name__=='__main__':
    main()
