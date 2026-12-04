"""Reuse a reference candidate bundle up to and including the first different decision."""
import json
import os
import shutil
import time
from pathlib import Path
import carla
import torch
import pickle
import hashlib

from collect_rolling import Selector, MODES
from collect import run_branch, DT, write
from collect_matched import npc_policy
from geometry_ext import OBBRisk
from sites import find_sites
from planner import FrozenPlanner
from check_pairs import pre_state_error

HERE = Path(__file__).resolve().parent
FIRST = HERE.parent
ROOT = FIRST.parent


class CommonCandidates:
    def __init__(self, reference):
        self.reference = reference
        self.locked_steps = [0]
        self.diverged = False

    def __call__(self, step, history, decisions):
        previous = self.reference['decisions'][step//10-1]['decision']['choice']
        self.diverged |= decisions[-1]['decision']['choice'] != previous
        if self.diverged:
            return None
        prefix = self.reference['rows'][step:step+21]
        error = pre_state_error({'observed':{'rows':history},'reference':{'rows':prefix}})
        assert max(error.values()) <= 1e-4, (step,error)
        self.locked_steps.append(step)
        return self.reference['decisions'][step//10]['bundle']


def main():
    protocol = json.loads((HERE/'protocol.json').read_text())
    raw = (ROOT/'matched_cutin_seed1/results/forecaster.pkl').read_bytes()
    hashes = json.loads((FIRST/'weights.json').read_text())
    checkpoint = ROOT/'modules_proto/v3/seed1/results/modules_v3.pt'
    assert hashes['predictor'] == hashlib.sha256(raw).hexdigest()
    assert hashes['risk_checkpoint'] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    model = pickle.loads(raw)
    parameters = torch.load(checkpoint, weights_only=False, map_location='cpu')['state_dict']
    risk = OBBRisk().eval()
    risk.load_state_dict({k[5:]:v for k,v in parameters.items() if k.startswith('risk.')})
    client = carla.Client('127.0.0.1',34890)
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
    write(HERE/'weights.json',hashes)
    for conf in protocol['bases']:
        src = FIRST/'data'/conf['id']
        base = HERE/'data'/conf['id']
        base.mkdir(parents=True, exist_ok=True)
        if not (base/'plan.json').exists():
            os.link(src/'plan.json',base/'plan.json')
        initial = json.loads((src/'plan.json').read_text())
        key,lane,width = straight[conf['site_index'] % len(straight)]
        spec = dict(lane=lane,other_lane=lane,offset=width,site=str(key),ego_s=3.,
                    ego_speed=conf['ego_speed'],other_speed=conf['other_speed'],transition_s=conf['transition_s'],
                    other_s=3+conf['ego_speed']-conf['other_speed']+conf['gap'])
        for m in MODES:
            for arm in ('once','direct'):
                if not (base/m/arm).exists():
                    shutil.copytree(src/m/arm,base/m/arm,copy_function=os.link)
            out=base/m/'rolling'
            if (out/'shared.json').exists():
                continue
            if out.exists():
                out.rename(out.with_name(f'rolling_partial_{time.time_ns()}'))
            reference=json.loads((src/m/'once/clip.json').read_text())
            selector=Selector('rolling',model,risk)
            common=CommonCandidates(reference)
            run_branch(client,world,planner,spec,m,'rolling',out,initial,npc_policy=npc_policy,
                       decision_policy=selector,refresh_ticks=10,duration_ticks=80,candidate_override=common)
            write(out/'shared.json',dict(steps=common.locked_steps,reference=f"{conf['id']}/{m}/once"))
        print('BASE_DONE',conf['id'],flush=True)
    print('COLLECTION_DONE',flush=True)


if __name__=='__main__':
    main()
