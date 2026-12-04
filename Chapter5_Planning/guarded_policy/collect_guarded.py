"""Physical paired trials with an audited common candidate prefix."""
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import carla
import torch

from collect import DT, make_decision, run_branch, write
from collect_matched import npc_policy
from collect_ttc import SharedPrefix
from geometry_ext import OBBRisk
from planner import FrozenPlanner
from policy import ARMS, Policy
from sites import find_sites

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent
ROOT = PREVIOUS.parent
MODES = ('parallel','cutin')


def read(path):
    return json.loads(path.read_text())


def spec_for(conf, straight):
    key,lane,width = straight[conf['site_index'] % len(straight)]
    return dict(lane=lane,other_lane=lane,offset=width,site=str(key),ego_s=3.,
                ego_speed=conf['ego_speed'],other_speed=conf['other_speed'],transition_s=conf['transition_s'],
                other_s=3+conf['ego_speed']-conf['other_speed']+conf['gap'])


def reuse_trace(policy, references):
    """A second simulator run is redundant when every selected action on a trace agrees."""
    for key,clip in references.items():
        decisions = []
        for event in clip['decisions']:
            step = event['step']
            bundle = event['bundle']
            decision = make_decision(policy,clip['rows'][step:step+21],bundle)
            if decision['choice'] != event['decision']['choice']:
                break
            decisions.append(dict(step=step,bundle=bundle,decision=decision))
        else:
            return key, dict(**{k:v for k,v in clip.items() if k!='decisions'},decisions=decisions)
    return None, None


def run_case(client,world,planner,base,conf,straight,models,constraints,diagnostic):
    spec = spec_for(conf,straight)
    path = base/'plan.json'
    if diagnostic and not path.exists():
        os.link(PREVIOUS/'shared/data'/conf['id']/'plan.json',path)
    initial = read(path) if path.exists() else None
    for mode in MODES:
        references = {}
        if diagnostic:
            old = PREVIOUS/'shared/data'/conf['id']/mode
            references = {a:read(old/a/'clip.json') for a in ('rolling','once','direct')}
            references['longitudinal_archive'] = read(PREVIOUS/'ttc/data'/conf['id']/mode/'longitudinal_25/clip.json')
        for arm in ('diagnostic',) if diagnostic else ARMS:
            out = base/mode/arm
            if (out/'origin.json').exists() and path.exists():
                references[arm] = read(out/'clip.json')
                continue
            if out.exists():
                out.rename(out.with_name(f'{arm}_partial_{time.time_ns()}'))
            policy = Policy(arm,lambda s:spec['lane'].pose(s)[1],*models,constraints)
            alias, clip = (None,None) if diagnostic else reuse_trace(policy,references)
            if alias:
                out.mkdir(parents=True)
                clip['action'] = arm
                write(out/'clip.json',clip)
                write(out/'origin.json',dict(reused=alias,shared={}))
                print('REUSE',conf['id'],mode,arm,alias,flush=True)
            else:
                print('PHYSICAL',conf['id'],mode,arm,flush=True)
                common = SharedPrefix(references) if references else None
                initial = run_branch(
                    client,world,planner,spec,mode,arm,out,initial,
                    npc_policy=lambda m,s,t,e,n:npc_policy(m,s,t-conf.get('onset_s',0.),e,n),
                    decision_policy=policy,refresh_ticks=10,duration_ticks=80,candidate_override=common)
                if not path.exists():
                    write(path,initial)
                write(out/'origin.json',dict(reused=None,shared=common.sources if common else {}))
            references[arm] = read(out/'clip.json')


def main():
    protocol = read(HERE/'protocol.json')
    assert list(ARMS) == protocol['arms']
    prior = read(PREVIOUS/'shared/weights.json')
    raw = (ROOT/'matched_cutin_seed1/results/forecaster.pkl').read_bytes()
    checkpoint = ROOT/'modules_proto/v3/seed1/results/modules_v3.pt'
    assert prior['predictor'] == hashlib.sha256(raw).hexdigest()
    assert prior['risk_checkpoint'] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    model = pickle.loads(raw)
    parameters = torch.load(checkpoint, weights_only=False, map_location='cpu')['state_dict']
    risk = OBBRisk().eval()
    risk.load_state_dict({k[5:]:v for k,v in parameters.items() if k.startswith('risk.')})
    torch.set_num_threads(1)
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
    write(HERE/'weights.json',prior)
    for key in ('diagnostic','test'):
        for conf in protocol[key]:
            base = HERE/'data'/key/conf['id']
            base.mkdir(parents=True,exist_ok=True)
            run_case(client,world,planner,base,conf,straight,(model,risk),protocol['constraints'],key=='diagnostic')
            print('DIAGNOSTIC_DONE' if key=='diagnostic' else 'BASE_DONE',conf['id'],flush=True)
    print('COLLECTION_DONE',flush=True)


if __name__ == '__main__':
    main()
