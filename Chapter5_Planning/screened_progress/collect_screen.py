"""Select on archived development starts, then evaluate a locked map-stratified test."""
import hashlib
import json
import pickle
import time
from pathlib import Path

import carla
import torch

from analyze import episode
from collect import DT, run_branch, write
from collect_guarded import MODES, reuse_trace, spec_for
from collect_matched import npc_policy
from collect_ttc import SharedPrefix
from geometry_ext import OBBRisk
from planner import FrozenPlanner
from policy import Policy
from screen import ScreenPolicy
from sites import find_sites

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent
ROOT = PREVIOUS.parent
SCREENS = {'screen10':1.,'screen15':1.5}
CONTROLS = ('longitudinal','guarded_rule','full','geometry_only')


def read(path):
    return json.loads(path.read_text())


def config(world):
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    settings.substepping = True
    settings.max_substep_delta_time = .01
    settings.max_substeps = 10
    world.apply_settings(settings)
    world.set_weather(carla.WeatherParameters.ClearNoon)


def run_one(client,world,planner,spec,conf,root,initial,mode,arm,policy,references):
    path = root/mode/arm
    if not (path/'origin.json').exists():
        if path.exists():
            path.rename(path.with_name(f'{arm}_partial_{time.time_ns()}'))
        alias,clip = reuse_trace(policy,references)
        if alias:
            path.mkdir(parents=True)
            clip['action'] = arm
            write(path/'clip.json',clip)
            write(path/'origin.json',dict(reused=alias,shared={}))
        else:
            print('PHYSICAL',root.parent.name,conf['id'],mode,arm,flush=True)
            shared = SharedPrefix(references) if references else None
            initial = run_branch(
                client,world,planner,spec,mode,arm,path,initial,
                npc_policy=lambda m,s,t,e,n:npc_policy(m,s,t-conf.get('onset_s',0.),e,n),
                decision_policy=policy,refresh_ticks=10,duration_ticks=80,candidate_override=shared)
            write(path/'origin.json',dict(reused=None,shared=shared.sources if shared else {}))
    references[arm] = read(path/'clip.json')
    return references[arm]['decisions'][0]['bundle']


def run_case(client,world,planner,models,sites,specification,phase,conf,arms):
    root = HERE/'data'/phase/conf['id']
    root.mkdir(parents=True,exist_ok=True)
    spec = spec_for(conf,sites)
    arc = PREVIOUS/'guarded/data/test'/conf['id'] if phase=='development' else None
    plan = root/'plan.json'
    initial = read(plan) if plan.exists() else read(arc/'plan.json') if arc else None
    for mode in MODES:
        references = {a:read(arc/mode/a/'clip.json') for a in CONTROLS} if arc else {}
        for arm in arms:
            maker = ScreenPolicy if arm in SCREENS else Policy
            policy = maker(SCREENS.get(arm,arm),lambda s:spec['lane'].pose(s)[1],*models,specification['constraints'])
            initial = run_one(client,world,planner,spec,conf,root,initial,mode,arm,policy,references)
            if not plan.exists():
                write(plan,initial)
    print('BASE_DONE',phase,conf['id'],flush=True)


def select_dev(protocol):
    candidates = {}
    for arm in (*CONTROLS,*SCREENS):
        phase = HERE/'data/development' if arm in SCREENS else PREVIOUS/'guarded/data/test'
        outcomes = {m:[episode(read(phase/c['id']/m/arm/'clip.json')) for c in protocol['development']] for m in MODES}
        candidates[arm] = dict(collisions=sum(x['collided'] for m in MODES for x in outcomes[m]),
                               cutin_clearance=sum(x['safe'] for x in outcomes['cutin']),
                               parallel_progress=sum(x['progress_m'] for x in outcomes['parallel'])/len(outcomes['parallel']))
    def criteria(key):
        r = candidates[key]
        return r['collisions'],-r['cutin_clearance'],-r['parallel_progress'],key
    chosen = min(SCREENS,key=criteria)
    result = {'selected':chosen,'horizon_s':SCREENS[chosen],'development':candidates}
    path = HERE/'selection.json'
    if path.exists():
        assert read(path)==result
    else:
        write(path,result)
    print('SELECTION',json.dumps(result),flush=True)
    return chosen


def main():
    protocol = read(HERE/'protocol.json')
    raw = (ROOT/'matched_cutin_seed1/results/forecaster.pkl').read_bytes()
    checkpoint = ROOT/'modules_proto/v3/seed1/results/modules_v3.pt'
    hashes = read(PREVIOUS/'guarded/weights.json')
    assert hashes['predictor']==hashlib.sha256(raw).hexdigest()
    assert hashes['risk_checkpoint']==hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    weights = torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict']
    risk = OBBRisk().eval()
    risk.load_state_dict({k[5:]:v for k,v in weights.items() if k.startswith('risk.')})
    torch.set_num_threads(1)
    models = pickle.loads(raw),risk
    client = carla.Client('127.0.0.1',34890)
    client.set_timeout(90)
    names = {m.split('/')[-1] for m in client.get_available_maps()}
    assert {c['town'] for c in protocol['test']} <= names, names
    world = client.get_world()
    if world.get_map().name.split('/')[-1]!='Town03':
        world = client.load_world('Town03')
    config(world)
    sites,_ = find_sites(world)
    planner = FrozenPlanner()
    write(HERE/'weights.json',hashes)
    for conf in protocol['development']:
        run_case(client,world,planner,models,sites,protocol,'development',conf,tuple(SCREENS))
    choice = select_dev(protocol)
    for conf in protocol['test']:
        if world.get_map().name.split('/')[-1]!=conf['town']:
            world = client.load_world(conf['town'])
            config(world)
            sites,_ = find_sites(world)
        run_case(client,world,planner,models,sites,protocol,'test',conf,(*CONTROLS,choice))
    print('COLLECTION_DONE',flush=True)


if __name__ == '__main__':
    main()
