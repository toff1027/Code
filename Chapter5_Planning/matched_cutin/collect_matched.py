"""Create paired cut-in and lane-keeping continuations with shared physical prefixes."""
import json
import os
import time
from pathlib import Path

import carla
import numpy as np
from collect import ACTIONS, DT, cruise, run_branch, write, xy
from planner import FrozenPlanner
from sites import find_sites

HERE = Path(__file__).resolve().parent
PHASES = {'before':0, 'after':12}
MODES = ('parallel','cutin')


def npc_policy(mode,spec,time_from_onset,ego,actor):
    fraction = np.clip(time_from_onset/spec['transition_s'],0.,1.) if mode=='cutin' else 0.
    # Both modes share the same reactive longitudinal controller, including before the fork.
    distance = np.linalg.norm(xy(ego)-xy(actor))
    target = spec['other_speed'] + min(.8,max(0.,(7.-distance)*.25))
    return cruise(actor,spec['other_lane'],target,spec['offset']*(1.-fraction))


def main():
    protocol=json.loads((HERE/'protocol.json').read_text())
    root=HERE/'data';root.mkdir(exist_ok=True)
    client=carla.Client('127.0.0.1',34780);client.set_timeout(65)
    world=client.get_world()
    if world.get_map().name.split('/')[-1]!='Town03':world=client.load_world('Town03')
    settings=world.get_settings();settings.synchronous_mode=True;settings.fixed_delta_seconds=DT
    settings.substepping=True;settings.max_substep_delta_time=.01;settings.max_substeps=10
    world.apply_settings(settings);world.set_weather(carla.WeatherParameters.ClearNoon)
    straight,_=find_sites(world);planner=FrozenPlanner()
    for conf in protocol['bases']:
        base=root/conf['id'];base.mkdir(exist_ok=True)
        key,lane,width=straight[conf['site_index']%len(straight)]
        spec=dict(lane=lane,other_lane=lane,offset=width,site=str(key),ego_s=3.,
                  ego_speed=conf['ego_speed'],other_speed=conf['other_speed'],
                  transition_s=conf['transition_s'],other_s=3+conf['ego_speed']-conf['other_speed']+conf['gap'])
        for phase,ticks in PHASES.items():
            for mode in MODES:
                group=base/phase/mode;group.mkdir(parents=True,exist_ok=True)
                target_plan=group/'plan.json'
                shared_plan=base/phase/'parallel/plan.json' if ticks==0 else target_plan
                bundle=json.loads(shared_plan.read_text()) if shared_plan.exists() else None
                for action in ACTIONS:
                    out=group/action
                    if (out/'clip.json').exists() and target_plan.exists():continue
                    if out.exists():out.rename(group/f'{action}_partial_{time.time_ns()}')
                    bundle=run_branch(client,world,planner,spec,mode,action,out,bundle,
                                      lead_ticks=ticks,npc_policy=npc_policy)
                    if not target_plan.exists():write(target_plan,bundle)
        print('BASE_DONE',conf['id'],flush=True)
    print('COLLECTION_DONE',flush=True)


if __name__=='__main__':main()
