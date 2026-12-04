"""Fresh paired CARLA trials of safety-ranked actions from a frozen checkpoint."""
import hashlib
from pathlib import Path

import carla
import torch

from collect import write
from collect_screen import MODES, config, find_sites, read, run_one, spec_for
from planner import FrozenPlanner
from safety_policy import ARMS, SafetyPolicy, load_models

HERE=Path(__file__).resolve().parent


def main():
    protocol=read(HERE/'protocol.json')
    cfg=read(HERE/'calibration.json')
    weight=HERE/'joint.pt'
    digest=hashlib.sha256(weight.read_bytes()).hexdigest()
    assert digest==cfg['weight_sha256']
    torch.set_num_threads(1)
    models=load_models(weight)
    write(HERE/'weights.json',{'joint':digest})
    client=carla.Client('127.0.0.1',34890)
    client.set_timeout(90)
    planner=FrozenPlanner()
    world=client.get_world()
    sites=None
    for conf in protocol['test']:
        town=conf['town']
        if sites is None or world.get_map().name.split('/')[-1]!=town:
            if world.get_map().name.split('/')[-1]!=town:
                world=client.load_world(town)
            config(world)
            sites,_=find_sites(world)
        spec=spec_for(conf,sites)
        path=HERE/'data/test'/conf['id']
        path.mkdir(parents=True,exist_ok=True)
        plan=path/'plan.json'
        initial=read(plan) if plan.exists() else None
        for mode in MODES:
            refs={}
            for arm in ARMS:
                policy=SafetyPolicy(arm,lambda s:spec['lane'].pose(s)[1],models,cfg)
                initial=run_one(client,world,planner,spec,conf,path,initial,mode,arm,policy,refs)
                if not plan.exists():
                    write(plan,initial)
        print('BASE_DONE',conf['id'],flush=True)
    print('COLLECTION_DONE',flush=True)


if __name__=='__main__':
    main()
