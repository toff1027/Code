"""Roll out trained models and the longitudinal baseline on fresh CARLA initial states."""
import hashlib
from pathlib import Path

import carla
import torch

from collect import write
from collect_screen import MODES, config, find_sites, read, run_one, spec_for
from planner import FrozenPlanner
from rules import TimeToCollision
from state_model import ACTIONS, TrainedJointModel, infer

HERE=Path(__file__).resolve().parent
ARMS=('longitudinal','joint','geometric_rank')


class TrainedPolicy:
    def __init__(self, heading, model):
        self.rule=TimeToCollision('longitudinal_25',heading)
        self.model=model

    def __call__(self, history, candidates):
        decision=self.rule(history,candidates)
        if self.model is None:
            return decision
        if decision['choice']=='brake':
            return dict(decision,longitudinal_override=True)
        out=infer(self.model,history,candidates)
        choice=max(range(len(ACTIONS)),key=out['scores'].__getitem__)
        return dict(decision | out, choice=ACTIONS[choice], longitudinal_override=False)


def main():
    protocol=read(HERE/'protocol.json')
    models={'longitudinal':None}
    weights={}
    torch.set_num_threads(1)
    for arm in ARMS[1:]:
        file=HERE/f'{arm}.pt'
        checkpoint=torch.load(file,map_location='cpu',weights_only=True)
        assert checkpoint['variant']==arm
        model=TrainedJointModel(arm).eval()
        model.load_state_dict(checkpoint['state'])
        models[arm]=model
        weights[arm]=hashlib.sha256(file.read_bytes()).hexdigest()
    write(HERE/'weights.json',weights)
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
        cache=path/'plan.json'
        initial=read(cache) if cache.exists() else None
        for mode in MODES:
            refs={}
            for arm in ARMS:
                policy=TrainedPolicy(lambda s:spec['lane'].pose(s)[1],models[arm])
                initial=run_one(client,world,planner,spec,conf,path,initial,mode,arm,policy,refs)
                if not cache.exists():
                    write(cache,initial)
        print('BASE_DONE',conf['id'],flush=True)
    print('COLLECTION_DONE',flush=True)


if __name__=='__main__':
    main()
