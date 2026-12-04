"""Repeat two motion ablations with the selected geometric screening horizon."""
import json
import hashlib
import pickle
from pathlib import Path

import carla
import torch

from collect import write
from collect_screen import config, MODES, read, run_one, spec_for, find_sites
from geometry_ext import OBBRisk
from planner import FrozenPlanner
from screen import ScreenPolicy

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=STUDY.parent.parent
ABLATIONS=('fixed_intent','shared_forecast')


def main():
    protocol=read(STUDY/'protocol.json')
    selection=read(STUDY/'selection.json')
    chosen=selection['selected']
    assert tuple(read(HERE/'ablation_protocol.json')['arms'])==ABLATIONS
    hashes=read(STUDY/'weights.json')
    raw=(ROOT/'matched_cutin_seed1/results/forecaster.pkl').read_bytes()
    checkpoint=ROOT/'modules_proto/v3/seed1/results/modules_v3.pt'
    assert hashlib.sha256(raw).hexdigest()==hashes['predictor']
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==hashes['risk_checkpoint']
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict']
    risk=OBBRisk().eval()
    risk.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('risk.')})
    torch.set_num_threads(1)
    model=pickle.loads(raw)
    client=carla.Client('127.0.0.1',34890)
    client.set_timeout(90)
    world=None
    planner=FrozenPlanner()
    for conf in protocol['test']:
        if world is None or world.get_map().name.split('/')[-1]!=conf['town']:
            world=client.load_world(conf['town'])
            config(world)
            sites,_=find_sites(world)
        spec=spec_for(conf,sites)
        prior=STUDY/'data/test'/conf['id']
        root=HERE/'data'/conf['id']
        root.mkdir(parents=True,exist_ok=True)
        initial=read(prior/'plan.json')
        for mode in MODES:
            refs={a:read(prior/mode/a/'clip.json') for a in (chosen,*protocol['reference'])}
            for arm in ABLATIONS:
                p=ScreenPolicy(selection['horizon_s'],lambda s:spec['lane'].pose(s)[1],model,risk,protocol['constraints'],ablation=arm)
                run_one(client,world,planner,spec,conf,root,initial,mode,arm,p,refs)
        print('BASE_DONE',conf['id'],flush=True)
    print('ABLATIONS_DONE',flush=True)


if __name__=='__main__':
    main()
