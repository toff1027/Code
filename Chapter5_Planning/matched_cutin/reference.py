"""Frozen V3 reference, using the original candidate-conditioned world features."""
import json
from pathlib import Path
import torch
from weight_experiment import FrozenPlanner,ModulesV3,CHECKPOINT,features
from check_pairs import ACTIONS

HERE=Path(__file__).resolve().parent


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    world=FrozenPlanner().agent.model.eval().requires_grad_(False).dreamer
    predictor=ModulesV3().cuda().eval()
    predictor.load_state_dict(torch.load(CHECKPOINT,weights_only=False,map_location='cuda')['state_dict'])
    results={}
    for base in sorted((HERE/'data').iterdir()):
        for phase in ['before','after']:
            for mode in ['parallel','cutin']:
                key=f'{base.name}/{phase}/{mode}'
                if phase=='before' and mode=='cutin':
                    results[key]=results[f'{base.name}/before/parallel']
                    continue
                f=features(HERE/'data'/key,predictor,world)
                risk=f['risk'][:,-1];cost=f['cost'][:,-1]
                ok=risk<.5;idx=cost.masked_fill(~ok,float('inf')).argmin().item() if ok.any() else 2
                results[key]=dict(choice=ACTIONS[idx],risk=risk.tolist())
        print('REF_DONE',base.name,flush=True)
    (HERE/'results').mkdir(exist_ok=True)
    (HERE/'results/v3_reference.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':main()
