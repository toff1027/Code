"""Independent replay of the screen and ablation decisions from saved observations."""
import hashlib
import json
import pickle
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
OLD = PROJECT/'deliverables/研究三等速配对与朝向消融/复核记录'
sys.path[:0] = [str(PROJECT/'research3/matched_cutin'),str(PROJECT/'research3/guarded_policy'),
               str(PROJECT/'research3/ttc_baseline'),str(OLD/'dependencies'),str(OLD)]
from geometry_ext import OBBRisk
from screen import ScreenPolicy


def read(path):
    return json.loads(path.read_text())


def main():
    evidence=Path(sys.argv[1])
    main_record=evidence/'主对照'
    protocol=read(main_record/'protocol.json')
    selection=read(main_record/'selection.json')
    hashes=read(main_record/'weights.json')
    raw=(OLD/'results/forecaster.pkl').read_bytes()
    weights=PROJECT/'deliverables/研究三单种子训练验证/单种子证据/modules_v3.pt'
    assert hashlib.sha256(raw).hexdigest()==hashes['predictor']
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==hashes['risk_checkpoint']
    model=pickle.loads(raw)
    params=torch.load(weights,map_location='cpu',weights_only=False)['state_dict']
    net=OBBRisk().eval()
    net.load_state_dict({k[5:]:v for k,v in params.items() if k.startswith('risk.')})
    torch.set_num_threads(1)
    clips=[]
    for row in read(main_record/'results/audit.json'):
        if row['arm'] in protocol['screened_variants']:
            clip=main_record/'data'/row['stage']/row['base']/row['mode']/row['arm']/'clip.json'
            clips.append((clip,protocol['screened_variants'][row['arm']],None))
    abl=evidence/'消融'
    if (abl/'results/audit.json').exists():
        for row in read(abl/'results/audit.json'):
            clips.append((abl/'data'/row['base']/row['mode']/row['arm']/'clip.json',selection['horizon_s'],row['arm']))
    count,error=0,0.
    for path,horizon,variant in clips:
        clip=read(path)
        for event in clip['decisions']:
            k=event['step']
            d=event['decision']
            method=ScreenPolicy(horizon,lambda _:d['lane_heading_rad'],model,net,protocol['constraints'],ablation=variant)
            report=method(clip['rows'][k:k+21],event['bundle']['candidates'])
            error=max(error,float(np.max(np.abs(np.array(report['risk'])-d['risk']))))
            assert report['allowed']==d['allowed'] and report['choice']==d['choice']
            count+=1
    assert error < 1e-5
    output=dict(decisions=count,max_risk_difference=error)
    (evidence/'决策复算.json').write_text(json.dumps(output,indent=2))
    print(output)


if __name__=='__main__':
    main()
