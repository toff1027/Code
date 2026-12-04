"""Recompute all recorded decisions and verify the exact frozen model files locally."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
PREVIOUS = PROJECT/'deliverables/研究三等速配对与朝向消融/复核记录'
TTC = PROJECT/'research3/ttc_baseline'
sys.path[:0] = [str(PROJECT/'research3/matched_cutin'), str(TTC), str(PREVIOUS/'dependencies'), str(PREVIOUS)]
from geometry_ext import OBBRisk
from policy import Policy


def read(file):
    return json.loads(file.read_text())


def checked_decision(policy, clip, event):
    step = event['step']
    expected = event['decision']
    got = policy(clip['rows'][step:step+21],event['bundle']['candidates'])
    assert got.keys() == expected.keys()
    error = 0.
    for k, value in got.items():
        if k in ('scores','risk','cutin_probability') or isinstance(value,float) and isinstance(expected[k],float):
            error = max(error,float(np.max(np.abs(np.asarray(value)-expected[k]))))
        else:
            assert value == expected[k], (k,value,expected[k])
    return error


def main():
    p = argparse.ArgumentParser()
    p.add_argument('record',type=Path)
    root = p.parse_args().record
    raw = (PREVIOUS/'results/forecaster.pkl').read_bytes()
    checkpoint = PROJECT/'deliverables/研究三单种子训练验证/单种子证据/modules_v3.pt'
    hashes = read(root/'weights.json')
    assert hashlib.sha256(raw).hexdigest() == hashes['predictor']
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == hashes['risk_checkpoint']
    weights = torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict']
    torch.set_num_threads(1)
    risk = OBBRisk().eval()
    risk.load_state_dict({k[5:]:v for k,v in weights.items() if k.startswith('risk.')})
    model = pickle.loads(raw)
    protocol = read(root/'protocol.json')
    audit = read(root/'results/audit.json')
    total, error = 0, 0.
    for row in audit:
        path = root/'data'/row['phase']/row['base']/row['mode']/row['arm']/'clip.json'
        clip = read(path)
        for item in clip['decisions']:
            heading = item['decision']['lane_heading_rad']
            policy = Policy(row['arm'],lambda s:heading,model,risk,protocol['constraints'])
            error = max(error,checked_decision(policy,clip,item))
            total += 1
    assert total == 8*len(audit)
    assert error < 1e-4, error
    result = {'verified_decisions':total, 'max_numeric_difference':error}
    (root/'results/replay.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__ == '__main__':
    main()
