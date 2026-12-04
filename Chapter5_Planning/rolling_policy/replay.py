"""Recompute every online risk decision from its logged observation prefix and candidates."""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
PREVIOUS = PROJECT/'deliverables/研究三等速配对与朝向消融/复核记录'
sys.path[:0] = [str(PROJECT/'research3/matched_cutin'), str(PREVIOUS/'dependencies'), str(PREVIOUS)]
from dataset import observed_features
from prediction import predict
from evaluate import judge
from geometry_ext import OBBRisk


def read(path):
    return json.loads(path.read_text())


def main():
    args = argparse.ArgumentParser()
    args.add_argument('evidence', type=Path)
    root = args.parse_args().evidence
    hashes = read(root/'weights.json')
    raw = (PREVIOUS/'results/forecaster.pkl').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == hashes['predictor']
    model = pickle.loads(raw)
    trained = PROJECT/'deliverables/研究三单种子训练验证/单种子证据/modules_v3.pt'
    assert hashlib.sha256(trained.read_bytes()).hexdigest() == hashes['risk_checkpoint']
    weights = torch.load(trained, weights_only=False, map_location='cpu')['state_dict']
    risk = OBBRisk().eval()
    risk.load_state_dict({k[5:]:v for k,v in weights.items() if k.startswith('risk.')})
    torch.set_num_threads(1)
    total = 0
    changed = 0
    max_error = 0.
    for conf in read(root/'protocol.json')['bases']:
        for m in ('cutin','parallel'):
            for a in ('rolling','once'):
                clip = read(root/'data'/conf['id']/m/a/'clip.json')
                for item in clip['decisions']:
                    dec = item['decision']
                    if 'risk' not in dec:
                        continue
                    k = item['step']
                    history = clip['rows'][k:k+21]
                    assert history[-1]['step'] == k
                    obs = observed_features(history,item['bundle']['candidates'])
                    xy, probs, heads = predict(model,obs)
                    choice, p = judge(risk,obs,xy,probs,heads['historical'],'historical')
                    max_error = max(max_error, float(np.max(np.abs(np.array(p)-dec['risk']))),
                                    abs(probs[1]-dec['cutin_probability']))
                    changed += int(choice != dec['choice'])
                    total += 1
    out = dict(checked=total, choice_mismatches=changed, max_probability_error=max_error)
    print(out, flush=True)
    assert total == 18*len(read(root/'protocol.json')['bases'])
    assert not changed and max_error < 1e-4
    (root/'results/replay.json').write_text(json.dumps(out,indent=2))


if __name__ == '__main__':
    main()
