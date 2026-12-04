"""Verify identical candidate sequences and physics until policies first disagree."""
import argparse
import json
from pathlib import Path
from check_pairs import pre_state_error


def read(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    root = p.parse_args().root
    rows = []
    for conf in read(root/'protocol.json')['bases']:
        for mode in ('parallel', 'cutin'):
            base = root/'data'/conf['id']/mode
            r = read(base/'rolling/clip.json')
            ref = read(base/'once/clip.json')
            actual = read(base/'rolling/shared.json')['steps']
            end = next((j['step'] for i,j in zip(ref['decisions'],r['decisions'])
                        if i['decision']['choice'] != j['decision']['choice']), 80)
            expected = list(range(0,min(70,end)+1,10))
            assert actual == expected
            pairs = list(zip(ref['decisions'], r['decisions']))
            for step in expected:
                left,right = pairs[step//10]
                assert left['bundle'] == right['bundle']
            for i,j in zip(ref['rows'],r['rows']):
                if i['step'] >= end:
                    break
                assert max(abs(a-b) for a,b in zip(i['control'],j['control']))<=1e-5
            errors = {'position_m':0.,'velocity_mps':0.,'yaw_deg':0.}
            for first in range(0,21+end,21):
                subset = {k:{'rows':clip['rows'][first:min(first+21,21+end)]} for k,clip in [('a',r),('b',ref)]}
                for k,v in pre_state_error(subset).items():
                    errors[k] = max(errors[k],v)
            assert max(errors.values()) <= 1e-4
            rows.append(dict(base=conf['id'],mode=mode,first_difference_s=end*.05 if end<80 else None,
                             shared=len(expected),error=errors))
    result = dict(scenarios=len(rows),shared_bundles=sum(r['shared'] for r in rows),rows=rows)
    (root/'results/common_prefix.json').write_text(json.dumps(result,indent=2))
    print('COMMON_PREFIX_VERIFIED',result['scenarios'],result['shared_bundles'])


if __name__ == '__main__':
    main()
