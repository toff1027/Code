"""Generate fresh paired starts with map and gap strata before running any policy."""
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parents[2]
    data = root / 'deliverables'
    lock = data / '研究三视觉接入训练/复核记录/selection_lock.json'
    earlier = [
        (data / '研究三等速配对与朝向消融/复核记录/protocol.json', 'bases'),
        (data / '研究三滚动风险决策对照/共享候选复核/protocol.json', 'bases'),
        (data / '研究三端到端训练实验/闭环复核/protocol.json', 'test'),
        (data / '研究三安全优先评分/闭环复核/protocol.json', 'test'),
        (data / '研究三提前制动与恢复通行/复核记录/protocol.json', 'test'),
    ]
    keys = ('site_index', 'ego_speed', 'other_speed', 'gap', 'transition_s')
    def signature(row):
        return (row.get('town', 'Town03'), *(row[k] for k in keys))
    previous = set()
    checked = []
    for file, field in earlier:
        rows = json.loads(file.read_text())[field]
        previous.update(signature(row) for row in rows)
        checked.append(dict(path=str(file.relative_to(root)), count=len(rows),
                            sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    tests = []
    for city, seed in [('Town03', 202611216), ('Town04', 202611217)]:
        rng = np.random.default_rng(seed)
        for i, onset in enumerate((0., .25, .75, 0., .5, 1.25)):
            tight = i < 3
            row = dict(id=f'visual_{city}_{i:03d}', town=city, site_index=i,
                       stratum='tight' if tight else 'regular', onset_s=onset,
                       gap=round(float(rng.uniform(3.5, 6.25) if tight else rng.uniform(7.5, 12.)), 5),
                       ego_speed=round(float(rng.uniform(8., 10.) if tight else rng.uniform(6.75, 9.75)), 5),
                       other_speed=round(float(rng.uniform(2.9, 4.45) if tight else rng.uniform(3.7, 5.4)), 5),
                       transition_s=round(float(rng.uniform(.95, 1.65)), 5))
            assert signature(row) not in previous
            tests.append(row)
    assert len({signature(row) for row in tests}) == len(tests)
    protocol = dict(test=tests, novelty_checked=checked, seed_model=1, replan_s=.5, horizon_s=4.,
                    visual_cache_version=1, minimum_clearance_m=.5, common_brake_floor_s=1.25,
                    arms=['official', 'official_guarded', 'longitudinal', 'state', 'both'],
                    trained_lock_sha256=hashlib.sha256(lock.read_bytes()).hexdigest())
    Path(__file__).with_name('protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
