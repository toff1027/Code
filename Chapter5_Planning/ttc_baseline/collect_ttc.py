"""Run physical rule baselines on the archived paired Town03 scenarios."""
import json
import time
from pathlib import Path

import carla
from check_pairs import pre_state_error
from collect import DT, run_branch, write
from collect_matched import npc_policy
from planner import FrozenPlanner
from rules import RULES, TimeToCollision
from sites import find_sites

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent/'shared'
MODES = ('parallel','cutin')


def read(path):
    return json.loads(path.read_text())


class SharedPrefix:
    """Keep each reference that has followed identical physics and selected trajectories."""
    def __init__(self, references):
        self.references = references.copy()
        self.sources = {'0': next(iter(self.references))}

    def __call__(self, step, history, decisions):
        previous = decisions[-1]
        previous_choice = previous['decision']['choice']
        selected = previous['bundle']['candidates'][previous_choice]
        matching = {}
        for key, clip in self.references.items():
            decision = clip['decisions'][step//10-1]
            choice = decision['decision']['choice']
            if choice != previous_choice or selected != decision['bundle']['candidates'][choice]:
                continue
            expected = clip['rows'][step:step+21]
            err = pre_state_error({'observed':{'rows':history}, 'reference':{'rows':expected}})
            assert max(err.values()) <= 1e-4, (step, key, err)
            matching[key] = clip
        self.references = matching
        if not matching:
            return None
        source, clip = next(iter(matching.items()))
        self.sources[str(step)] = source
        return clip['decisions'][step//10]['bundle']


def main():
    protocol = read(HERE/'protocol.json')
    assert list(RULES) == protocol['rules']
    client = carla.Client('127.0.0.1', 34890)
    client.set_timeout(65)
    world = client.get_world()
    if world.get_map().name.split('/')[-1] != 'Town03':
        world = client.load_world('Town03')
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    settings.substepping = True
    settings.max_substep_delta_time = .01
    settings.max_substeps = 10
    world.apply_settings(settings)
    world.set_weather(carla.WeatherParameters.ClearNoon)
    straight, _ = find_sites(world)
    planner = FrozenPlanner()
    for conf in protocol['bases']:
        src = REFERENCE/'data'/conf['id']
        base = HERE/'data'/conf['id']
        initial = read(src/'plan.json')
        key, lane, width = straight[conf['site_index'] % len(straight)]
        spec = dict(lane=lane, other_lane=lane, offset=width, site=str(key), ego_s=3.,
                    ego_speed=conf['ego_speed'], other_speed=conf['other_speed'], transition_s=conf['transition_s'],
                    other_s=3+conf['ego_speed']-conf['other_speed']+conf['gap'])
        for mode in MODES:
            references = {a:read(src/mode/a/'clip.json') for a in ('rolling','once','direct')}
            for name in RULES:
                out = base/mode/name
                if (out/'shared.json').exists():
                    references[name] = read(out/'clip.json')
                    continue
                if out.exists():
                    out.rename(out.with_name(f'{name}_partial_{time.time_ns()}'))
                common = SharedPrefix(references)
                rule = TimeToCollision(name, lambda s: lane.pose(s)[1])
                print('BEGIN',conf['id'],mode,name,flush=True)
                run_branch(client, world, planner, spec, mode, name, out, initial,
                           npc_policy=npc_policy, decision_policy=rule, refresh_ticks=10,
                           duration_ticks=80, candidate_override=common)
                write(out/'shared.json',common.sources)
                references[name] = read(out/'clip.json')
        print('BASE_DONE',conf['id'],flush=True)
    print('COLLECTION_DONE', flush=True)


if __name__ == '__main__':
    main()
