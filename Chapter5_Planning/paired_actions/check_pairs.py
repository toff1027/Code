"""Score the physical outcomes and reject mismatched pre-intervention histories."""
import argparse
import itertools
import json
import math
from pathlib import Path

ACTIONS=('official','slower','brake')
KINDS=('cutin','pedestrian','left','parallel')
MIN_CLEARANCE=.5
PROGRESS_TIE=.5
LIMITS={'position_m':.05,'velocity_mps':.10,'yaw_deg':.5}


def pre_state_error(clips):
    error=dict.fromkeys(LIMITS,0.)
    for a,b in itertools.combinations(clips.values(),2):
        for x,y in zip(a['rows'][:21],b['rows'][:21]):
            for role in ('ego','other'):
                u,v=x[role],y[role]
                pos=math.dist([u[t] for t in ('x','y','z')],[v[t] for t in ('x','y','z')])
                vel=math.hypot(u['vx']-v['vx'],u['vy']-v['vy'])
                yaw=abs((u['yaw']-v['yaw']+180)%360-180)
                for key,val in zip(LIMITS,(pos,vel,yaw)):
                    error[key]=max(val,error[key])
    return error


def score(group):
    clips={};reasons=[];actions={}
    for a in ACTIONS:
        clip=json.loads((group/a/'clip.json').read_text())
        rows=clip['rows'];clips[a]=clip
        assert [r['step'] for r in rows]==list(range(-20,51))
        assert [r['frame']-rows[0]['frame'] for r in rows]==list(range(71))
        assert all((group/a/r['rgb']).stat().st_size>0 for r in rows if 'rgb' in r)
        assert sum('rgb' in r for r in rows)==15
        if any(ev['step']<=0 for ev in clip['collisions']):reasons.append(a+' pre-intervention collision')
        collisions=[e for e in clip['collisions'] if e['step']>0]
        post=rows[20:];clearance=min(r['clearance'] for r in post)
        progress=post[-1]['route_s']-post[0]['route_s']
        actions[a]=dict(collided=bool(collisions),clearance=clearance,progress=progress,
                        event_types=sorted({e['other'] for e in collisions}),safe=not collisions and clearance>=MIN_CLEARANCE)
    error=pre_state_error(clips)
    if any(error[k]>LIMITS[k] for k in LIMITS):reasons.append('unmatched history')
    safe=[a for a in ACTIONS if actions[a]['safe']]
    winners=[]
    if safe and not reasons:
        best=max(actions[a]['progress'] for a in safe)
        winners=[a for a in safe if actions[a]['progress']>=best-PROGRESS_TIE]
    return dict(group=group.name,valid=not reasons,reasons=reasons,error=error,actions=actions,winners=winners)


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();rows=[]
    for group in sorted(args.root.iterdir()):
        if group.is_dir() and all((group/a/'clip.json').exists() for a in ACTIONS):
            rows.append(score(group))
    args.output.write_text(json.dumps(dict(tolerances=LIMITS,minimum_clearance=MIN_CLEARANCE,progress_tie=PROGRESS_TIE,
                                           groups=rows),indent=2,allow_nan=False))
    for r in rows:
        print(r['group'],r['valid'],r['reasons'],r['error'],r['winners'],
              [(a,s['collided'],round(s['clearance'],2),round(s['progress'],2)) for a,s in r['actions'].items()])


if __name__=='__main__': main()
