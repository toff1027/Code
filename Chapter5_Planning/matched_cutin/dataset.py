"""Build observed-only inputs, private supervision, and simulator labels for each matched block."""
import json
import math
from pathlib import Path

import numpy as np
from check_pairs import ACTIONS, LIMITS, pre_state_error, score

PHASES=('before','after')
MODES=('parallel','cutin')
TIMES=np.arange(1,6)*.5


def read(path):
    return json.loads(path.read_text())


def vec(a,keys):
    return np.array([a[k] for k in keys])


def xy(a):
    return vec(a,('x','y'))


def velocity(a):
    return vec(a,('vx','vy'))


def rotation(yaw):
    c,s=math.cos(yaw),math.sin(yaw)
    return np.array([[c,-s],[s,c]])


def wrap(angle):
    return np.arctan2(np.sin(angle),np.cos(angle))


def prefix_errors(clips):
    """Compare at identical absolute simulation times relative to the onset of the maneuver."""
    before={f'{m}_{a}':clips['before',m,a] for m in MODES for a in ACTIONS}
    joined={}
    for (phase,mode,action),clip in clips.items():
        # Common interval is t=-0.4 to 0.0 s, inclusive. Late decision is at +0.6 s.
        start=12 if phase=='before' else 0
        joined[f'{phase}_{mode}_{action}']={'rows':clip['rows'][start:start+9]}
    return {'before':pre_state_error(before),'shared_onset':pre_state_error(joined)}


def observed_features(history,plans):
    ego=history[-1]['ego'];actor=history[-1]['other']
    rot=rotation(math.radians(ego['yaw']));v_ego=velocity(ego)@rot
    pos=(xy(actor)-xy(ego))@rot;v=velocity(actor)@rot
    other_angle=math.radians(actor['yaw']-ego['yaw'])
    frames=[r['other'] for r in history]
    ang=np.deg2rad([r['yaw'] for r in frames])
    delta_y=(((xy(actor)-xy(frames[0])) @ rot)[1])
    lateral=np.array([v[1],np.sin(other_angle),wrap(ang[-1]-ang[-6])/.25,
                      wrap(ang[-1]-ang[0]),delta_y,(v-velocity(frames[-6])@rot)[1]/.25])
    base=np.r_[pos/10,v/7,v_ego[0]/7,lateral]
    world_plans=np.stack([np.asarray(plans[a])[1::2] for a in ACTIONS])
    action_features=np.column_stack([world_plans[:,1,0]/10,world_plans[:,-1,0]/20,world_plans[:,-1,1]/4])
    x=np.column_stack([np.tile(base,(3,1)),action_features])
    far=np.array([1000.,1000.])@rot
    h=[]
    for row in history[::2]:
        target=row['other'];v0=velocity(target)@rot
        rad=math.radians(target['yaw']-ego['yaw'])
        h.append([*((xy(target)-xy(ego))@rot/30),*(v0/10),np.sin(rad),np.cos(rad),*((v0-v_ego)/10)])
    return dict(lateral=lateral,x=x,plan=world_plans,pos=pos,velocity=v,angle=other_angle,rate=float(np.clip(wrap(ang[-1]-ang[0]),-.8,.8)),
                far=far,history=np.array([h,[[*(far/30),0,0,0,1,*(-v_ego/10)]]*11]),
                boxes=np.array([[*actor['extent'],*actor['offset'],other_angle+math.radians(actor['box_yaw'])],[0.]*5]),
                ego_box=np.array([*ego['extent'],*ego['offset'],0.]), box_yaw=math.radians(actor['box_yaw']))


def features(history,plans,clips):
    observed=observed_features(history,plans)
    ego=history[-1]['ego']
    rot=rotation(math.radians(ego['yaw']))
    p=[];yaw=[]
    for a in ACTIONS:
        post=clips[a]['rows'][30:71:10]
        p.append([(xy(r['other'])-xy(ego))@rot for r in post])
        yaw.append([math.radians(r['other']['yaw']-ego['yaw']) for r in post])
    return dict(**observed,true_xy=np.array(p),true_yaw=np.array(yaw))


def load_blocks(root,protocol):
    items=[];audits=[]
    for conf in protocol['bases']:
        base=root/conf['id'];clips={};groups={};plans={};problems=[]
        for phase in PHASES:
            for mode in MODES:
                path=base/phase/mode
                outcome=score(path)
                if not outcome['valid']:problems.append([phase,mode,outcome['reasons']])
                groups[phase,mode]=outcome;plans[phase,mode]=read(path/'plan.json')['candidates']
                for a in ACTIONS:clips[phase,mode,a]=read(path/a/'clip.json')
        assert plans['before','cutin']==plans['before','parallel']
        errors=prefix_errors(clips)
        for label,error in errors.items():
            if any(error[k]>limit for k,limit in LIMITS.items()):problems.append([label,error])
        cut=clips['after','cutin','official']['rows'][20]
        keep=clips['after','parallel','official']['rows'][20]
        lateral_diff=float(abs(((xy(cut['other'])-xy(keep['other'])) @ rotation(math.radians(keep['ego']['yaw'])))[1]))
        audits.append(dict(base=conf['id'],split=conf['split'],errors=errors,reasons=problems,late_lateral_difference=lateral_diff))
        if problems:continue
        for phase in PHASES:
            for m,mode in enumerate(MODES):
                # Both before-onset modes share the exact observed history and candidates.
                obs_mode='parallel' if phase=='before' else mode
                prefix=clips[phase,obs_mode,'official']['rows'][:21]
                d=features(prefix,plans[phase,mode],{a:clips[phase,mode,a] for a in ACTIONS})
                items.append(dict(**d,base=conf['id'],phase=phase,mode=m,split=conf['split'],
                                  group=f"{conf['id']}/{phase}/{mode}",outcome=groups[phase,mode]))
    return items,audits
