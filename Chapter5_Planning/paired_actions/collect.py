"""Three physics rollouts from matched histories. One frozen VLA plan per initial state."""
import argparse
import json
import math
import os
import queue
import time
from pathlib import Path

import carla
import cv2
import numpy as np
from shapely.geometry import MultiPoint
from sites import Lane, find_sites
from planner import FrozenPlanner

DT=.05
ACTIONS=('official','slower','brake')
KINDS=('cutin','pedestrian','left','parallel')


def write(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False))
    tmp.replace(path)


def snapshot(actor):
    tr=actor.get_transform();p=tr.location;v=actor.get_velocity()
    box=actor.bounding_box
    poly=MultiPoint([(q.x,q.y) for q in box.get_world_vertices(tr)]).convex_hull
    return dict(x=p.x,y=p.y,z=p.z,yaw=tr.rotation.yaw,vx=v.x,vy=v.y,
                box=list(poly.exterior.coords),extent=[box.extent.x,box.extent.y],
                offset=[box.location.x,box.location.y],box_yaw=box.rotation.yaw)


def xy(state):
    return np.array([state['x'],state['y']])


def speed(st):
    return math.hypot(st['vx'],st['vy'])


def matrix(yaw):
    t=math.radians(yaw)
    return np.array([[math.cos(t),-math.sin(t)],[math.sin(t),math.cos(t)]])


def drive(st,goal,desired,emergency=False):
    local=(goal-xy(st)) @ matrix(st['yaw'])
    alpha=math.atan2(local[1],max(.3,local[0]))
    steer=np.clip(math.atan2(5.6*math.sin(alpha),max(2.8,np.linalg.norm(local)))/.9,-1.,1.)
    error=desired-speed(st)
    return carla.VehicleControl(throttle=float(np.clip(.44*error+.10,0,.85)),
                               brake=1. if emergency else float(np.clip(-.45*error,0,1)),
                               steer=float(steer),manual_gear_shift=True,gear=1)


def settings_for(kind,i,straight,left):
    # First two configurations are the pilot. Others are deterministic combinations of site, gap and speed.
    rng=np.random.default_rng(2000+1000*KINDS.index(kind)+i)
    ego_speed=(7.2,8.4)[i] if i<2 else float(rng.uniform(5.5,10))
    gap=(0.,4.)[i] if i<2 else float(rng.uniform(-2,6))
    if kind=='left':
        jid,lane,other,s,q=left[i%len(left)]
        return dict(site=str(jid),lane=lane,other_lane=other,ego_s=s-ego_speed-7.5-gap,
                    other_s=q-5.8-7.5-.4*gap,other_speed=5.8,ego_speed=ego_speed,offset=0.)
    key,lane,width=straight[i%len(straight)]
    start=3.
    if kind=='pedestrian':
        other=start+ego_speed+6.5+gap
        side=-3.2
        other_speed=1.65
    elif kind=='cutin':
        other=start+ego_speed-3.+5+gap
        side=width
        other_speed=3.
    else:
        other=start+3+gap
        side=width
        other_speed=ego_speed
    return dict(site=str(key),lane=lane,other_lane=lane,ego_s=start,other_s=other,other_speed=other_speed,
                ego_speed=ego_speed,offset=side)


def spawn(world,model,lane,s,side,walker=False):
    p,yaw=lane.pose(s,side)
    bp=world.get_blueprint_library().find(model)
    if bp.has_attribute('is_invincible'): bp.set_attribute('is_invincible','false')
    if bp.has_attribute('color'):bp.set_attribute('color',bp.get_attribute('color').recommended_values[0])
    tr=carla.Transform(carla.Location(x=p[0],y=p[1],z=p[2]+(.95 if walker else .45)),
                       carla.Rotation(yaw=math.degrees(yaw)+(90 if walker else 0)))
    return world.spawn_actor(bp,tr)


def cruise(st,lane,desired,side=0):
    s=lane.project(xy(st))
    return drive(st,lane.pose(s+max(4.2,speed(st)*.72),side)[0][:2],desired)


def npc_control(kind,spec,t,e,n):
    lane=spec['other_lane'];side=spec['offset'];v=spec['other_speed']
    if kind=='pedestrian':
        _,angle=lane.pose(spec['other_s'])
        nside=np.array([-math.sin(angle),math.cos(angle)])
        # Walker crosses; hesitates at the curb if the ego is close and is not slowing.
        progress=np.dot(xy(n)-lane.pose(spec['other_s'])[0][:2],nside)
        ahead=spec['other_s']-lane.project(xy(e))
        hesitate=progress<-2.0 and 0<ahead<4 and speed(e)>4
        return carla.WalkerControl(direction=carla.Vector3D(x=nside[0],y=nside[1]),speed=0. if t<-.55 or hesitate else v)
    sep=np.linalg.norm(xy(e)-xy(n))
    if kind=='cutin':
        side*=1-np.clip(t/1.25,0,1)
        v+=min(.8,max(0.,(7.-sep)*.25)) if t>0 else 0.
    elif kind=='left':
        if t>=0 and sep<8 and speed(e)>2: v*=.5
    elif t>=0 and sep<4 and speed(e)<3:
        v*=.85
    return cruise(n,lane,v,side)


def follow(candidate,t,st,ref,idx):
    points=np.vstack([np.zeros(2),candidate])
    route=Lane(np.column_stack([points,np.zeros(len(points))])) if np.max(np.linalg.norm(points,axis=1))>.05 else None
    here=(xy(st)-xy(ref)) @ matrix(ref['yaw'])
    if route is None:
        return drive(st,xy(st)+matrix(st['yaw'])[:,0]*5,0,True)
    s=route.project(here)
    times=np.arange(11)*.25
    desired=(np.interp(min(t+.25,2.5),times,route.s)-np.interp(t,times,route.s))/min(.25,max(.05,2.5-t))
    desired=max(0.,desired+.7*(np.interp(t,times,route.s)-s))
    aim=route.pose(s+max(3.,speed(st)*.60))[0][:2]
    if s+3>route.line.length:
        p,angle=route.pose(route.line.length-.015)
        aim=p[:2]+np.array([math.cos(angle),math.sin(angle)])*max(3.,s+3-route.line.length)
    goal=xy(ref)+aim @ matrix(ref['yaw']).T
    return drive(st,goal,desired,idx=='brake' and desired<.2)


def sync(client,commands):
    for response in client.apply_batch_sync(commands,False):
        if response.has_error():raise RuntimeError(response.error)


def make_decision(policy, history, bundle):
    if hasattr(policy, 'decide_bundle'):
        return policy.decide_bundle(history, bundle)
    return policy(history, bundle['candidates'])


def run_branch(client,world,planner,spec,kind,action,folder,bundle,*,lead_ticks=0,npc_policy=npc_control,
               decision_policy=None, refresh_ticks=None, duration_ticks=50, candidate_override=None):
    folder.mkdir(parents=True,exist_ok=False)
    sensors=[];actors=[];events=[];rows=[];images=queue.Queue();samples=[]
    decisions=[];initial_bundle=bundle;selected=action;last_refresh=0
    try:
        for model,lane,s,side,walker in [
            ('vehicle.tesla.model3',spec['lane'],spec['ego_s'],0.,False),
            ('walker.pedestrian.0001' if kind=='pedestrian' else 'vehicle.audi.tt',spec['other_lane'],
             spec['other_s'],spec['offset'],kind=='pedestrian')]:
            actors.append(spawn(world,model,lane,s,side,walker))
        ego,other=actors
        cam=planner.agent.sensors()[0];bp=world.get_blueprint_library().find('sensor.camera.rgb')
        for key,val in [('image_size_x',cam['width']),('image_size_y',cam['height']),('fov',cam['fov']),('sensor_tick','0.05')]:
            bp.set_attribute(key,str(val))
        tr=carla.Transform(carla.Location(x=cam['x'],y=cam['y'],z=cam['z']),
                           carla.Rotation(pitch=cam['pitch'],yaw=cam['yaw'],roll=cam['roll']))
        camera=world.spawn_actor(bp,tr,attach_to=ego);sensors.append(camera);camera.listen(images.put)
        col=world.spawn_actor(world.get_blueprint_library().find('sensor.other.collision'),carla.Transform(),attach_to=ego)
        sensors.append(col);col.listen(lambda ev:events.append((ev.frame,ev.other_actor.type_id)))
        hold=[carla.command.ApplyVehicleControl(a.id,carla.VehicleControl(brake=1.,manual_gear_shift=True,gear=1))
              for a in actors if a.type_id.startswith('vehicle.')]
        for _ in range(40):
            sync(client,hold);world.tick()
        initial=[]
        for actor,v in [(ego,spec['ego_speed']),(other,spec['other_speed'])]:
            if actor.type_id.startswith('vehicle.'):
                f=actor.get_transform().get_forward_vector()
                initial.extend([carla.command.ApplyVehicleControl(actor.id,carla.VehicleControl(manual_gear_shift=True,gear=1)),
                                carla.command.ApplyTargetVelocity(actor.id,carla.Vector3D(x=f.x*v,y=f.y*v))])
        sync(client,initial)
        first=world.tick();boundary=first+20+lead_ticks
        for step in range(-20-lead_ticks,duration_ticks+1):
            frame=boundary+step
            e,n=snapshot(ego),snapshot(other)
            img=images.get(timeout=15)
            while img.frame<frame:img=images.get(timeout=15)
            if img.frame!=frame:raise RuntimeError('RGB desynchronised')
            route_s=spec['lane'].project(xy(e))
            lateral_error=float(np.linalg.norm(xy(e)-spec['lane'].pose(route_s)[0][:2]))
            row=dict(lateral_error=lateral_error,step=step,frame=frame,time=step*DT,ego=e,other=n,
                     clearance=MultiPoint(e['box']).convex_hull.distance(MultiPoint(n['box']).convex_hull),
                     route_s=spec['lane'].project(xy(e)))
            if step>=-20 and step%5==0:
                path=folder/f'rgb_{step+20:03d}.jpg'
                bgr=np.frombuffer(img.raw_data,np.uint8).reshape(img.height,img.width,4)[:,:,:3]
                if not cv2.imwrite(str(path),bgr):raise IOError(str(path))
                row['rgb']=path.name
                if step<=0 or decision_policy is not None:samples.append((cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB),speed(e),math.radians(e['yaw'])))
            refresh=step==0 or (refresh_ticks and 0<step<duration_ticks and step%refresh_ticks==0)
            if refresh:
                ref=e
                last_refresh=step
                if step and candidate_override is not None:
                    bundle=candidate_override(step,(rows+[row])[-21:],decisions)
                elif step:
                    bundle=None
                if bundle is None:
                    targets=np.stack([(spec['lane'].pose(row['route_s']+a)[0][:2]-xy(e)) @ matrix(e['yaw']) for a in (12,25)])
                    bundle=planner.predict(samples[-5:],targets,1 if kind=='left' else 4)
                if step==0:initial_bundle=bundle
                if decision_policy is not None:
                    decision=make_decision(decision_policy,(rows+[row])[-21:],bundle)
                    selected=decision['choice']
                    decisions.append(dict(step=step,decision=decision,bundle=bundle))
            if step<duration_ticks:
                ctrl=cruise(e,spec['lane'],spec['ego_speed']) if step<0 else follow(bundle['candidates'][selected],(step-last_refresh)*DT,e,ref,selected)
                nc=npc_policy(kind,spec,(step+lead_ticks)*DT,e,n)
                npc_cmd=carla.command.ApplyWalkerControl if kind=='pedestrian' else carla.command.ApplyVehicleControl
                sync(client,[carla.command.ApplyVehicleControl(ego.id,ctrl),npc_cmd(other.id,nc)])
                row['control']=[ctrl.steer,ctrl.throttle,ctrl.brake]
            if step>=-20:rows.append(row)
            if step<duration_ticks and world.tick()!=frame+1:raise RuntimeError('Foreign world tick')
        # Flush asynchronous collision callbacks, filtering strictly by frame below.
        for _ in range(3):world.tick()
        col.stop()
        measured=[dict(step=f-boundary,other=typ) for f,typ in events if first<=f<=boundary+duration_ticks]
        write(folder/'clip.json',dict(rows=rows,collisions=measured,kind=kind,action=action,
              map=world.get_map().name,site=spec['site'],ego_speed=spec['ego_speed'],other_s=spec['other_s'],
              **({'decisions':decisions} if decision_policy is not None else {})))
        return initial_bundle
    finally:
        for a in reversed(sensors):
            if a.is_listening:a.stop()
            a.destroy()
        for a in reversed(actors):a.destroy()
        world.tick()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--stop',type=int,default=2);args=parser.parse_args();root=args.root.resolve();root.mkdir(parents=True,exist_ok=True)
    c=carla.Client('127.0.0.1',34670);c.set_timeout(45);world=c.get_world()
    print('CURRENT_MAP',world.get_map().name,flush=True)
    if world.get_map().name.split('/')[-1]!='Town03':
        world=c.load_world('Town03')
    print('LOADED_MAP',world.get_map().name,flush=True)
    opt=world.get_settings();opt.synchronous_mode=True;opt.fixed_delta_seconds=DT;opt.substepping=True
    opt.max_substep_delta_time=.01;opt.max_substeps=10;world.apply_settings(opt);world.set_weather(carla.WeatherParameters.ClearNoon)
    straight,left=find_sites(world);print('SITES',len(straight),len(left),flush=True)
    planner=FrozenPlanner()
    for i in range(args.start,args.stop):
        for kind in KINDS:
            group=root/f'{kind}_{i:03d}';group.mkdir(exist_ok=True)
            spec=settings_for(kind,i,straight,left)
            plan=group/'plan.json'
            bundle=json.loads(plan.read_text()) if plan.exists() else None
            for action in ACTIONS:
                target=group/action
                if (target/'clip.json').exists() and bundle:continue
                if target.exists():target.rename(group/f'{action}_incomplete_{time.time_ns()}')
                print('BEGIN',group.name,action,flush=True)
                bundle=run_branch(c,world,planner,spec,kind,action,target,bundle)
                if not plan.exists():write(plan,bundle)
            print('GROUP_DONE',group.name,flush=True)
    print('COLLECTION_DONE',flush=True)


if __name__=='__main__':main()
