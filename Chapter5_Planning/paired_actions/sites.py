"""Select real driving lanes and crossing movements on unsignalized junctions."""
import math
import carla
import numpy as np
from shapely.geometry import LineString, Point


def xyz(wp):
    p=wp.transform.location
    return [p.x,p.y,p.z]


class Lane:
    def __init__(self, points):
        self.points=np.asarray(points)
        self.line=LineString(self.points[:,:2])
        self.s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(self.points[:,:2],axis=0),axis=1))]
    def project(self,p):
        return self.line.project(Point(p[:2]))
    def pose(self,s,side=0):
        s=np.clip(s,0,self.line.length)
        p=np.array([np.interp(s,self.s,self.points[:,i]) for i in range(3)])
        v=self.line.interpolate(min(self.line.length,s+.4))
        u=self.line.interpolate(max(0,s-.4))
        yaw=math.atan2(v.y-u.y,v.x-u.x)
        p[:2]+=side*np.array([-math.sin(yaw),math.cos(yaw)])
        return p,yaw


def flank(wp,n,back=False):
    out=[]
    for _ in range(n):
        options=wp.previous(1.) if back else wp.next(1.)
        if not options: break
        wp=sorted(options,key=lambda w:(w.road_id,w.lane_id,w.s))[0]
        out.append(wp)
    return list(reversed(out)) if back else out


def wrap(deg):
    return (deg+180)%360-180


def find_sites(world):
    road=world.get_map()
    straight=[]
    for tr in road.get_spawn_points():
        a=road.get_waypoint(tr.location)
        adj=a.get_right_lane()
        if adj is None or adj.lane_type!=carla.LaneType.Driving or a.lane_id*adj.lane_id<=0: continue
        points=[a]+flank(a,65)
        if len(points)!=66 or any(w.is_junction or abs(wrap(w.transform.rotation.yaw-tr.rotation.yaw))>5 for w in points): continue
        straight.append(((a.road_id,a.lane_id,a.s),Lane([xyz(w) for w in points]),adj.transform.location.distance(a.transform.location)))
    # Spawn points can be sparse; try sampled lane waypoints as well.
    if not straight:
        for a in road.generate_waypoints(12.):
            adj=a.get_right_lane()
            if adj is None or adj.lane_type!=carla.LaneType.Driving or a.lane_id*adj.lane_id<=0: continue
            points=[a]+flank(a,55)
            if len(points)==56 and not any(w.is_junction or abs(wrap(w.transform.rotation.yaw-a.transform.rotation.yaw))>5 for w in points):
                straight.append(((a.road_id,a.lane_id,a.s),Lane([xyz(w) for w in points]),adj.transform.location.distance(a.transform.location)))
    if not straight: raise RuntimeError('No two-lane straight')
    straight.sort(key=lambda x:x[0])
    junctions={}
    for a in road.generate_waypoints(3.):
        if a.is_junction:
            j=a.get_junction();junctions[j.id]=j
    left=[]
    for jid,j in sorted(junctions.items()):
        if world.get_traffic_lights_in_junction(jid): continue
        movements=[]
        for a,b in j.get_waypoints(carla.LaneType.Driving):
            w=a; core=[a]
            for _ in range(120):
                if w.transform.location.distance(b.transform.location)<1.5: break
                opt=[x for x in w.next(1.) if x.road_id==a.road_id and x.lane_id==a.lane_id]
                if not opt: break
                w=opt[0]; core.append(w)
            if w.transform.location.distance(b.transform.location)>2.5: continue
            points=flank(a,40,True)+core+[b]+flank(b,35)
            if len(points)<60: continue
            lane=Lane([xyz(x) for x in points])
            movements.append((wrap(b.transform.rotation.yaw-a.transform.rotation.yaw),a.transform.rotation.yaw,lane))
        for angle,yaw,ego in movements:
            if not -145<angle<-40: continue
            for turn,heading,opposing in movements:
                if abs(turn)>22 or abs(wrap(yaw-heading))<145: continue
                hit=ego.line.intersection(opposing.line)
                if hit.geom_type!='Point': continue
                s=ego.line.project(hit);q=opposing.line.project(hit)
                if s>29 and q>30 and ego.line.length-s>13 and opposing.line.length-q>13:
                    left.append((jid,ego,opposing,s,q))
    if not left: raise RuntimeError('No unsignalized left with opposing traffic')
    return straight,left
