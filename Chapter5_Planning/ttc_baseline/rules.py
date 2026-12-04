"""Constant-velocity time to envelope overlap, using observed position and velocity."""
from math import cos, sin

RULES = {
    'ttc_15': dict(warn_s=1.5, brake_s=.75, lateral_guard=True),
    'ttc_25': dict(warn_s=2.5, brake_s=1.25, lateral_guard=True),
    'longitudinal_25': dict(warn_s=2.5, brake_s=1.25, lateral_guard=False),
}
LONGITUDINAL_MARGIN = .5
LATERAL_MARGIN = .25


def project(x, y, axis):
    return x*axis[0] + y*axis[1]


def projection(box, axis):
    points = [project(x,y,axis) for x,y in box]
    return min(points), max(points)


def overlap_interval(ego, other, rate, margin, max_time):
    # The signed displacement of the other interval relative to the ego interval is rate * t.
    low = ego[0] - other[1] - margin
    high = ego[1] - other[0] + margin
    if abs(rate) < 1e-7:
        return (0., max_time) if low <= 0 <= high else None
    start, end = sorted((low/rate, high/rate))
    start, end = max(0., start), min(max_time, end)
    return (start, end) if start <= end else None


class TimeToCollision:
    def __init__(self, rule_id, lane_heading_rad):
        self.rule = RULES[rule_id]
        self.heading = lane_heading_rad

    def __call__(self, history, candidates):
        ego, other = history[-1]['ego'], history[-1]['other']
        yaw = self.heading(history[-1]['route_s'])
        long_axis = (cos(yaw), sin(yaw))
        lat_axis = (-long_axis[1], long_axis[0])
        dv = (other['vx']-ego['vx'],other['vy']-ego['vy'])
        max_time = self.rule['warn_s']
        interval = overlap_interval(projection(ego['box'], long_axis), projection(other['box'], long_axis),
                                    project(*dv,long_axis), LONGITUDINAL_MARGIN, max_time)
        lateral = (0., max_time)
        if self.rule['lateral_guard']:
            lateral = overlap_interval(projection(ego['box'], lat_axis), projection(other['box'], lat_axis),
                                       project(*dv,lat_axis), LATERAL_MARGIN, max_time)
        time_to_overlap = None
        if interval is not None and lateral is not None:
            entry = max(interval[0],lateral[0])
            if entry <= min(interval[1],lateral[1]):
                time_to_overlap = entry
        choice = 'official'
        if time_to_overlap is not None:
            choice = 'brake' if time_to_overlap <= self.rule['brake_s'] else 'slower'
        return dict(choice=choice, ttc_s=time_to_overlap, lane_heading_rad=yaw)
