# -*- coding: utf-8 -*-
"""
整场任务规划（纯算法，不依赖 ROS）。
- 工位：每个工位挂在一个路口上，并有一个“停靠点”（车中心停在哪、车头朝哪）。
- 任务序列：按顺序依次去各工位，最后返回启停区。
- 每一段：当前位置 -> 出发路口 -> (路网 Dijkstra，自动绕开堵死路段/插入偏移点) -> 目标路口 -> 工位停靠点。
"""
import math
from typing import Dict, List, Optional, Tuple

from .core import NODES

RETURN_KEY = "返回启停区"

# CAL16 坐标 (x_mm / 1000, 2.4 - y_mm / 1000)
DEFAULT_STATIONS: Dict[str, Dict] = {
    "二维码板": {"node": 6, "x": 2.10, "y": 1.20, "yaw_deg": -90.0, "face_start": True},
    "原料区": {"node": 8, "x": 1.20, "y": 2.02, "yaw_deg": 180.0},
    "粗加工区": {"node": 2, "x": 1.20, "y": 0.35, "yaw_deg": 0.0},
    "暂存区": {"node": 4, "x": 0.35, "y": 1.20, "yaw_deg": -90.0},
}

DEFAULT_START_ZONES: Dict[int, Dict] = {
    1: {"node": 9, "x": 2.25, "y": 2.25, "yaw_deg": -90.0},
    2: {"node": 3, "x": 2.25, "y": 0.15, "yaw_deg": 90.0},
}

# 路口用于判断通断。中间航点保留固件的直行段，以及距粗加工站 5 cm 的接近点。
CAL16 = {
    (9,6): ([9,6], [(2.10,2.10)]), (3,6): ([3,6], [(2.10,.30)]),
    (6,8): ([6,5,8], [(1.20,1.20)]),
    (8,2): ([8,5,2], [(1.20,.40)]),
    (2,4): ([2,1,4], [(.35,.35)]),
    (4,8): ([4,5,8], [(1.20,1.20)]),
    (4,9): ([4,5,6,9], [(2.10,1.20),(2.10,2.10)]),
    (4,3): ([4,5,6,3], [(2.10,1.20),(2.10,.30)]),
}

DEFAULT_SEQUENCE: List[str] = [
    "二维码板", "原料区", "粗加工区", "暂存区",
    "原料区", "粗加工区", "暂存区", RETURN_KEY,
]


def opening_pose(cfg, zone):
    """Rotate the zone 1 sensor offset with the vehicle for the other start."""
    starts = MissionPlanner(cfg).start_zones
    a,b = starts[1],starts[int(zone)]
    dx = float(cfg.get("lidar_x",2.25))-a["x"]
    dy = float(cfg.get("lidar_y",2.25))-a["y"]
    deg = b["yaw_deg"]-a["yaw_deg"]
    s,c = math.sin(math.radians(deg)),math.cos(math.radians(deg))
    return (b["x"]+c*dx-s*dy, b["y"]+s*dx+c*dy, float(cfg.get("lidar_yaw_deg",-86.))+deg)


def _dedupe(points: List[Tuple[float, float]], tol: float = 0.03) -> List[Tuple[float, float]]:
    """去掉挨得太近的重复航点；终点（工位停靠点）必须精确保留。"""
    out: List[Tuple[float, float]] = []
    for p in points[:-1]:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > tol:
            out.append((round(p[0], 4), round(p[1], 4)))
    goal = (round(points[-1][0], 4), round(points[-1][1], 4))
    if len(out) > 1 and math.hypot(goal[0] - out[-1][0], goal[1] - out[-1][1]) <= tol:
        out[-1] = goal
    else:
        out.append(goal)
    return out


def _polyline_len(points: List[Tuple[float, float]]) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


class MissionPlanner:
    def __init__(self, cfg: Optional[Dict] = None):
        cfg = cfg or {}
        self.stations: Dict[str, Dict] = {k: dict(v) for k, v in DEFAULT_STATIONS.items()}
        for name, st in (cfg.get("stations") or {}).items():
            base = self.stations.get(name, {})
            base.update(st)
            self.stations[name] = base

        self.start_zones: Dict[int, Dict] = {k: dict(v) for k, v in DEFAULT_START_ZONES.items()}
        for k, st in (cfg.get("start_zones") or {}).items():
            base = self.start_zones.get(int(k), {})
            base.update(st)
            self.start_zones[int(k)] = base

        self.sequence: List[str] = list(cfg.get("mission_sequence") or DEFAULT_SEQUENCE)
        for name in self.sequence:
            if name != RETURN_KEY and name not in self.stations:
                raise ValueError("任务序列里的工位 '%s' 没有在 stations 中定义" % name)

    def target_of(self, name: str, start_zone: int) -> Dict:
        if name == RETURN_KEY:
            return self.start_zones[int(start_zone)]
        st = self.stations[name]
        if st.get("face_start"):
            return dict(st, yaw_deg=self.start_zones[int(start_zone)]["yaw_deg"])
        return st

    def plan_leg(
        self,
        core,
        from_xy: Tuple[float, float],
        from_node: int,
        target_name: str,
        start_zone: int,
        seg_status: Dict[str, Dict],
        node_status: Dict[int, Dict],
        leg_index: int = 0,
    ) -> Dict:
        tgt = self.target_of(target_name, start_zone)
        goal = int(tgt["node"])
        end = (float(tgt["x"]), float(tgt["y"]))
        template = CAL16.get((from_node, goal))
        route = None
        if template:
            chain, via = template
            wps = _dedupe([tuple(from_xy), *via, end])
            if (all(node_status[n]["status"] == "clear" for n in chain)
                    and all(seg_status[f"S{min(a,b)}{max(a,b)}"]["status"] == "clear"
                            for a,b in zip(chain,chain[1:])) and core.path_clear(wps)):
                route = (list(chain), wps, "CAL16")
        if route is None:
            rt = core.plan_route(from_node, goal, seg_status, node_status)
            if rt["reachable"]:
                # Eliminate collinear junction overshoot at the two dock connectors.
                # Never cut a corner. Always recheck the resulting swept segments.
                wps = []
                approach = (end[0], round(end[1]+.05,4)) if goal==2 else end
                for pt in _dedupe([tuple(from_xy), *rt["waypoints"], approach], tol=1e-6):
                    while len(wps)>=2 and any(wps[-2][k]==wps[-1][k]==pt[k] for k in (0,1)):
                        wps.pop()
                    if not wps or wps[-1]!=pt:
                        wps.append(pt)
                if goal==2:
                    wps.append(end)
                if core.path_clear(wps):
                    route = (rt["node_chain"], wps, "detour")
        leg = {
            "index": leg_index,
            "target": target_name,
            "from_node": from_node,
            "to_node": int(tgt["node"]),
            "yaw_deg": float(tgt["yaw_deg"]),
            "reachable": route is not None,
            "node_chain": route[0] if route else [],
            "mode": route[2] if route else "blocked",
            "waypoints": [],
            "length": None,
            "warning": "",
        }
        if route is None:
            leg["warning"] = "路口%d 到 %d 无可用通道或停靠空间" % (from_node, goal)
            return leg

        wps = route[1]
        leg["waypoints"] = [list(p) for p in wps]
        leg["length"] = round(_polyline_len(wps), 3)
        if node_status[int(tgt["node"])]["status"] != "clear":
            leg["warning"] = "目标工位门口(路口%d)有障碍物，停靠时注意" % int(tgt["node"])
        return leg

    def plan_sequence(
        self,
        core,
        start_zone: int,
        seg_status: Dict[str, Dict],
        node_status: Dict[int, Dict],
        from_index: int = 0,
        from_xy: Optional[Tuple[float, float]] = None,
        from_node: Optional[int] = None,
    ) -> List[Dict]:
        """从第 from_index 段开始，规划剩余全部路段（用于预览）。"""
        if from_xy is None or from_node is None:
            sz = self.start_zones[int(start_zone)]
            from_xy, from_node = (sz["x"], sz["y"]), int(sz["node"])
        legs: List[Dict] = []
        for i in range(from_index, len(self.sequence)):
            name = self.sequence[i]
            leg = self.plan_leg(core, from_xy, from_node, name, start_zone, seg_status, node_status, i)
            legs.append(leg)
            if not leg["reachable"]:
                break
            tgt = self.target_of(name, start_zone)
            from_xy, from_node = (tgt["x"], tgt["y"]), int(tgt["node"])
        return legs

    @staticmethod
    def nearest_node(x: float, y: float) -> int:
        return min(NODES, key=lambda n: math.hypot(NODES[n]["x"] - x, NODES[n]["y"] - y))
