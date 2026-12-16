# -*- coding: utf-8 -*-
"""
纯算法核心模块（不依赖 ROS 2），可在任意 Python 环境进行单测与仿真。
包含：
1. 极坐标扫描点 -> 地图坐标转换与场地/禁行区/固定设施过滤
2. 多帧滞回栅格累积（+2/-1，上限20，阈值5）
3. 8邻域连通域聚类 + 视线方向半厚度中心补偿
4. 25块场地网格（9路口 + 12路段 + 4黄色禁行区）状态判定（通 / 偏移通过 / 堵死）
5. 基于路网的 Dijkstra 最短路径规划（含偏移绕障点自动生成）
"""
from collections import deque
import heapq
import math
from typing import Dict, List, Optional, Tuple


# 5x5 网格边界 (单位: m)
BANDS = [
    (0.00, 0.55),
    (0.55, 1.00),
    (1.00, 1.40),
    (1.40, 1.85),
    (1.85, 2.40),
]

# 9 个路口定义: id -> (name, x_center, y_center, col_idx, row_idx)
# row_idx, col_idx 取值 0, 2, 4 对应 BANDS 中的第 0, 2, 4 段
NODES: Dict[int, Dict] = {
    1: {"id": 1, "name": "路口1(左下)", "x": 0.275, "y": 0.275, "col": 0, "row": 0, "bounds": (0.00, 0.55, 0.00, 0.55)},
    2: {"id": 2, "name": "路口2(下中/粗加工区)", "x": 1.200, "y": 0.275, "col": 2, "row": 0, "bounds": (1.00, 1.40, 0.00, 0.55)},
    3: {"id": 3, "name": "路口3(右下/启停区2)", "x": 2.125, "y": 0.275, "col": 4, "row": 0, "bounds": (1.85, 2.40, 0.00, 0.55)},
    4: {"id": 4, "name": "路口4(左中/暂存区)", "x": 0.275, "y": 1.200, "col": 0, "row": 2, "bounds": (0.00, 0.55, 1.00, 1.40)},
    5: {"id": 5, "name": "路口5(中心十字)", "x": 1.200, "y": 1.200, "col": 2, "row": 2, "bounds": (1.00, 1.40, 1.00, 1.40)},
    6: {"id": 6, "name": "路口6(右中/二维码)", "x": 2.125, "y": 1.200, "col": 4, "row": 2, "bounds": (1.85, 2.40, 1.00, 1.40)},
    7: {"id": 7, "name": "路口7(左上)", "x": 0.275, "y": 2.125, "col": 0, "row": 4, "bounds": (0.00, 0.55, 1.85, 2.40)},
    8: {"id": 8, "name": "路口8(上中/原料区)", "x": 1.200, "y": 2.125, "col": 2, "row": 4, "bounds": (1.00, 1.40, 1.85, 2.40)},
    9: {"id": 9, "name": "路口9(右上/启停区1)", "x": 2.125, "y": 2.125, "col": 4, "row": 4, "bounds": (1.85, 2.40, 1.85, 2.40)},
}

# 4 个黄色禁行区 (米色方块)
NO_DRIVE_ZONES: List[Dict] = [
    {"name": "左下禁行区", "x_min": 0.55, "x_max": 1.00, "y_min": 0.55, "y_max": 1.00},
    {"name": "右下禁行区", "x_min": 1.40, "x_max": 1.85, "y_min": 0.55, "y_max": 1.00},
    {"name": "左上禁行区", "x_min": 0.55, "x_max": 1.00, "y_min": 1.40, "y_max": 1.85},
    {"name": "右上禁行区", "x_min": 1.40, "x_max": 1.85, "y_min": 1.40, "y_max": 1.85},
]

# 12 条路段定义:
# axis='x' 表示沿 x 方向行进，横截面为 y 方向 [cross_min, cross_max]
# axis='y' 表示沿 y 方向行进，横截面为 x 方向 [cross_min, cross_max]
SEGMENTS: List[Dict] = [
    {"id": "S12", "name": "下环左段(1-2)", "u": 1, "v": 2, "axis": "x", "bounds": (0.55, 1.00, 0.00, 0.55), "cross": (0.00, 0.55)},
    {"id": "S23", "name": "下环右段(2-3)", "u": 2, "v": 3, "axis": "x", "bounds": (1.40, 1.85, 0.00, 0.55), "cross": (0.00, 0.55)},
    {"id": "S45", "name": "中横左段(4-5)", "u": 4, "v": 5, "axis": "x", "bounds": (0.55, 1.00, 1.00, 1.40), "cross": (1.00, 1.40)},
    {"id": "S56", "name": "中横右段(5-6)", "u": 5, "v": 6, "axis": "x", "bounds": (1.40, 1.85, 1.00, 1.40), "cross": (1.00, 1.40)},
    {"id": "S78", "name": "上环左段(7-8)", "u": 7, "v": 8, "axis": "x", "bounds": (0.55, 1.00, 1.85, 2.40), "cross": (1.85, 2.40)},
    {"id": "S89", "name": "上环右段(8-9)", "u": 8, "v": 9, "axis": "x", "bounds": (1.40, 1.85, 1.85, 2.40), "cross": (1.85, 2.40)},
    {"id": "S14", "name": "左环下段(1-4)", "u": 1, "v": 4, "axis": "y", "bounds": (0.00, 0.55, 0.55, 1.00), "cross": (0.00, 0.55)},
    {"id": "S47", "name": "左环上段(4-7)", "u": 4, "v": 7, "axis": "y", "bounds": (0.00, 0.55, 1.40, 1.85), "cross": (0.00, 0.55)},
    {"id": "S25", "name": "中竖下段(2-5)", "u": 2, "v": 5, "axis": "y", "bounds": (1.00, 1.40, 0.55, 1.00), "cross": (1.00, 1.40)},
    {"id": "S58", "name": "中竖上段(5-8)", "u": 5, "v": 8, "axis": "y", "bounds": (1.00, 1.40, 1.40, 1.85), "cross": (1.00, 1.40)},
    {"id": "S36", "name": "右环下段(3-6)", "u": 3, "v": 6, "axis": "y", "bounds": (1.85, 2.40, 0.55, 1.00), "cross": (1.85, 2.40)},
    {"id": "S69", "name": "右环上段(6-9)", "u": 6, "v": 9, "axis": "y", "bounds": (1.85, 2.40, 1.40, 1.85), "cross": (1.85, 2.40)},
]

STATIONS: Dict[str, int] = {
    "启停区1": 9,
    "启停区2": 3,
    "二维码板": 6,
    "原料区": 8,
    "暂存区": 4,
    "粗加工区": 2,
}


class FieldObstacleCore:
    """障碍物检测与路网规划核心类。"""

    def __init__(self, config: Optional[Dict] = None):
        cfg = config or {}
        self.field_w = float(cfg.get("field_w", 2.40))
        self.field_h = float(cfg.get("field_h", 2.40))
        self.res = float(cfg.get("grid_res", 0.02))
        self.nx = int(round(self.field_w / self.res))
        self.ny = int(round(self.field_h / self.res))

        self.edge_margin = float(cfg.get("edge_margin", 0.05))
        self.min_range = float(cfg.get("min_range", 0.12))
        self.max_range = float(cfg.get("max_range", 3.50))

        self.hit_inc = int(cfg.get("hit_inc", 2))
        self.hit_dec = int(cfg.get("hit_dec", 1))
        self.hit_max = int(cfg.get("hit_max", 20))
        self.hit_th = int(cfg.get("hit_th", 5))
        self.min_cluster_cells = int(cfg.get("min_cluster_cells", 2))

        # 障碍物中心补偿（默认圆柱直径 0.08m -> 半径补偿 0.04m）
        self.obstacle_half_depth = float(cfg.get("obstacle_half_depth", 0.04))

        # 车辆通行参数（默认车宽 0.26m，安全余量 0.04m -> 需至少 0.30m 空隙）
        self.vehicle_width = float(cfg.get("vehicle_width", 0.26))
        self.clearance_margin = float(cfg.get("clearance_margin", 0.04))
        self.vehicle_length = float(cfg.get("vehicle_length", 0.30))
        self.obstacles = ()

        # 雷达屏蔽角度列表 [(deg_min, deg_max), ...] 和忽略矩形 [(x0, y0, x1, y1), ...]
        self.blind_angle_deg: List[Tuple[float, float]] = cfg.get("blind_angle_deg", [])
        self.ignore_zones: List[Tuple[float, float, float, float]] = cfg.get("ignore_zones", [])

        # 累积命中矩阵 hits[iy][ix] 及每格最新精确点坐标 cell_pt[iy][ix]
        self.hits: List[List[int]] = [[0] * self.nx for _ in range(self.ny)]
        self.cell_pt: Dict[Tuple[int, int], Tuple[float, float]] = {}

    def reset_hits(self):
        self.hits = [[0] * self.nx for _ in range(self.ny)]
        self.cell_pt.clear()

    def _angle_blind(self, ang_rad: float) -> bool:
        if not self.blind_angle_deg:
            return False
        deg = math.degrees(ang_rad)
        while deg > 180.0:
            deg -= 360.0
        while deg < -180.0:
            deg += 360.0
        for a0, a1 in self.blind_angle_deg:
            if a0 <= deg <= a1:
                return True
        return False

    def transform_and_filter(
        self,
        ranges: List[float],
        angle_min: float,
        angle_increment: float,
        lidar_x: float,
        lidar_y: float,
        lidar_yaw: float,
    ) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
        """
        将极坐标转换为地图坐标，并分离出：
        - kept_points: 场内有效候选障碍点
        - excluded_points: 场外/围挡/忽略区被排除的点（供 RViz 灰色显示）
        """
        kept: List[Tuple[float, float]] = []
        excluded: List[Tuple[float, float]] = []
        em = self.edge_margin
        fw, fh = self.field_w, self.field_h

        for idx, r in enumerate(ranges):
            if not math.isfinite(r) or r < self.min_range or r > self.max_range:
                continue
            ang = angle_min + idx * angle_increment
            if self._angle_blind(ang):
                continue
            world_ang = lidar_yaw + ang
            px = lidar_x + r * math.cos(world_ang)
            py = lidar_y + r * math.sin(world_ang)

            # 场外或贴近边界（围挡）
            if not (em < px < fw - em and em < py < fh - em):
                if -0.3 <= px <= fw + 0.3 and -0.3 <= py <= fh + 0.3:
                    excluded.append((px, py))
                continue

            # 固定忽略区
            in_ignore = False
            for x0, y0, x1, y1 in self.ignore_zones:
                if x0 <= px <= x1 and y0 <= py <= y1:
                    in_ignore = True
                    break
            if in_ignore:
                excluded.append((px, py))
                continue

            kept.append((px, py))

        return kept, excluded

    def update_grid(self, kept_points: List[Tuple[float, float]]) -> List[Tuple[int, int]]:
        """更新多帧累积栅格，返回当前激活的障碍格列表 [(ix, iy), ...]。"""
        hit_bins: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
        for px, py in kept_points:
            ix = int(px / self.res)
            iy = int(py / self.res)
            if 0 <= ix < self.nx and 0 <= iy < self.ny:
                hit_bins.setdefault((ix, iy), []).append((px, py))

        for cell, pts in hit_bins.items():
            mx = sum(p[0] for p in pts) / len(pts)
            my = sum(p[1] for p in pts) / len(pts)
            if cell in self.cell_pt:
                ox, oy = self.cell_pt[cell]
                self.cell_pt[cell] = (0.5 * ox + 0.5 * mx, 0.5 * oy + 0.5 * my)
            else:
                self.cell_pt[cell] = (mx, my)

        active_cells: List[Tuple[int, int]] = []
        inc, dec, hmax, hth = self.hit_inc, self.hit_dec, self.hit_max, self.hit_th
        for iy in range(self.ny):
            row = self.hits[iy]
            for ix in range(self.nx):
                if (ix, iy) in hit_bins:
                    v = row[ix] + inc
                    if v > hmax:
                        v = hmax
                else:
                    v = row[ix] - dec
                    if v <= 0:
                        v = 0
                        self.cell_pt.pop((ix, iy), None)
                row[ix] = v
                if v >= hth:
                    active_cells.append((ix, iy))
        return active_cells

    def cluster_obstacles(
        self,
        active_cells: List[Tuple[int, int]],
        lidar_x: float,
        lidar_y: float,
    ) -> List[Dict]:
        """对激活的障碍格进行 8 邻域连通聚类，并沿雷达视线方向做中心补偿。"""
        cell_set = set(active_cells)
        visited = set()
        clusters: List[Dict] = []

        # 半径 3 格（6cm）邻域聚类，避免 2m 远处 0.9° 激光射线间隔(~3.5cm)把同一障碍物切碎成多个红块
        merge_r = max(1, int(round(0.06 / self.res)))
        neighbors = [
            (dx, dy)
            for dy in range(-merge_r, merge_r + 1)
            for dx in range(-merge_r, merge_r + 1)
            if (dx != 0 or dy != 0) and (dx * dx + dy * dy) <= merge_r * merge_r + 1
        ]

        for cell in active_cells:
            if cell in visited:
                continue
            q = deque([cell])
            visited.add(cell)
            comp = []
            while q:
                cx, cy = q.popleft()
                comp.append((cx, cy))
                for dx, dy in neighbors:
                    nb = (cx + dx, cy + dy)
                    if nb in cell_set and nb not in visited:
                        visited.add(nb)
                        q.append(nb)

            if len(comp) < self.min_cluster_cells:
                continue

            xs = [self.cell_pt.get(c, ((c[0] + 0.5) * self.res, (c[1] + 0.5) * self.res))[0] for c in comp]
            ys = [self.cell_pt.get(c, ((c[0] + 0.5) * self.res, (c[1] + 0.5) * self.res))[1] for c in comp]
            surface_x = sum(xs) / len(xs)
            surface_y = sum(ys) / len(ys)

            # 沿雷达 -> 表面中心方向往后推半个障碍物厚度
            dx = surface_x - lidar_x
            dy = surface_y - lidar_y
            dist = math.hypot(dx, dy)
            if dist > 1e-6 and self.obstacle_half_depth > 0.0:
                cx = surface_x + (dx / dist) * self.obstacle_half_depth
                cy = surface_y + (dy / dist) * self.obstacle_half_depth
            else:
                cx, cy = surface_x, surface_y

            span_x = max(xs) - min(xs) + self.res
            span_y = max(ys) - min(ys) + self.res
            eff_w = max(span_x, self.obstacle_half_depth * 2.0)
            eff_h = max(span_y, self.obstacle_half_depth * 2.0)

            avg_hit = sum(self.hits[c[1]][c[0]] for c in comp) / len(comp)
            conf = min(1.0, avg_hit / float(self.hit_max))

            clusters.append({
                "x": round(cx, 4),
                "y": round(cy, 4),
                "surface_x": round(surface_x, 4),
                "surface_y": round(surface_y, 4),
                "width": round(eff_w, 3),
                "depth": round(eff_h, 3),
                "cells": len(comp),
                "confidence": round(conf, 2),
                "x_min": cx - eff_w * 0.5,
                "x_max": cx + eff_w * 0.5,
                "y_min": cy - eff_h * 0.5,
                "y_max": cy + eff_h * 0.5,
            })

        # 按距离雷达从近到远排序并编号
        clusters.sort(key=lambda o: math.hypot(o["x"] - lidar_x, o["y"] - lidar_y))
        for idx, c in enumerate(clusters, start=1):
            c["id"] = idx
        return clusters

    @staticmethod
    def _boxes_overlap(
        a: Tuple[float, float, float, float],
        b: Tuple[float, float, float, float],
    ) -> bool:
        return not (a[1] <= b[0] or a[0] >= b[1] or a[3] <= b[2] or a[2] >= b[3])

    @staticmethod
    def _largest_gap(
        cross_min: float,
        cross_max: float,
        blocked_intervals: List[Tuple[float, float]],
    ) -> Tuple[float, float]:
        """
        给定通道横截面范围 [cross_min, cross_max] 和被障碍占用的区间列表，
        返回 (最大连续空隙宽度, 该空隙中心坐标)。
        """
        clipped = []
        for s, e in blocked_intervals:
            cs = max(cross_min, min(cross_max, s))
            ce = max(cross_min, min(cross_max, e))
            if ce > cs:
                clipped.append((cs, ce))
        if not clipped:
            return cross_max - cross_min, 0.5 * (cross_min + cross_max)

        clipped.sort(key=lambda iv: iv[0])
        merged = [clipped[0]]
        for s, e in clipped[1:]:
            ps, pe = merged[-1]
            if s <= pe + 1e-6:
                merged[-1] = (ps, max(pe, e))
            else:
                merged.append((s, e))

        gaps: List[Tuple[float, float]] = []
        cur = cross_min
        for s, e in merged:
            if s > cur:
                gaps.append((s - cur, 0.5 * (cur + s)))
            cur = max(cur, e)
        if cross_max > cur:
            gaps.append((cross_max - cur, 0.5 * (cur + cross_max)))

        if not gaps:
            return 0.0, 0.5 * (cross_min + cross_max)
        gaps.sort(key=lambda g: g[0], reverse=True)
        return gaps[0]

    def evaluate_network(self, obstacles: List[Dict]) -> Tuple[Dict[str, Dict], Dict[int, Dict]]:
        """
        评估 12 条路段和 9 个路口的通行状态。
        状态分为：
        - "clear": 无障碍，正常居中通行
        - "offset": 有障碍但最大连续空隙 >= 车宽 + 安全余量，可横向偏移通过
        - "blocked": 最大连续空隙 < 车宽 + 安全余量，路段/路口堵死
        """
        self.obstacles = tuple(dict(o) for o in obstacles)
        req_width = max(self.vehicle_length, self.vehicle_width + self.clearance_margin)

        segment_status: Dict[str, Dict] = {}
        for seg in SEGMENTS:
            bx0, bx1, by0, by1 = seg["bounds"]
            cmin, cmax = seg["cross"]
            total_w = cmax - cmin
            blocked_ivs: List[Tuple[float, float]] = []
            hit_obs_ids: List[int] = []

            for obs in obstacles:
                obox = (obs["x_min"], obs["x_max"], obs["y_min"], obs["y_max"])
                if self._boxes_overlap((bx0, bx1, by0, by1), obox):
                    hit_obs_ids.append(obs["id"])
                    if seg["axis"] == "x":
                        blocked_ivs.append((obs["y_min"], obs["y_max"]))
                    else:
                        blocked_ivs.append((obs["x_min"], obs["x_max"]))

            if not blocked_ivs:
                segment_status[seg["id"]] = {
                    "id": seg["id"],
                    "name": seg["name"],
                    "u": seg["u"],
                    "v": seg["v"],
                    "axis": seg["axis"],
                    "status": "clear",
                    "status_cn": "通",
                    "free_width": round(total_w, 3),
                    "pass_coord": round(0.5 * (cmin + cmax), 3),
                    "obstacles": [],
                }
            else:
                max_gap, gap_center = self._largest_gap(cmin, cmax, blocked_ivs)
                if max_gap >= req_width:
                    st, st_cn = "offset", "偏移通过"
                else:
                    st, st_cn = "blocked", "堵"
                segment_status[seg["id"]] = {
                    "id": seg["id"],
                    "name": seg["name"],
                    "u": seg["u"],
                    "v": seg["v"],
                    "axis": seg["axis"],
                    "status": st,
                    "status_cn": st_cn,
                    "free_width": round(max_gap, 3),
                    "pass_coord": round(gap_center, 3),
                    "obstacles": hit_obs_ids,
                }

        node_status: Dict[int, Dict] = {}
        for nid, nd in NODES.items():
            bx0, bx1, by0, by1 = nd["bounds"]
            c_x, c_y = nd["x"], nd["y"]
            hit_obs_ids = []
            blocked_x = []
            blocked_y = []
            for obs in obstacles:
                obox = (obs["x_min"], obs["x_max"], obs["y_min"], obs["y_max"])
                if self._boxes_overlap((bx0, bx1, by0, by1), obox):
                    hit_obs_ids.append(obs["id"])
                    blocked_x.append((obs["x_min"], obs["x_max"]))
                    blocked_y.append((obs["y_min"], obs["y_max"]))

            if not hit_obs_ids:
                node_status[nid] = {
                    "id": nid,
                    "name": nd["name"],
                    "status": "clear",
                    "status_cn": "通",
                    "x": c_x,
                    "y": c_y,
                    "obstacles": [],
                }
            else:
                gap_x, gx_center = self._largest_gap(bx0, bx1, blocked_x)
                gap_y, gy_center = self._largest_gap(by0, by1, blocked_y)
                if gap_x >= req_width or gap_y >= req_width:
                    node_status[nid] = {
                        "id": nid,
                        "name": nd["name"],
                        "status": "offset",
                        "status_cn": "偏移通过",
                        "x": round(gx_center if gap_x >= req_width else c_x, 3),
                        "y": round(gy_center if gap_y >= req_width else c_y, 3),
                        "obstacles": hit_obs_ids,
                    }
                else:
                    node_status[nid] = {
                        "id": nid,
                        "name": nd["name"],
                        "status": "blocked",
                        "status_cn": "堵",
                        "x": c_x,
                        "y": c_y,
                        "obstacles": hit_obs_ids,
                    }

        return segment_status, node_status

    def path_clear(self, points):
        """Check the entire centreline against expanded boxes, including both connectors."""
        pad = max(self.vehicle_length, self.vehicle_width + self.clearance_margin) / 2 - 1e-8
        if not points or any(not (pad <= x <= self.field_w-pad and pad <= y <= self.field_h-pad)
                             for x,y in points):
            return False
        for box in (*NO_DRIVE_ZONES, *self.obstacles):
            xmin,xmax = box["x_min"]-pad, box["x_max"]+pad
            ymin,ymax = box["y_min"]-pad, box["y_max"]+pad
            for (x,y),(a,b) in zip(points, points[1:] or points):
                lo,hi = 0.,1.
                for p,d,l,r in ((x,a-x,xmin,xmax),(y,b-y,ymin,ymax)):
                    if abs(d)<1e-12:
                        if p<l or p>r:
                            lo,hi = 1.,0.
                            break
                    else:
                        u,v = (l-p)/d,(r-p)/d
                        lo,hi = max(lo,min(u,v)),min(hi,max(u,v))
                if lo <= hi:
                    return False
        return True

    @staticmethod
    def edge_points(u,v,st,nodes):
        a,b = [(nodes[n]["x"],nodes[n]["y"]) for n in (u,v)]
        if st["status"] == "offset":
            cross = st["pass_coord"]
        else:
            cross = NODES[u]["y" if st["axis"]=="x" else "x"]
        lane = [(x,cross) if st["axis"]=="x" else (cross,y) for x,y in (a,b)]
        path = [a]
        for p in (*lane,b):
            if p != path[-1]:
                path.append(p)
        return path

    def plan_route(
        self,
        start_node: int,
        goal_node: int,
        segment_status: Dict[str, Dict],
        node_status: Dict[int, Dict],
    ) -> Dict:
        """
        在 9 路口 12 路段图上运行 Dijkstra 最短路规划。
        - blocked 路段不可通行；
        - offset 路段可通行，但代价增加 0.4m（优先走完全无障碍的路段），并在路径中插入偏移航点。
        """
        adj: Dict[int, List[Tuple[int, float, Dict]]] = {nid: [] for nid in NODES}
        for seg in SEGMENTS:
            st = segment_status[seg["id"]]
            u, v = seg["u"], seg["v"]
            if "blocked" in (st["status"], node_status[u]["status"], node_status[v]["status"]):
                continue
            edge = self.edge_points(u,v,st,node_status)
            if not self.path_clear(edge):
                continue
            base_len = sum(math.dist(a,b) for a,b in zip(edge,edge[1:]))
            penalty = 0.4 if st["status"] == "offset" else 0.0
            adj[u].append((v, base_len + penalty, st))
            adj[v].append((u, base_len + penalty, st))

        pq = [(0.0, start_node)]
        dist = {start_node: 0.0}
        prev: Dict[int, Tuple[int, Dict]] = {}

        while pq:
            d, u = heapq.heappop(pq)
            if u == goal_node:
                break
            if d > dist.get(u, 1e9):
                continue
            for v, w, seg_info in adj[u]:
                nd = d + w
                if nd < dist.get(v, 1e9):
                    dist[v] = nd
                    prev[v] = (u, seg_info)
                    heapq.heappush(pq, (nd, v))

        if (goal_node not in dist or node_status[start_node]["status"] == "blocked"
                or not self.path_clear([(node_status[start_node]["x"],node_status[start_node]["y"])])):
            return {
                "reachable": False,
                "start_node": start_node,
                "goal_node": goal_node,
                "node_chain": [],
                "waypoints": [],
                "cost": None,
            }

        # 回溯路口序列和经过的路段
        chain = [goal_node]
        edges: List[Dict] = []
        cur = goal_node
        while cur != start_node:
            p, seg_info = prev[cur]
            chain.append(p)
            edges.append(seg_info)
            cur = p
        chain.reverse()
        edges.reverse()

        start = node_status[start_node]
        waypoints = [(start["x"],start["y"])]
        for a,b,edge in zip(chain,chain[1:],edges):
            waypoints.extend(self.edge_points(a,b,edge,node_status)[1:])

        return {
            "reachable": True,
            "start_node": start_node,
            "goal_node": goal_node,
            "node_chain": chain,
            "waypoints": waypoints,
            "cost": round(dist[goal_node], 3),
        }
