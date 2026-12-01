# -*- coding: utf-8 -*-
"""仿真激光雷达扫描（纯 Python，供单元测试与 fake_scan_node 共用）。"""
import math
import random
from typing import List, Optional, Sequence, Tuple


def simulate_scan(
    lidar_x: float,
    lidar_y: float,
    lidar_yaw: float,
    obstacles: Sequence[Tuple[float, float, float]],
    num_rays: int = 400,
    walls: bool = True,
    field_w: float = 2.40,
    field_h: float = 2.40,
    noise_std: float = 0.0,
    rng: Optional[random.Random] = None,
) -> Tuple[List[float], float, float]:
    """
    生成一帧 360° 扫描。obstacles 为 [(x, y, 半径), ...] 的圆柱列表。
    walls=False 时打不到东西的方向返回 inf（模拟没有围挡的场地）。
    返回 (ranges, angle_min, angle_increment)。
    """
    rng = rng or random
    angle_min = -math.pi
    angle_inc = (2.0 * math.pi) / num_rays
    ranges: List[float] = []

    for i in range(num_rays):
        world_ang = lidar_yaw + angle_min + i * angle_inc
        dx = math.cos(world_ang)
        dy = math.sin(world_ang)

        best = float("inf")
        if walls:
            if abs(dx) > 1e-9:
                for wx in (0.0, field_w):
                    t = (wx - lidar_x) / dx
                    if t > 0 and 0.0 <= lidar_y + t * dy <= field_h:
                        best = min(best, t)
            if abs(dy) > 1e-9:
                for wy in (0.0, field_h):
                    t = (wy - lidar_y) / dy
                    if t > 0 and 0.0 <= lidar_x + t * dx <= field_w:
                        best = min(best, t)

        for ox, oy, orad in obstacles:
            fx = lidar_x - ox
            fy = lidar_y - oy
            b = 2.0 * (fx * dx + fy * dy)
            c = fx * fx + fy * fy - orad * orad
            disc = b * b - 4.0 * c
            if disc >= 0.0:
                t1 = (-b - math.sqrt(disc)) * 0.5
                if t1 > 0.05:
                    best = min(best, t1)

        if math.isfinite(best) and noise_std > 0.0:
            best += rng.gauss(0.0, noise_std)
        ranges.append(best)

    return ranges, angle_min, angle_inc
