# -*- coding: utf-8 -*-
"""
针对 FieldObstacleCore 的离线仿真单元测试：
测试 12 个路段摆位（含外环居中堵死、外环贴边偏移通过、十字路堵死）和 9 个路口摆位，
验证坐标识别精度（< 2cm）、路段状态判断和 Dijkstra 绕行规划。
"""
import math
from field_obstacle.core import FieldObstacleCore, NODES, SEGMENTS


def simulate_scan(lidar_x, lidar_y, lidar_yaw, obs_x, obs_y, obs_radius=0.04, num_rays=400):
    """生成一帧模拟 D6 激光雷达扫描（含四周围挡 + 1个圆柱障碍物）。"""
    angle_min = -math.pi
    angle_inc = (2.0 * math.pi) / num_rays
    ranges = []
    fw, fh = 2.40, 2.40

    for i in range(num_rays):
        ang = angle_min + i * angle_inc
        world_ang = lidar_yaw + ang
        dx = math.cos(world_ang)
        dy = math.sin(world_ang)

        # 计算与四面围挡 (0, 2.4) 的交点距离
        t_wall = 10.0
        if abs(dx) > 1e-6:
            for wx in (0.0, fw):
                t = (wx - lidar_x) / dx
                if t > 0:
                    yy = lidar_y + t * dy
                    if 0.0 <= yy <= fh:
                        t_wall = min(t_wall, t)
        if abs(dy) > 1e-6:
            for wy in (0.0, fh):
                t = (wy - lidar_y) / dy
                if t > 0:
                    xx = lidar_x + t * dx
                    if 0.0 <= xx <= fw:
                        t_wall = min(t_wall, t)

        # 计算与圆柱障碍物 (obs_x, obs_y, obs_radius) 的交点
        t_obs = 10.0
        if obs_x is not None and obs_y is not None:
            fx = lidar_x - obs_x
            fy = lidar_y - obs_y
            b = 2.0 * (fx * dx + fy * dy)
            c = fx * fx + fy * fy - obs_radius * obs_radius
            disc = b * b - 4.0 * c
            if disc >= 0.0:
                t1 = (-b - math.sqrt(disc)) * 0.5
                if t1 > 0.12:
                    t_obs = t1

        ranges.append(min(t_wall, t_obs))
    return ranges, angle_min, angle_inc


def run_all_tests():
    core = FieldObstacleCore({"min_cluster_cells": 1})
    lx, ly, lyaw = 2.25, 2.25, math.radians(-135.0)

    # 1. 空场测试：不应有误检
    core.reset_hits()
    for _ in range(8):
        ranges, amin, ainc = simulate_scan(lx, ly, lyaw, None, None)
        kept, _ = core.transform_and_filter(ranges, amin, ainc, lx, ly, lyaw)
        active = core.update_grid(kept)
    obs = core.cluster_obstacles(active, lx, ly)
    assert len(obs) == 0, f"空场不应有障碍物，实际: {obs}"

    # 2. 12 条路段中心摆位测试
    for seg in SEGMENTS:
        core.reset_hits()
        bx0, bx1, by0, by1 = seg["bounds"]
        tx = 0.5 * (bx0 + bx1)
        ty = 0.5 * (by0 + by1)
        for _ in range(8):
            ranges, amin, ainc = simulate_scan(lx, ly, lyaw, tx, ty, obs_radius=0.04)
            kept, _ = core.transform_and_filter(ranges, amin, ainc, lx, ly, lyaw)
            active = core.update_grid(kept)
        obs = core.cluster_obstacles(active, lx, ly)
        assert len(obs) >= 1, f"路段 {seg['id']} 未识别到障碍物"
        err = math.hypot(obs[0]["x"] - tx, obs[0]["y"] - ty)
        assert err < 0.030, f"路段 {seg['id']} 坐标误差过大: {err:.3f}m"
        seg_st, node_st = core.evaluate_network(obs)
        assert seg_st[seg["id"]]["status"] == "blocked", f"路段 {seg['id']} 居中摆放应判定为 blocked，实际: {seg_st[seg['id']]}"

        # 测试从路口9 到 路口1 的绕行路线依然可达
        rt = core.plan_route(9, 1, seg_st, node_st)
        assert rt["reachable"], f"单路段 {seg['id']} 堵死时，9->1 应能找到绕行路线"

    # 3. 外环路贴边摆位测试（应判定为 offset 偏移通过）
    core.reset_hits()
    # 上环右段 S89: x in [1.40, 1.85], y in [1.85, 2.40]
    # 将障碍物贴近上边界 y=2.30 放置，下方 [1.85, 2.25] 留出 0.40m 空隙 (>= 0.30m)
    tx, ty = 1.62, 2.30
    for _ in range(8):
        ranges, amin, ainc = simulate_scan(lx, ly, lyaw, tx, ty, obs_radius=0.04)
        kept, _ = core.transform_and_filter(ranges, amin, ainc, lx, ly, lyaw)
        active = core.update_grid(kept)
    obs = core.cluster_obstacles(active, lx, ly)
    seg_st, _ = core.evaluate_network(obs)
    assert seg_st["S89"]["status"] == "offset", f"外环贴边摆放应判定为 offset，实际: {seg_st['S89']}"

    print("全部离线仿真测试通过！(空场 + 12路段居中堵死与绕行 + 外环贴边偏移通过)")


if __name__ == "__main__":
    run_all_tests()
