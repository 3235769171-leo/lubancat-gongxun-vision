# -*- coding: utf-8 -*-
"""
整场任务离线闭环测试：仿真扫描 -> 障碍识别 -> 路网判定 -> 任务规划 -> 麦轮跟踪 -> 运动学积分。
检查：每段都能到达；车体中心离障碍物 >= 障碍半径 + 半车宽；车体中心不进入禁行区。
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from field_obstacle.core import FieldObstacleCore, NO_DRIVE_ZONES  # noqa: E402
from field_obstacle.mission import MissionPlanner  # noqa: E402
from field_obstacle.sim_scan import simulate_scan  # noqa: E402
from field_obstacle.tracker import HolonomicTracker  # noqa: E402

LIDAR = (2.25, 2.25, math.radians(-135.0))
HALF_W = 0.13


def detect(core, obstacles):
    core.reset_hits()
    active = []
    for _ in range(8):
        r, amin, ainc = simulate_scan(LIDAR[0], LIDAR[1], LIDAR[2], obstacles)
        kept, _ = core.transform_and_filter(r, amin, ainc, *LIDAR)
        active = core.update_grid(kept)
    obs = core.cluster_obstacles(active, LIDAR[0], LIDAR[1])
    return obs, core.evaluate_network(obs)


def drive(legs, start_pose, obstacles, planner, zone):
    tr = HolonomicTracker()
    x, y, yaw = start_pose
    dt = 0.02
    total_t = 0.0
    min_clear = 9.0
    for leg in legs:
        assert leg["reachable"], "第%d段不可达: %s" % (leg["index"], leg["warning"])
        tr.set_path(leg["waypoints"], math.radians(leg["yaw_deg"]))
        t = 0.0
        while True:
            vx, vy, wz, done = tr.step(x, y, yaw, dt)
            if done:
                break
            c, s = math.cos(yaw), math.sin(yaw)
            x += (c * vx - s * vy) * dt
            y += (s * vx + c * vy) * dt
            yaw += wz * dt
            t += dt
            assert t < 40.0, "第%d段跟踪超时" % leg["index"]
            for ox, oy, orad in obstacles:
                min_clear = min(min_clear, math.hypot(x - ox, y - oy) - orad)
            for z in NO_DRIVE_ZONES:
                inside = (z["x_min"] + 0.01 < x < z["x_max"] - 0.01) and (z["y_min"] + 0.01 < y < z["y_max"] - 0.01)
                assert not inside, "车进入了%s: (%.3f, %.3f)" % (z["name"], x, y)
        tgt = planner.target_of(leg["target"], zone)
        err = math.hypot(x - tgt["x"], y - tgt["y"])
        assert err < 0.012, "第%d段停车误差 %.3f m" % (leg["index"], err)
        total_t += t
    return total_t, min_clear


def run():
    planner = MissionPlanner()
    zone = 1
    sz = planner.start_zones[zone]
    start = (sz["x"], sz["y"], math.radians(sz["yaw_deg"]))

    # 场景 A：上环右段(8-9)中间放障碍物 -> 堵死，去原料区要绕 6-5-8
    core = FieldObstacleCore({"min_cluster_cells": 1})
    obstacles = [(1.62, 2.12, 0.04)]
    obs, (seg, nodes) = detect(core, obstacles)
    assert seg["S89"]["status"] == "blocked", seg["S89"]
    legs = planner.plan_sequence(core, zone, seg, nodes)
    assert legs[1]["target"] == "原料区" and legs[1]["node_chain"] == [6, 5, 8], legs[1]["node_chain"]
    t, clear = drive(legs, start, obstacles, planner, zone)
    assert clear >= HALF_W, "场景A 离障碍物太近: %.3f" % clear
    print("场景A(堵死绕行) 通过: %d段, 用时 %.1fs, 最近距离 %.3fm" % (len(legs), t, clear))
    for leg in legs:
        print("   第%d段 -> %-6s 路口 %s  长 %.2fm %s" % (
            leg["index"] + 1, leg["target"], "-".join(map(str, leg["node_chain"])), leg["length"], leg["warning"]))

    # 场景 B：上环右段贴上边放 -> 偏移通过，从原料区回启停区走 8-9 并横移避让
    core = FieldObstacleCore({"min_cluster_cells": 1})
    obstacles = [(1.62, 2.30, 0.04)]
    obs, (seg, nodes) = detect(core, obstacles)
    assert seg["S89"]["status"] == "offset", seg["S89"]
    st = planner.stations["原料区"]
    leg = planner.plan_leg(core, (st["x"], st["y"]), 8, "返回启停区", zone, seg, nodes, 0)
    assert leg["node_chain"] == [8, 9], leg["node_chain"]
    t, clear = drive([leg], (st["x"], st["y"], math.radians(st["yaw_deg"])), obstacles, planner, zone)
    assert clear >= HALF_W, "场景B 离障碍物太近: %.3f" % clear
    print("场景B(偏移通过) 通过: 航点 %s, 最近距离 %.3fm" % (leg["waypoints"], clear))

    # 场景 C：12 个路段逐个堵死，整场任务都必须能完成
    for sx, sy, sid in [(0.775, 0.275, "S12"), (1.625, 0.275, "S23"), (0.775, 1.2, "S45"), (1.625, 1.2, "S56"),
                        (0.775, 2.125, "S78"), (1.625, 2.125, "S89"), (0.275, 0.775, "S14"), (0.275, 1.625, "S47"),
                        (1.2, 0.775, "S25"), (1.2, 1.625, "S58"), (2.125, 0.775, "S36"), (2.125, 1.625, "S69")]:
        core = FieldObstacleCore({"min_cluster_cells": 1})
        obstacles = [(sx, sy, 0.05)]
        obs, (seg, nodes) = detect(core, obstacles)
        legs = planner.plan_sequence(core, zone, seg, nodes)
        t, clear = drive(legs, start, obstacles, planner, zone)
        assert clear >= HALF_W, "%s 离障碍物太近: %.3f" % (sid, clear)
    print("场景C(12个路段逐个堵死) 全部通过")
    print("全部任务闭环测试通过！")


if __name__ == "__main__":
    run()
