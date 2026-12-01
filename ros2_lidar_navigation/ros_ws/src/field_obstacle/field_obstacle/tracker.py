# -*- coding: utf-8 -*-
"""
麦轮（全向底盘）路径跟踪器，纯算法，不依赖 ROS。
思路：位置和航向分开控制。
- 位置：在 map 坐标系里朝当前航点走直线；中间航点“擦边通过”并在拐角前减速，终点精确停车。
- 航向：独立 P 控制，锁定到本段路线的目标朝向。
- 世界坐标系下的速度做加速度限幅，避免麦轮打滑。
输出车体坐标系速度 (vx, vy, wz)，与 geometry_msgs/Twist 的约定一致。
"""
import math
from typing import List, Sequence, Tuple


def wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class HolonomicTracker:
    def __init__(
        self,
        v_max: float = 0.40,
        a_max: float = 1.00,
        kp_pos: float = 2.0,
        v_corner: float = 0.15,
        w_max: float = 2.0,
        kp_yaw: float = 3.0,
        pass_tol: float = 0.04,
        goal_tol: float = 0.01,
        yaw_tol_deg: float = 1.0,
    ):
        self.v_max = v_max
        self.a_max = a_max
        self.kp_pos = kp_pos
        self.v_corner = v_corner
        self.w_max = w_max
        self.kp_yaw = kp_yaw
        self.pass_tol = pass_tol
        self.goal_tol = goal_tol
        self.yaw_tol = math.radians(yaw_tol_deg)

        self.wps: List[Tuple[float, float]] = []
        self.idx = 0
        self.goal_yaw = 0.0
        self.done = True
        self.vw = (0.0, 0.0)  # 世界坐标系下当前速度指令

    def set_path(self, waypoints: Sequence[Tuple[float, float]], goal_yaw: float):
        self.wps = [(float(x), float(y)) for x, y in waypoints]
        self.idx = 0
        self.goal_yaw = goal_yaw
        self.done = len(self.wps) == 0

    def stop(self):
        self.wps = []
        self.idx = 0
        self.done = True
        self.vw = (0.0, 0.0)

    def step(self, x: float, y: float, yaw: float, dt: float) -> Tuple[float, float, float, bool]:
        if self.done or not self.wps:
            self.vw = (0.0, 0.0)
            return 0.0, 0.0, 0.0, self.done

        last_i = len(self.wps) - 1
        while self.idx < last_i and math.hypot(self.wps[self.idx][0] - x, self.wps[self.idx][1] - y) < self.pass_tol:
            self.idx += 1

        tx, ty = self.wps[self.idx]
        ex, ey = tx - x, ty - y
        d = math.hypot(ex, ey)
        is_last = self.idx == last_i

        if is_last:
            v_des = min(self.v_max, self.kp_pos * d)
        else:
            v_des = min(self.v_max, max(self.v_corner, self.kp_pos * d))

        if d > 1e-6:
            dvx_des, dvy_des = v_des * ex / d, v_des * ey / d
        else:
            dvx_des, dvy_des = 0.0, 0.0

        # 加速度限幅
        dvx = dvx_des - self.vw[0]
        dvy = dvy_des - self.vw[1]
        dn = math.hypot(dvx, dvy)
        lim = self.a_max * dt
        if dn > lim > 0.0:
            dvx *= lim / dn
            dvy *= lim / dn
        self.vw = (self.vw[0] + dvx, self.vw[1] + dvy)

        eyaw = wrap_angle(self.goal_yaw - yaw)
        wz = max(-self.w_max, min(self.w_max, self.kp_yaw * eyaw))

        if is_last and d < self.goal_tol and abs(eyaw) < self.yaw_tol:
            self.done = True
            self.vw = (0.0, 0.0)
            return 0.0, 0.0, 0.0, True

        c, s = math.cos(yaw), math.sin(yaw)
        vx = c * self.vw[0] + s * self.vw[1]
        vy = -s * self.vw[0] + c * self.vw[1]
        return vx, vy, wz, False
