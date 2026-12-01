# -*- coding: utf-8 -*-
"""
实际障碍物位置误差核对工具 (probe)。
用法示例：
  ros2 run field_obstacle probe --true-x 1.20 --true-y 1.60 --frames 50
若不传 --true-x / --true-y，则仅统计 50 帧的平均测量坐标与标准差抖动。
"""
import argparse
import json
import math
import statistics
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class ObstacleProbe(Node):
    def __init__(self, target_frames: int, true_x=None, true_y=None):
        super().__init__("obstacle_probe")
        self.target_frames = target_frames
        self.true_x = true_x
        self.true_y = true_y
        self.samples = []
        self.create_subscription(String, "/obstacles", self.on_obstacles, 10)

    def on_obstacles(self, msg: String):
        data = json.loads(msg.data)
        obs_list = data.get("obstacles", [])
        if not obs_list:
            return
        if self.true_x is not None and self.true_y is not None:
            best = min(obs_list, key=lambda o: math.hypot(o["x"] - self.true_x, o["y"] - self.true_y))
        else:
            best = obs_list[0]
        self.samples.append((best["x"], best["y"]))


def main():
    parser = argparse.ArgumentParser(description="采集多帧障碍物坐标，计算均值、抖动(标准差)及与真实坐标的误差")
    parser.add_argument("--true-x", type=float, default=None, help="卷尺实测障碍物中心 X 坐标 (m)")
    parser.add_argument("--true-y", type=float, default=None, help="卷尺实测障碍物中心 Y 坐标 (m)")
    parser.add_argument("--frames", type=int, default=50, help="采集帧数 (默认 50 帧，约 5 秒)")
    parser.add_argument("--timeout", type=float, default=12.0, help="超时时间 (秒)")
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = ObstacleProbe(args.frames, args.true_x, args.true_y)

    print(f"正在采集 {args.frames} 帧 /obstacles 数据，请保持障碍物静止...")
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline and len(node.samples) < args.frames:
        rclpy.spin_once(node, timeout_sec=0.2)

    n = len(node.samples)
    if n == 0:
        print("未在超时时间内收到检测到障碍物的帧！请确认场内已放置障碍物且 /obstacle_detector 正在运行。")
        node.destroy_node()
        rclpy.shutdown()
        raise SystemExit(1)

    xs = [s[0] for s in node.samples]
    ys = [s[1] for s in node.samples]
    mean_x = statistics.mean(xs)
    mean_y = statistics.mean(ys)
    std_x = statistics.pstdev(xs) if n > 1 else 0.0
    std_y = statistics.pstdev(ys) if n > 1 else 0.0
    jitter = math.hypot(std_x, std_y)

    print("=" * 60)
    print(f"采集完成：共 {n} 帧")
    print(f"测得平均坐标 : x = {mean_x:.4f} m, y = {mean_y:.4f} m")
    print(f"坐标抖动(SD) : sx = {std_x*100:.2f} cm, sy = {std_y*100:.2f} cm, 合成 = {jitter*100:.2f} cm")
    if args.true_x is not None and args.true_y is not None:
        dx = mean_x - args.true_x
        dy = mean_y - args.true_y
        err = math.hypot(dx, dy)
        passed = "通过 (<= 3.0 cm)" if err <= 0.03 else ("合格 (<= 5.0 cm)" if err <= 0.05 else "超标 (> 5.0 cm)")
        print(f"真实参考坐标 : x = {args.true_x:.4f} m, y = {args.true_y:.4f} m")
        print(f"位置偏差     : dx = {dx*100:+.2f} cm, dy = {dy*100:+.2f} cm, 总误差 = {err*100:.2f} cm -> [{passed}]")
    print("=" * 60)

    node.destroy_node()
    rclpy.shutdown()
