# -*- coding: utf-8 -*-
"""
仿真雷达节点：没有场地时代替真实雷达，按 field.yaml 里的雷达位姿生成 /scan_sim。
放障碍物的方法：
  1. RViz 顶部工具栏选 “2D Pose Estimate”，在场地上点一下 -> 障碍物移到那里；
  2. 命令：ros2 topic pub --once /sim_obstacle std_msgs/msg/String "{data: '1.2 1.6'}"
     data 可以是 "x y"、"x y 半径"、"add x y"（再加一个）、"clear"（清空）。
"""
import math
import json
from .mission import opening_pose
import random

from geometry_msgs.msg import PointStamped, PoseStamped, PoseWithCovarianceStamped
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from .config_util import load_config
from .sim_scan import simulate_scan


class FakeScanNode(Node):
    def __init__(self):
        super().__init__("fake_scan")
        cfg, _ = load_config(self)
        self.declare_parameter("scan_topic", "/scan_sim")
        self.zone = self.declare_parameter("start_zone",int(cfg.get("start_zone",1))).value
        x,y,yaw = opening_pose(cfg,self.zone)
        self.declare_parameter("lidar_x",float(x))
        self.declare_parameter("lidar_y",float(y))
        self.declare_parameter("lidar_yaw_deg",float(yaw))
        self.declare_parameter("walls", bool(cfg.get("sim_walls", True)))
        self.declare_parameter("noise_std", float(cfg.get("sim_noise_std", 0.008)))
        self.declare_parameter("obstacle_radius", float(cfg.get("sim_obstacle_radius", 0.04)))
        self.field_w = float(cfg.get("field_w", 2.40))
        self.field_h = float(cfg.get("field_h", 2.40))

        self.obstacles = [tuple(float(v) for v in o) for o in (cfg.get("sim_obstacles") or [])]
        self.rng = random.Random(0)

        self.pub = self.create_publisher(LaserScan, self.get_parameter("scan_topic").value, 10)
        self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self.on_click, 10)
        self.create_subscription(PointStamped, "/clicked_point", self.on_clicked_point, 10)
        self.create_subscription(String, "/sim_obstacle", self.on_cmd, 10)
        self.timer = self.create_timer(0.1, self.tick)
        self.create_subscription(String, "/network_status", self.on_lock, 10)
        scene = self.declare_parameter("scene","config").value
        if scene != "config":
            self.on_cmd(String(data=scene.replace(","," ")))
        self.get_logger().info("仿真雷达已启动，当前虚拟障碍物: %s" % (self.obstacles or "无"))

    def on_lock(self, msg):
        state = json.loads(msg.data)
        if state.get("locked") and state.get("start_zone")==self.zone and not self.timer.is_canceled():
            self.timer.cancel()
            self.get_logger().info("开局完成，虚拟雷达已停扫")

    def on_click(self, msg: PoseWithCovarianceStamped):
        if self.timer.is_canceled():
            return
        r = float(self.get_parameter("obstacle_radius").value)
        x, y = msg.pose.pose.position.x, msg.pose.pose.position.y
        self.obstacles = [(x, y, r)]
        self.get_logger().info("虚拟障碍物移动到 (%.3f, %.3f)" % (x, y))

    def on_clicked_point(self, msg: PointStamped):
        if self.timer.is_canceled():
            return
        r = float(self.get_parameter("obstacle_radius").value)
        x, y = msg.point.x, msg.point.y
        self.obstacles = [(x, y, r)]
        self.get_logger().info("虚拟障碍物(Publish Point)移动到 (%.3f, %.3f)" % (x, y))

    def on_cmd(self, msg: String):
        if self.timer.is_canceled():
            return
        parts = msg.data.split()
        r_def = float(self.get_parameter("obstacle_radius").value)
        try:
            if not parts or parts[0] == "clear":
                self.obstacles = []
            elif parts[0] == "add":
                v = [float(p) for p in parts[1:]]
                self.obstacles.append((v[0], v[1], v[2] if len(v) > 2 else r_def))
            else:
                v = [float(p) for p in parts]
                self.obstacles = [(v[0], v[1], v[2] if len(v) > 2 else r_def)]
        except (ValueError, IndexError):
            self.get_logger().warn("看不懂的指令: '%s'" % msg.data)
            return
        self.get_logger().info("虚拟障碍物: %s" % (self.obstacles or "无"))

    def tick(self):
        lx = float(self.get_parameter("lidar_x").value)
        ly = float(self.get_parameter("lidar_y").value)
        lyaw = math.radians(float(self.get_parameter("lidar_yaw_deg").value))
        ranges, amin, ainc = simulate_scan(
            lx, ly, lyaw, self.obstacles,
            walls=bool(self.get_parameter("walls").value),
            field_w=self.field_w, field_h=self.field_h,
            noise_std=float(self.get_parameter("noise_std").value), rng=self.rng,
        )
        msg = LaserScan()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "laser_link"
        msg.angle_min = amin
        msg.angle_max = amin + ainc * (len(ranges) - 1)
        msg.angle_increment = ainc
        msg.scan_time = 0.1
        msg.time_increment = 0.1 / len(ranges)
        msg.range_min = 0.10
        msg.range_max = 12.0
        msg.ranges = [float(r) for r in ranges]
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = FakeScanNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
