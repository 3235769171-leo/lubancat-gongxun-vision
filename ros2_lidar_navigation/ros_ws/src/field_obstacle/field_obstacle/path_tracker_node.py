# -*- coding: utf-8 -*-
"""
路径跟踪节点（麦轮全向）：订阅 /current_path，查 TF map->base_link 得到车的位置，
50 Hz 输出 /cmd_vel；走完一段后在 /tracker_status 发布 {"state": "done", "stamp": [...]}。
"""
import json
import math
import time

from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from .config_util import load_config
from .tracker import HolonomicTracker


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class PathTrackerNode(Node):
    def __init__(self):
        super().__init__("path_tracker")
        cfg, _ = load_config(self)
        t = cfg.get("tracker") or {}
        defaults = {
            "v_max": 0.40, "a_max": 1.00, "kp_pos": 2.0, "v_corner": 0.15,
            "w_max": 2.0, "kp_yaw": 3.0, "pass_tol": 0.04, "goal_tol": 0.01, "yaw_tol_deg": 1.0,
        }
        for k, v in defaults.items():
            self.declare_parameter(k, float(t.get(k, v)))
        self.tracker = HolonomicTracker(**{k: float(self.get_parameter(k).value) for k in defaults})

        self.tf_buf = Buffer()
        self.tf_lis = TransformListener(self.tf_buf, self)
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_status = self.create_publisher(String, "/tracker_status", 10)
        self.create_subscription(Path, "/current_path", self.on_path, 10)

        self.path_stamp = None
        self.reported = False
        self.last = time.monotonic()
        self.create_timer(0.02, self.tick)

    def on_path(self, msg: Path):
        if not msg.poses:
            self.tracker.stop()
            self.path_stamp = None
            self.pub_cmd.publish(Twist())
            return
        wps = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        self.tracker.set_path(wps, yaw_of(msg.poses[-1].pose.orientation))
        self.path_stamp = [msg.header.stamp.sec, msg.header.stamp.nanosec]
        self.reported = False

    def tick(self):
        now = time.monotonic()
        dt = min(0.1, now - self.last)
        self.last = now
        if self.path_stamp is None:
            return
        try:
            tr = self.tf_buf.lookup_transform("map", "base_link", Time()).transform
        except Exception:
            self.pub_cmd.publish(Twist())
            return
        vx, vy, wz, done = self.tracker.step(tr.translation.x, tr.translation.y, yaw_of(tr.rotation), dt)
        cmd = Twist()
        cmd.linear.x, cmd.linear.y, cmd.angular.z = vx, vy, wz
        self.pub_cmd.publish(cmd)
        if done and not self.reported:
            self.reported = True
            st = String()
            st.data = json.dumps({"state": "done", "stamp": self.path_stamp})
            self.pub_status.publish(st)


def main(args=None):
    rclpy.init(args=args)
    node = PathTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
