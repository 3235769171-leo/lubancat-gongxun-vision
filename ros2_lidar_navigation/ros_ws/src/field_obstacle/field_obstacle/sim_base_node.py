# -*- coding: utf-8 -*-
"""
仿真底盘：订阅 /cmd_vel（车体坐标系 vx, vy, wz），积分出位置，
发布 TF map->base_link、/odom 和车体外形 /robot_marker。
以后接真车时，用真实的 base_driver + 定位替换掉这个节点，其余节点不用改。
"""
import math
import time

from geometry_msgs.msg import Point, TransformStamped, Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from std_msgs.msg import ColorRGBA, String
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker

from .config_util import load_config
from .mission import MissionPlanner


class SimBaseNode(Node):
    def __init__(self):
        super().__init__("sim_base")
        cfg, _ = load_config(self)
        self.declare_parameter("start_zone", int(cfg.get("start_zone", 1)))
        self.planner = MissionPlanner(cfg)
        self.width = float(cfg.get("vehicle_width", 0.26))
        self.length = float(cfg.get("vehicle_length", 0.30))

        self.tfb = TransformBroadcaster(self)
        self.pub_odom = self.create_publisher(Odometry, "/odom", 10)
        self.pub_marker = self.create_publisher(Marker, "/robot_marker", 10)
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd_vel, 10)
        self.create_subscription(String, "/mission_cmd", self.on_mission_cmd, 10)

        self.cmd = (0.0, 0.0, 0.0)
        self.cmd_time = 0.0
        self.reset_pose()
        self.last = time.monotonic()
        self.n = 0
        self.create_timer(0.02, self.tick)

    def reset_pose(self):
        sz = self.planner.start_zones[int(self.get_parameter("start_zone").value)]
        self.x, self.y, self.yaw = float(sz["x"]), float(sz["y"]), math.radians(float(sz["yaw_deg"]))
        self.cmd = (0.0, 0.0, 0.0)
        self.get_logger().info("仿真小车放到启停区%d (%.2f, %.2f)" % (int(self.get_parameter("start_zone").value), self.x, self.y))

    def on_cmd_vel(self, msg: Twist):
        self.cmd = (msg.linear.x, msg.linear.y, msg.angular.z)
        self.cmd_time = time.monotonic()

    def on_mission_cmd(self, msg: String):
        if msg.data.strip() == "reset":
            self.reset_pose()

    def tick(self):
        now = time.monotonic()
        dt = min(0.1, now - self.last)
        self.last = now
        vx, vy, wz = self.cmd if now - self.cmd_time < 0.3 else (0.0, 0.0, 0.0)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.x += (c * vx - s * vy) * dt
        self.y += (s * vx + c * vy) * dt
        self.yaw += wz * dt

        stamp = self.get_clock().now().to_msg()
        q = (0.0, 0.0, math.sin(self.yaw / 2), math.cos(self.yaw / 2))
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = "map"
        t.child_frame_id = "base_link"
        t.transform.translation.x = self.x
        t.transform.translation.y = self.y
        t.transform.rotation.z, t.transform.rotation.w = q[2], q[3]
        self.tfb.sendTransform(t)

        od = Odometry()
        od.header.stamp = stamp
        od.header.frame_id = "map"
        od.child_frame_id = "base_link"
        od.pose.pose.position.x, od.pose.pose.position.y = self.x, self.y
        od.pose.pose.orientation.z, od.pose.pose.orientation.w = q[2], q[3]
        od.twist.twist.linear.x, od.twist.twist.linear.y, od.twist.twist.angular.z = vx, vy, wz
        self.pub_odom.publish(od)

        self.n += 1
        if self.n % 5 == 0:
            m = Marker()
            m.header.stamp = stamp
            m.header.frame_id = "base_link"
            m.ns = "robot"
            m.id = 1
            m.type = Marker.CUBE
            m.scale.x, m.scale.y, m.scale.z = self.length, self.width, 0.08
            m.pose.position.z = 0.04
            m.pose.orientation.w = 1.0
            m.color = ColorRGBA(r=0.2, g=0.5, b=1.0, a=0.75)
            self.pub_marker.publish(m)
            a = Marker()
            a.header = m.header
            a.ns = "robot"
            a.id = 2
            a.type = Marker.ARROW
            a.scale.x, a.scale.y, a.scale.z = 0.02, 0.04, 0.04
            a.points = [Point(x=0.0, y=0.0, z=0.1), Point(x=self.length * 0.6, y=0.0, z=0.1)]
            a.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            self.pub_marker.publish(a)


def main(args=None):
    rclpy.init(args=args)
    node = SimBaseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
