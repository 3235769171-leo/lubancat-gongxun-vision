# -*- coding: utf-8 -*-
"""
任务状态机节点：按 mission_sequence 依次去各工位。
- 订阅 /network_status（障碍识别节点发布的路段/路口状态）、/tracker_status、/mission_cmd
- 发布 /current_path（当前这一段，给跟踪器）、/mission_path（剩余全程预览）、
       /mission_plan（JSON）、/mission_status（JSON）、/mission_markers（工位停靠点）
- 仅接受本区开局锁图，一次预检全程。复位重放沿用同一张地图。
控制指令（/mission_cmd）：start / stop / reset
"""
import json
import math
import time

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import ColorRGBA, String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .config_util import load_config
from .core import NODES, FieldObstacleCore
from .mission import MissionPlanner
from .text_marker import make_zh_text_marker

STATE_CN = {
    "IDLE": "等待开始", "RUNNING": "行驶中", "DWELL": "工位作业中",
    "DONE": "任务完成", "STOPPED": "已停止", "FAILED": "无路可走",
}


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class MissionNode(Node):
    def __init__(self):
        super().__init__("mission_planner")
        cfg, _ = load_config(self)
        self.declare_parameter("start_zone", int(cfg.get("start_zone", 1)))
        self.declare_parameter("auto_start", bool(cfg.get("mission_auto_start", False)))
        self.declare_parameter("start_delay", float(cfg.get("mission_start_delay", 3.0)))
        self.declare_parameter("dwell_sec", float(cfg.get("mission_dwell_sec", 1.0)))

        self.core = FieldObstacleCore(cfg)
        self.planner = MissionPlanner(cfg)

        self.tf_buf = Buffer()
        self.tf_lis = TransformListener(self.tf_buf, self)
        self.pub_cur = self.create_publisher(Path, "/current_path", 10)
        self.pub_all = self.create_publisher(Path, "/mission_path", 10)
        self.pub_plan = self.create_publisher(String, "/mission_plan", 10)
        self.pub_status = self.create_publisher(String, "/mission_status", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/mission_markers", 10)
        self.create_subscription(String, "/network_status", self.on_network, 10)
        self.create_subscription(String, "/tracker_status", self.on_tracker, 10)
        self.create_subscription(String, "/mission_cmd", self.on_cmd, 10)
        self.plan = []
        self.lock_stamp = None
        self.seg = None
        self.nodes = None
        self.state = "IDLE"
        self.leg_index = 0
        self.leg = None
        self.last_node = None
        self.path_stamp = None
        self.dwell_until = 0.0
        self.auto_done = False
        self.t0 = time.monotonic()

        self.create_timer(0.1, self.tick)
        self.create_timer(0.5, self.publish_status)
        self.get_logger().info("任务序列: %s" % " -> ".join(self.planner.sequence))

    # ---------- 工具 ----------
    @property
    def zone(self) -> int:
        return int(self.get_parameter("start_zone").value)

    def robot_xy(self):
        try:
            tr = self.tf_buf.lookup_transform("map", "base_link", Time()).transform
            return (tr.translation.x, tr.translation.y)
        except Exception:
            return None

    def on_network(self, msg: String):
        if self.lock_stamp is not None:
            return
        data = json.loads(msg.data)
        if not data.get("locked") or data.get("start_zone") != self.zone or not data.get("stamp_ns"):
            return
        self.lock_stamp = data["stamp_ns"]
        self.seg,self.nodes = self.core.evaluate_network(data["obstacles"])
        self.plan = self.planner.plan_sequence(self.core,self.zone,self.seg,self.nodes)
        self.publish_preview()
        self.get_logger().info("锁图完成，任务路线 " + " | ".join(
            "-".join(map(str,l["node_chain"])) if l["reachable"] else l["warning"] for l in self.plan))

    def on_tracker(self, msg: String):
        data = json.loads(msg.data)
        if self.state == "RUNNING" and data.get("state") == "done" and data.get("stamp") == self.path_stamp:
            self.get_logger().info("到达 %s（第%d/%d段）" % (self.leg["target"], self.leg_index + 1, len(self.planner.sequence)))
            self.state = "DWELL"
            self.dwell_until = time.monotonic() + float(self.get_parameter("dwell_sec").value)

    def on_cmd(self, msg: String):
        cmd = msg.data.strip()
        if cmd == "start":
            if self.state in ("RUNNING", "DWELL"):
                self.get_logger().info("任务已经在执行")
            else:
                self.start_mission()
        elif cmd == "stop":
            self.state = "STOPPED"
            self.publish_path(self.pub_cur, [], 0.0)
            self.get_logger().info("任务已停止")
        elif cmd == "reset":
            self.state = "IDLE"
            self.leg_index = 0
            self.leg = None
            self.path_stamp = None
            self.auto_done = True
            self.publish_path(self.pub_cur, [], 0.0)
            self.get_logger().info("任务已复位，发送 start 重新开始")

    # ---------- 状态机 ----------
    def tick(self):
        xy = self.robot_xy()
        if xy:
            for nid, nd in NODES.items():
                if math.hypot(nd["x"] - xy[0], nd["y"] - xy[1]) < 0.12:
                    self.last_node = nid

        if self.state == "IDLE" and not self.auto_done and self.get_parameter("auto_start").value:
            if time.monotonic() - self.t0 > float(self.get_parameter("start_delay").value) and self.seg:
                self.auto_done = True
                self.start_mission()

        if self.state == "DWELL" and time.monotonic() >= self.dwell_until:
            if self.leg_index + 1 >= len(self.planner.sequence):
                self.state = "DONE"
                self.publish_path(self.pub_cur, [], 0.0)
                self.get_logger().info("全部任务完成！")
                return
            self.leg_index += 1
            self.start_leg()

    def start_mission(self):
        if not self.plan:
            self.get_logger().warn("等待开局锁图")
            return
        self.path_stamp = None
        if not self.plan[-1]["reachable"]:
            self.state = "FAILED"
            self.leg = self.plan[-1]
            self.leg_index = self.leg["index"]
            self.publish_path(self.pub_cur, [], 0.0)
            self.get_logger().error("全程预检失败，未发车：" + self.leg["warning"])
            return
        sz = self.planner.start_zones[self.zone]
        xy = self.robot_xy()
        if xy and math.dist(xy,(sz["x"],sz["y"])) > 0.04:
            self.state = "STOPPED"
            self.get_logger().warn("请先回到启停区再重放")
            return
        self.leg_index = 0
        self.last_node = int(sz["node"])
        self.start_leg()

    def start_leg(self):
        self.leg = self.plan[self.leg_index]
        leg = self.leg
        self.state = "RUNNING"
        self.path_stamp = self.publish_path(self.pub_cur,leg["waypoints"],math.radians(leg["yaw_deg"]))
        self.get_logger().info("第%d段 -> %s：路口 %s，长 %.2f m %s" % (
            self.leg_index+1,leg["target"],"-".join(map(str,leg["node_chain"])),leg["length"],leg["mode"]))
        self.publish_preview()

    # ---------- 发布 ----------
    def publish_path(self, pub, waypoints, yaw):
        p = Path()
        p.header.stamp = self.get_clock().now().to_msg()
        p.header.frame_id = "map"
        for x, y in waypoints:
            ps = PoseStamped()
            ps.header = p.header
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = float(x), float(y), 0.03
            ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            p.poses.append(ps)
        pub.publish(p)
        return [p.header.stamp.sec, p.header.stamp.nanosec]

    def publish_preview(self):
        if not self.plan:
            return
        valid = self.plan[-1]["reachable"]
        pts = [wp for lg in self.plan for wp in lg["waypoints"]] if valid else []
        self.publish_path(self.pub_all,pts,0.0)
        self.pub_plan.publish(String(data=json.dumps({
            "start_zone": self.zone, "stamp_ns": self.lock_stamp, "locked": True,
            "reachable": valid,"current_leg": self.leg_index, "legs": self.plan},ensure_ascii=False)))

    def publish_status(self):
        self.publish_preview()
        st = String()
        st.data = json.dumps({
            "state": self.state,
            "state_cn": STATE_CN[self.state],
            "leg": self.leg_index + 1,
            "total": len(self.planner.sequence),
            "target": self.leg["target"] if self.leg else None,
            "node_chain": self.leg["node_chain"] if self.leg else [],
            "last_node": self.last_node,
        }, ensure_ascii=False)
        self.pub_status.publish(st)

        ma = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        items = list(self.planner.stations.items()) + [
            ("启停区%d" % k, v) for k, v in self.planner.start_zones.items()]
        for i, (name, s) in enumerate(items):
            c = Marker()
            c.header.frame_id = "map"
            c.header.stamp = stamp
            c.ns = "stations"
            c.id = i
            c.type = Marker.CYLINDER
            c.pose.position.x, c.pose.position.y, c.pose.position.z = float(s["x"]), float(s["y"]), 0.01
            c.pose.orientation.w = 1.0
            c.scale.x = c.scale.y = 0.06
            c.scale.z = 0.02
            active = self.leg is not None and self.leg["target"] == name and self.state in ("RUNNING", "DWELL")
            c.color = ColorRGBA(r=1.0, g=0.3, b=1.0, a=1.0) if active else ColorRGBA(r=0.7, g=0.7, b=0.9, a=0.8)
            ma.markers.append(c)
            t = make_zh_text_marker(
                "map", stamp, "station_labels", i,
                name, float(s["x"]), float(s["y"]) - 0.10, 0.06,
                ColorRGBA(r=1.0, g=0.35, b=1.0, a=1.0) if active else ColorRGBA(r=0.85, g=0.85, b=0.95, a=0.75),
                char_height_m=0.065, line_width=0.004,
            )
            ma.markers.append(t)

        # 顶部实时状态横幅：显示当前第几段和目标区域
        cur_target = self.leg["target"] if self.leg else "待命"
        if self.state == "DONE":
            cur_target = "返回启停区"
        elif self.state == "FAILED":
            cur_target = "堵"
        banner_text = f"当前({self.leg_index+1}-{len(self.planner.sequence)}):{cur_target}"
        ma.markers.append(make_zh_text_marker(
            "map", stamp, "station_labels", 99,
            banner_text, 1.20, -0.28, 0.05,
            ColorRGBA(r=0.2, g=1.0, b=0.8, a=1.0),
            char_height_m=0.10, line_width=0.006,
        ))
        self.pub_markers.publish(ma)


def main(args=None):
    rclpy.init(args=args)
    node = MissionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
