# -*- coding: utf-8 -*-
"""
任务状态机节点：按 mission_sequence 依次去各工位。
- 订阅 /network_status（障碍识别节点发布的路段/路口状态）、/tracker_status、/mission_cmd
- 发布 /current_path（当前这一段，给跟踪器）、/mission_path（剩余全程预览）、
       /mission_plan（JSON）、/mission_status（JSON）、/mission_markers（工位停靠点）
- 走到半路发现当前路线被新障碍物堵住时：退回最近经过的路口，重新规划。
控制指令（/mission_cmd）：start / stop / reset
"""
import json
import math
import time

from geometry_msgs.msg import PointStamped, PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Path
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import ColorRGBA, String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .config_util import load_config
from .core import NODES, SEGMENTS, FieldObstacleCore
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
        self.seg_of_pair = {frozenset((s["u"], s["v"])): s["id"] for s in SEGMENTS}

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
        self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self.on_rviz_trigger, 10)
        self.create_subscription(PointStamped, "/clicked_point", self.on_rviz_trigger, 10)
        self.create_subscription(PoseStamped, "/goal_pose", self.on_goal_pose, 10)

        self.seg = None
        self.nodes = None
        self.state = "IDLE"
        self.leg_index = 0
        self.leg = None
        self.leg_snapshot = {}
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

    def pair_status(self, a, b):
        sid = self.seg_of_pair.get(frozenset((a, b)))
        return self.seg[sid]["status"] if sid else "clear"

    # ---------- 回调 ----------
    def on_network(self, msg: String):
        data = json.loads(msg.data)
        self.seg = data["segments"]
        self.nodes = {int(k): v for k, v in data["nodes"].items()}
        if self.state == "RUNNING" and self.leg:
            self.check_replan()
        elif self.state in ("DONE", "IDLE", "STOPPED") and self.seg:
            self.publish_idle_preview()

    def on_rviz_trigger(self, _msg):
        """用户在 RViz 里点了新障碍物时，若上次任务已跑完(DONE)，1.5秒待障碍识别稳定后自动重跑一轮。"""
        if self.state in ("DONE", "IDLE", "STOPPED"):
            self.get_logger().info("检测到 RViz 点击新障碍物，1.2 秒后自动启动新一轮任务演示...")
            self.state = "IDLE"
            self.auto_done = False
            self.t0 = time.monotonic() - float(self.get_parameter("start_delay").value) + 1.2

    def on_goal_pose(self, msg: PoseStamped):
        """用户在 RViz 里点 2D Goal Pose 时，让小车立刻从当前位置规划并开往最近的工位/路口。"""
        if self.seg is None:
            return
        gx, gy = msg.pose.position.x, msg.pose.position.y
        best_nid = self.planner.nearest_node(gx, gy)
        # 查找该路口对应的工位名
        target_name = None
        for name, st in self.planner.stations.items():
            if int(st["node"]) == best_nid:
                target_name = name
                break
        if target_name is None:
            target_name = "返回启停区" if best_nid in (3, 9) else "原料区"
        xy = self.robot_xy() or (NODES[self.last_node or 9]["x"], NODES[self.last_node or 9]["y"])
        from_node = self.planner.nearest_node(xy[0], xy[1])
        self.get_logger().info("收到 RViz 2D Goal Pose (%.2f, %.2f) -> 立刻前往 %s(路口%d)" % (gx, gy, target_name, best_nid))
        # 找到 sequence 中匹配该工位的段或临时走完剩余序列
        for idx, seq_name in enumerate(self.planner.sequence):
            if seq_name == target_name:
                self.leg_index = idx
                break
        self.start_leg(xy, from_node)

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
            prev = self.planner.target_of(self.leg["target"], self.zone)
            self.leg_index += 1
            if self.leg_index >= len(self.planner.sequence):
                self.state = "DONE"
                self.publish_path(self.pub_cur, [], 0.0)
                self.get_logger().info("全部任务完成！")
                return
            start_xy = self.robot_xy() or (prev["x"], prev["y"])
            self.start_leg(start_xy, int(prev["node"]))

    def start_mission(self):
        if self.seg is None:
            self.get_logger().warn("还没收到 /network_status，障碍识别节点是否在运行？")
            return
        sz = self.planner.start_zones[self.zone]
        self.leg_index = 0
        self.last_node = int(sz["node"])
        start_xy = self.robot_xy() or (sz["x"], sz["y"])
        self.get_logger().info("任务开始：从启停区%d出发" % self.zone)
        self.start_leg(start_xy, int(sz["node"]))

    def start_leg(self, from_xy, from_node):
        name = self.planner.sequence[self.leg_index]
        leg = self.planner.plan_leg(self.core, from_xy, from_node, name, self.zone, self.seg, self.nodes, self.leg_index)
        if not leg["reachable"]:
            self.state = "FAILED"
            self.publish_path(self.pub_cur, [], 0.0)
            self.get_logger().error("第%d段去 %s 规划失败：%s" % (self.leg_index + 1, name, leg["warning"]))
            return
        self.leg = leg
        chain = leg["node_chain"]
        self.leg_snapshot = {
            "segs": {(a, b): self.pair_status(a, b) for a, b in zip(chain, chain[1:])},
            "nodes": {n: self.nodes[n]["status"] for n in chain[1:-1]},
        }
        self.state = "RUNNING"
        self.path_stamp = self.publish_path(self.pub_cur, leg["waypoints"], math.radians(leg["yaw_deg"]))
        self.get_logger().info("第%d段 -> %s：路口 %s，长 %.2f m %s" % (
            self.leg_index + 1, name, "-".join(map(str, chain)), leg["length"], leg["warning"]))
        self.publish_preview()

    def check_replan(self):
        chain = self.leg["node_chain"]
        reason = None
        for (a, b), before in self.leg_snapshot["segs"].items():
            now = self.pair_status(a, b)
            if now != before and now in ("blocked", "offset"):
                reason = "路段 %d-%d 变为%s" % (a, b, "堵死" if now == "blocked" else "需偏移")
                break
        if reason is None:
            for n, before in self.leg_snapshot["nodes"].items():
                if self.nodes[n]["status"] == "blocked" and before != "blocked":
                    reason = "路口 %d 被堵" % n
                    break
        if reason is None:
            return
        xy = self.robot_xy()
        from_node = self.last_node if self.last_node is not None else chain[0]
        self.get_logger().warn("%s，从路口%d重新规划" % (reason, from_node))
        self.start_leg(xy or (NODES[from_node]["x"], NODES[from_node]["y"]), from_node)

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
        tgt = self.planner.target_of(self.leg["target"], self.zone)
        rest = self.planner.plan_sequence(self.core, self.zone, self.seg, self.nodes,
                                          self.leg_index + 1, (tgt["x"], tgt["y"]), int(tgt["node"]))
        legs = [self.leg] + rest
        pts = [wp for lg in legs for wp in lg["waypoints"]]
        self.publish_path(self.pub_all, pts, 0.0)
        m = String()
        m.data = json.dumps({"start_zone": self.zone, "current_leg": self.leg_index, "legs": legs}, ensure_ascii=False)
        self.pub_plan.publish(m)

    def publish_idle_preview(self):
        legs = self.planner.plan_sequence(self.core, self.zone, self.seg, self.nodes, 0)
        pts = [wp for lg in legs for wp in lg["waypoints"]]
        self.publish_path(self.pub_all, pts, 0.0)

    def publish_status(self):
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
        banner_text = f"当前({self.leg_index + 1}-8):{cur_target}"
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
