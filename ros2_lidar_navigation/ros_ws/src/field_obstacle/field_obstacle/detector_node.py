# -*- coding: utf-8 -*-
"""
ROS 2 障碍物识别与路网规划节点。
功能：
1. 订阅 /scan，并根据参数 (lidar_x, lidar_y, lidar_yaw_deg) 发布 map -> laser_link 的静态/动态 TF。
   仅在开局接收连续有效扫描，锁图后不再接收新扫描。
2. 将扫描点换算到 map 坐标系，过滤场外与围挡点，进行多帧累积与聚类、中心补偿。
3. 判定 12 条路段和 9 个路口的通行状态（通 / 偏移通过 / 堵死），并用 Dijkstra 规划到各工位的最短路线。
4. 发布：
   - /obstacles (std_msgs/String, JSON)
   - /blocked_channels (std_msgs/String, JSON)
   - /planned_routes (std_msgs/String, JSON)
   - /plan (nav_msgs/Path, 当前目标路线)
   - /obstacle_grid (nav_msgs/OccupancyGrid)
   - /obstacle_markers (visualization_msgs/MarkerArray, 含场地边框、4个黄色禁行块、12条路段颜色、障碍物框与坐标文字)
"""
import json
import math
import os
from typing import Dict, List

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, PoseStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid, Path
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import LaserScan
from std_msgs.msg import ColorRGBA, String
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray
import yaml

from .core import FieldObstacleCore, NO_DRIVE_ZONES, NODES, SEGMENTS, STATIONS
from .mission import opening_pose, MissionPlanner
from .opening import validate_record,valid_frame,frame_of
from .text_marker import make_zh_text_marker


def quat_from_yaw(yaw: float):
    return (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class ObstacleDetectorNode(Node):
    def __init__(self):
        super().__init__("obstacle_detector")

        # 默认配置文件路径
        default_cfg_path = ""
        try:
            share_dir = get_package_share_directory("field_obstacle")
            default_cfg_path = os.path.join(share_dir, "config", "field.yaml")
        except Exception:
            pass

        self.declare_parameter("config_file", default_cfg_path)
        cfg_file = self.get_parameter("config_file").get_parameter_value().string_value

        file_cfg: Dict = {}
        if cfg_file and os.path.exists(cfg_file):
            with open(cfg_file, "r", encoding="utf-8") as f:
                file_cfg = yaml.safe_load(f) or {}
            self.get_logger().info(f"已加载场地配置文件: {cfg_file}")

        self.zone = self.declare_parameter("start_zone", int(file_cfg.get("start_zone", 1))).value
        lx,ly,angle = opening_pose(file_cfg,self.zone)
        self.declare_parameter("lidar_x", float(lx))
        self.declare_parameter("lidar_y", float(ly))
        self.declare_parameter("lidar_z", float(file_cfg.get("lidar_z",0.1)))
        self.declare_parameter("lidar_yaw_deg", float(angle))
        self.declare_parameter("publish_tf", bool(file_cfg.get("publish_tf", True)))
        self.declare_parameter("start_node", int(MissionPlanner(file_cfg).start_zones[self.zone]["node"]))
        self.required = max(3, int(file_cfg.get("capture_frames",12)))
        self.snapshot = None
        self.last_ns = 0
        self.pose_key = None
        self.declare_parameter("default_goal_node", int(file_cfg.get("default_goal_node", 8)))

        self.declare_parameter("edge_margin", float(file_cfg.get("edge_margin", 0.05)))
        self.declare_parameter("min_range", float(file_cfg.get("min_range", 0.12)))
        self.declare_parameter("max_range", float(file_cfg.get("max_range", 3.50)))
        self.declare_parameter("hit_th", int(file_cfg.get("hit_th", 5)))
        self.declare_parameter("obstacle_half_depth", float(file_cfg.get("obstacle_half_depth", 0.04)))
        self.declare_parameter("vehicle_width", float(file_cfg.get("vehicle_width", 0.26)))
        self.declare_parameter("clearance_margin", float(file_cfg.get("clearance_margin", 0.04)))

        self.core = FieldObstacleCore(file_cfg)
        self._sync_params_to_core()

        self.tf_broadcaster = TransformBroadcaster(self)

        self.pub_obstacles = self.create_publisher(String, "/obstacles", 10)
        self.pub_channels = self.create_publisher(String, "/blocked_channels", 10)
        self.pub_routes = self.create_publisher(String, "/planned_routes", 10)
        self.pub_path = self.create_publisher(Path, "/plan", 10)
        self.pub_grid = self.create_publisher(OccupancyGrid, "/obstacle_grid", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/obstacle_markers", 10)
        self.pub_network = self.create_publisher(String, "/network_status", 10)

        self.declare_parameter("scan_topic", str(file_cfg.get("scan_topic", "/scan")))
        scan_topic = self.get_parameter("scan_topic").value
        recording = self.declare_parameter("capture_file","").value
        self.live_preview = self.declare_parameter("live_preview",False).value
        if recording == "none":
            recording = ""
        self.scan_sub = None
        if not recording:
            self.scan_sub = self.create_subscription(LaserScan, scan_topic, self.on_scan, 10)
            self.get_logger().info(f"订阅雷达话题: {scan_topic}")
        self.create_subscription(PoseStamped, "/goal_pose", self.on_goal_pose, 10)

        self.goal_node = self.get_parameter("default_goal_node").get_parameter_value().integer_value
        self.frame_count = 0
        self.last_summary_str = ""
        self.create_timer(1.0, self.on_print_timer)

        self.create_timer(0.5, self.publish_locked)
        self.get_logger().info("实时标定，禁止任务发车" if self.live_preview else
                               f"启停区{self.zone}，开局使用 {self.required} 圈，整局只锁图一次")
        if recording:
            with open(recording) as f:
                record = json.load(f)
            validate_record(record,self.zone,self.required)
            for frame in record["frames"]:
                scan = LaserScan()
                scan.header.stamp.sec,scan.header.stamp.nanosec = divmod(frame['ns'],1000000000)
                scan.header.frame_id = "laser_link"
                scan.angle_min,scan.angle_increment = frame["start"],frame["step"]
                scan.ranges = frame["ranges"]
                self.on_scan(scan)

    def _sync_params_to_core(self):
        self.core.edge_margin = self.get_parameter("edge_margin").value
        self.core.min_range = self.get_parameter("min_range").value
        self.core.max_range = self.get_parameter("max_range").value
        self.core.hit_th = int(self.get_parameter("hit_th").value)
        self.core.obstacle_half_depth = self.get_parameter("obstacle_half_depth").value
        self.core.vehicle_width = self.get_parameter("vehicle_width").value
        self.core.clearance_margin = self.get_parameter("clearance_margin").value

    def on_goal_pose(self, msg: PoseStamped):
        gx = msg.pose.position.x
        gy = msg.pose.position.y
        best_nid = min(NODES.keys(), key=lambda nid: math.hypot(NODES[nid]["x"] - gx, NODES[nid]["y"] - gy))
        self.goal_node = best_nid
        self.get_logger().info(f"收到 RViz 目标点 ({gx:.2f}, {gy:.2f}) -> 匹配到最近路口 {best_nid}: {NODES[best_nid]['name']}")

    def on_scan(self, msg: LaserScan):
        if self.snapshot is not None:
            return
        ns = msg.header.stamp.sec*1000000000 + msg.header.stamp.nanosec
        if ns <= self.last_ns:
            return
        if not valid_frame(frame_of(msg)):
            self.frame_count = 0
            self.core.reset_hits()
            return
        self._sync_params_to_core()
        lx = float(self.get_parameter("lidar_x").value)
        ly = float(self.get_parameter("lidar_y").value)
        lz = float(self.get_parameter("lidar_z").value)
        lyaw_deg = float(self.get_parameter("lidar_yaw_deg").value)
        lyaw = math.radians(lyaw_deg)
        start_node = int(self.get_parameter("start_node").value)
        if start_node not in NODES:
            start_node = 9

        now_msg = self.get_clock().now().to_msg()

        key = (lx,ly,lyaw_deg,msg.header.frame_id)
        if key != self.pose_key or ns-self.last_ns > 500000000:
            self.frame_count = 0
            self.core.reset_hits()
        self.pose_key, self.last_ns = key, ns

        # 1. 发布 map -> laser_link TF
        if self.get_parameter("publish_tf").value:
            t = TransformStamped()
            t.header.stamp = now_msg
            t.header.frame_id = "map"
            t.child_frame_id = msg.header.frame_id or "laser_link"
            t.transform.translation.x = lx
            t.transform.translation.y = ly
            t.transform.translation.z = lz
            qx, qy, qz, qw = quat_from_yaw(lyaw)
            t.transform.rotation.x = qx
            t.transform.rotation.y = qy
            t.transform.rotation.z = qz
            t.transform.rotation.w = qw
            self.tf_broadcaster.sendTransform(t)

        # 2. 坐标转换与过滤
        kept_pts, excluded_pts = self.core.transform_and_filter(
            list(msg.ranges),
            msg.angle_min,
            msg.angle_increment,
            lx,
            ly,
            lyaw,
        )

        # 3. 多帧累积 + 聚类 + 中心补偿
        active_cells = self.core.update_grid(kept_pts)
        self.frame_count += 1
        if self.live_preview:
            obstacles = self.core.cluster_obstacles(active_cells,lx,ly)
            segments,_ = self.core.evaluate_network(obstacles)
            self._publish_grid(now_msg)
            self._publish_markers(obstacles,segments,{},kept_pts,excluded_pts,lx,ly,now_msg)
            self._publish_path({},now_msg)
            self.pub_obstacles.publish(String(data=json.dumps(dict(obstacles=obstacles,locked=False,
                     lidar_pose=dict(x=lx,y=ly,yaw_deg=lyaw_deg)))))
            return
        if self.frame_count < self.required:
            return
        obstacles = self.core.cluster_obstacles(active_cells, lx, ly)

        # 4. 评估 12 条路段与 9 个路口
        seg_status, node_status = self.core.evaluate_network(obstacles)

        self.snapshot = (lx,ly,lyaw_deg,start_node,obstacles,seg_status,node_status,kept_pts,excluded_pts)
        if self.scan_sub is not None:
            self.destroy_subscription(self.scan_sub)
        self.get_logger().info(f"LOCKED zone={self.zone} frames={self.frame_count} stamp={ns} obstacles={len(obstacles)}")
        self.publish_locked()

    def publish_locked(self):
        if self.snapshot is None:
            return
        lx,ly,lyaw_deg,start_node,obstacles,seg_status,node_status,kept_pts,excluded_pts = self.snapshot
        now_msg = self.get_clock().now().to_msg()
        net_msg = String()
        net_msg.data = json.dumps({"locked": True, "start_zone": self.zone, "stamp_ns": self.last_ns,
                                   "frames": self.frame_count,"obstacles":obstacles,
                                   "segments":seg_status, "nodes":node_status},ensure_ascii=False)
        self.pub_network.publish(net_msg)

        # 5. 计算从 start_node 到各主要工位及当前 goal_node 的路线
        routes_to_stations = {}
        for st_name, st_nid in STATIONS.items():
            routes_to_stations[st_name] = self.core.plan_route(start_node, st_nid, seg_status, node_status)
        active_route = self.core.plan_route(start_node, self.goal_node, seg_status, node_status)

        # 6. 发布 JSON 话题
        obs_msg = String()
        obs_msg.data = json.dumps({"obstacles": obstacles, "lidar_pose": {"x": lx, "y": ly, "yaw_deg": lyaw_deg}}, ensure_ascii=False)
        self.pub_obstacles.publish(obs_msg)

        ch_list = [
            {
                "id": s["id"],
                "名称": s["name"],
                "状态": s["status_cn"],
                "status": s["status"],
                "剩余宽度": s["free_width"],
                "建议偏移坐标": s["pass_coord"],
                "障碍物编号": s["obstacles"],
            }
            for s in seg_status.values()
        ]
        ch_msg = String()
        ch_msg.data = json.dumps({"channels": ch_list}, ensure_ascii=False)
        self.pub_channels.publish(ch_msg)

        rt_msg = String()
        rt_msg.data = json.dumps({"start_node": start_node, "active_route": active_route, "stations": routes_to_stations}, ensure_ascii=False)
        self.pub_routes.publish(rt_msg)

        # 7. 发布 nav_msgs/Path 及 OccupancyGrid 及 RViz MarkerArray
        self._publish_path(active_route, now_msg)
        self._publish_grid(now_msg)
        self._publish_markers(obstacles, seg_status, active_route, kept_pts, excluded_pts, lx, ly, now_msg)

        # 更新终端摘要
        blocked_names = [f"{s['name']}({s['status_cn']}:余{s['free_width']:.2f}m)" for s in seg_status.values() if s["status"] != "clear"]
        obs_brief = [f"#{o['id']}({o['x']:.3f}, {o['y']:.3f}, {o['width']:.2f}x{o['depth']:.2f}m, {o['cells']}格)" for o in obstacles]
        chain_str = " -> ".join(str(n) for n in active_route["node_chain"]) if active_route["reachable"] else "无解"
        self.last_summary_str = (
            f"障碍物({len(obstacles)}): {', '.join(obs_brief) if obs_brief else '无'} | "
            f"受影响路段: {', '.join(blocked_names) if blocked_names else '全部畅通'} | "
            f"规划路线(路口{start_node}->路口{self.goal_node}): {chain_str}"
        )

    def on_print_timer(self):
        if self.last_summary_str and self.last_summary_str != getattr(self,"reported",None):
            self.get_logger().info(self.last_summary_str)
            self.reported = self.last_summary_str

    def _publish_path(self, route: Dict, stamp):
        path = Path()
        path.header.stamp = stamp
        path.header.frame_id = "map"
        for wx, wy in route.get("waypoints", []):
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x = float(wx)
            ps.pose.position.y = float(wy)
            ps.pose.position.z = 0.03
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self.pub_path.publish(path)

    def _publish_grid(self, stamp):
        grid = OccupancyGrid()
        grid.header.stamp = stamp
        grid.header.frame_id = "map"
        grid.info.resolution = self.core.res
        grid.info.width = self.core.nx
        grid.info.height = self.core.ny
        grid.info.origin.orientation.w = 1.0
        flat = []
        hth = self.core.hit_th
        hmax = float(self.core.hit_max)
        for iy in range(self.core.ny):
            row = self.core.hits[iy]
            for ix in range(self.core.nx):
                v = row[ix]
                if v >= hth:
                    flat.append(100)
                elif v > 0:
                    flat.append(int(50 * v / hmax))
                else:
                    flat.append(0)
        grid.data = flat
        self.pub_grid.publish(grid)

    def _publish_markers(
        self,
        obstacles: List[Dict],
        seg_status: Dict[str, Dict],
        active_route: Dict,
        kept_pts,
        excluded_pts,
        lx: float,
        ly: float,
        stamp,
    ):
        ma = MarkerArray()

        # 先发一个 DELETEALL 防止残留旧障碍物标签
        clear_m = Marker()
        clear_m.action = Marker.DELETEALL
        ma.markers.append(clear_m)

        # 1. 赛场外框 (2.4 x 2.4)
        border = Marker()
        border.header.frame_id = "map"
        border.header.stamp = stamp
        border.ns = "field_border"
        border.id = 1
        border.type = Marker.LINE_STRIP
        border.action = Marker.ADD
        border.scale.x = 0.02
        border.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.9)
        fw, fh = self.core.field_w, self.core.field_h
        for px, py in [(0.0, 0.0), (fw, 0.0), (fw, fh), (0.0, fh), (0.0, 0.0)]:
            border.points.append(Point(x=float(px), y=float(py), z=0.0))
        ma.markers.append(border)

        # 2. 4 个米色/黄色禁行区方块及“禁行区”文字
        for idx, z in enumerate(NO_DRIVE_ZONES, start=1):
            cx = 0.5 * (z["x_min"] + z["x_max"])
            cy = 0.5 * (z["y_min"] + z["y_max"])
            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp = stamp
            m.ns = "no_drive_zones"
            m.id = idx
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x = cx
            m.pose.position.y = cy
            m.pose.position.z = 0.005
            m.pose.orientation.w = 1.0
            m.scale.x = z["x_max"] - z["x_min"]
            m.scale.y = z["y_max"] - z["y_min"]
            m.scale.z = 0.01
            m.color = ColorRGBA(r=0.92, g=0.84, b=0.42, a=0.45)
            ma.markers.append(m)

            lbl = make_zh_text_marker(
                "map", stamp, "no_drive_zones", 100 + idx,
                "禁行区", cx, cy, 0.02,
                ColorRGBA(r=1.0, g=0.92, b=0.5, a=0.85),
                char_height_m=0.075, line_width=0.004,
            )
            ma.markers.append(lbl)

        # 2.5 五大功能区实物示意（启停区1/2蓝框、原料区转盘、粗加工区三色环、暂存区三色环、二维码板）
        # 启停区1 (右上 2.1~2.4, 2.1~2.4) & 启停区2 (右下 2.1~2.4, 0.0~0.3)
        for idx, (sx, sy, sname) in enumerate([(2.25, 2.25, "启停区1"), (2.25, 0.15, "启停区2")], start=1):
            sb = Marker()
            sb.header.frame_id = "map"
            sb.header.stamp = stamp
            sb.ns = "field_border"
            sb.id = 10 + idx
            sb.type = Marker.CUBE
            sb.action = Marker.ADD
            sb.pose.position.x, sb.pose.position.y, sb.pose.position.z = sx, sy, 0.003
            sb.pose.orientation.w = 1.0
            sb.scale.x, sb.scale.y, sb.scale.z = 0.30, 0.30, 0.006
            sb.color = ColorRGBA(r=0.1, g=0.35, b=0.95, a=0.55)
            ma.markers.append(sb)
            ma.markers.append(make_zh_text_marker(
                "map", stamp, "field_border", 20 + idx,
                sname, sx, sy - 0.21 if idx == 2 else sy + 0.21, 0.03,
                ColorRGBA(r=0.5, g=0.8, b=1.0, a=1.0),
                char_height_m=0.085, line_width=0.005,
            ))

        # 原料区转盘 (上边中点 (1.20, 2.48)，直径 0.32m 圆盘)
        tt = Marker()
        tt.header.frame_id = "map"
        tt.header.stamp = stamp
        tt.ns = "field_border"
        tt.id = 30
        tt.type = Marker.CYLINDER
        tt.action = Marker.ADD
        tt.pose.position.x, tt.pose.position.y, tt.pose.position.z = 1.20, 2.46, 0.02
        tt.pose.orientation.w = 1.0
        tt.scale.x, tt.scale.y, tt.scale.z = 0.30, 0.30, 0.04
        tt.color = ColorRGBA(r=0.85, g=0.85, b=0.9, a=0.75)
        ma.markers.append(tt)
        ma.markers.append(make_zh_text_marker(
            "map", stamp, "field_border", 31,
            "原料区(转盘)", 1.20, 2.67, 0.04,
            ColorRGBA(r=0.3, g=1.0, b=0.5, a=1.0),
            char_height_m=0.095, line_width=0.006,
        ))

        # 粗加工区 (下边三个彩色圆环: 红、绿、蓝)
        ring_colors = [
            ColorRGBA(r=1.0, g=0.25, b=0.25, a=0.9),
            ColorRGBA(r=0.2, g=0.95, b=0.3, a=0.9),
            ColorRGBA(r=0.25, g=0.55, b=1.0, a=0.9),
        ]
        for idx, rx in enumerate([1.05, 1.20, 1.35]):
            rg = Marker()
            rg.header.frame_id = "map"
            rg.header.stamp = stamp
            rg.ns = "field_border"
            rg.id = 40 + idx
            rg.type = Marker.CYLINDER
            rg.action = Marker.ADD
            rg.pose.position.x, rg.pose.position.y, rg.pose.position.z = rx, 0.12, 0.005
            rg.pose.orientation.w = 1.0
            rg.scale.x, rg.scale.y, rg.scale.z = 0.09, 0.09, 0.01
            rg.color = ring_colors[idx]
            ma.markers.append(rg)
        ma.markers.append(make_zh_text_marker(
            "map", stamp, "field_border", 45,
            "粗加工区", 1.20, -0.11, 0.04,
            ColorRGBA(r=1.0, g=0.75, b=0.25, a=1.0),
            char_height_m=0.095, line_width=0.006,
        ))

        # 暂存区 (左边三个彩色圆环: 红、绿、蓝)
        for idx, ry in enumerate([1.05, 1.20, 1.35]):
            rg = Marker()
            rg.header.frame_id = "map"
            rg.header.stamp = stamp
            rg.ns = "field_border"
            rg.id = 50 + idx
            rg.type = Marker.CYLINDER
            rg.action = Marker.ADD
            rg.pose.position.x, rg.pose.position.y, rg.pose.position.z = 0.12, ry, 0.005
            rg.pose.orientation.w = 1.0
            rg.scale.x, rg.scale.y, rg.scale.z = 0.09, 0.09, 0.01
            rg.color = ring_colors[idx]
            ma.markers.append(rg)
        ma.markers.append(make_zh_text_marker(
            "map", stamp, "field_border", 55,
            "暂存区", -0.20, 1.20, 0.04,
            ColorRGBA(r=1.0, g=0.5, b=0.9, a=1.0),
            char_height_m=0.095, line_width=0.006,
        ))

        # 二维码板 (右边中点 x=2.40, y=1.20)
        qr = Marker()
        qr.header.frame_id = "map"
        qr.header.stamp = stamp
        qr.ns = "field_border"
        qr.id = 60
        qr.type = Marker.CUBE
        qr.action = Marker.ADD
        qr.pose.position.x, qr.pose.position.y, qr.pose.position.z = 2.42, 1.20, 0.08
        qr.pose.orientation.w = 1.0
        qr.scale.x, qr.scale.y, qr.scale.z = 0.03, 0.22, 0.16
        qr.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.95)
        ma.markers.append(qr)
        ma.markers.append(make_zh_text_marker(
            "map", stamp, "field_border", 61,
            "二维码板", 2.66, 1.20, 0.04,
            ColorRGBA(r=0.3, g=0.95, b=1.0, a=1.0),
            char_height_m=0.095, line_width=0.006,
        ))

        # 3. 12 条路段状态显示（绿色=通，橙色=偏移通过，红色=堵死）
        for idx, seg in enumerate(SEGMENTS, start=1):
            st = seg_status[seg["id"]]
            u_nd, v_nd = NODES[seg["u"]], NODES[seg["v"]]
            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp = stamp
            m.ns = "road_segments"
            m.id = idx
            m.type = Marker.LINE_STRIP
            m.action = Marker.ADD
            m.scale.x = 0.03
            if st["status"] == "clear":
                m.color = ColorRGBA(r=0.2, g=0.85, b=0.3, a=0.65)
            elif st["status"] == "offset":
                m.color = ColorRGBA(r=1.0, g=0.75, b=0.1, a=0.9)
            else:
                m.color = ColorRGBA(r=0.95, g=0.2, b=0.2, a=0.95)
            m.points.append(Point(x=u_nd["x"], y=u_nd["y"], z=0.01))
            m.points.append(Point(x=v_nd["x"], y=v_nd["y"], z=0.01))
            ma.markers.append(m)

        # 4. 9 个路口圆点与编号
        for nid, nd in NODES.items():
            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp = stamp
            m.ns = "junctions"
            m.id = nid
            m.type = Marker.CYLINDER
            m.action = Marker.ADD
            m.pose.position.x = nd["x"]
            m.pose.position.y = nd["y"]
            m.pose.position.z = 0.01
            m.pose.orientation.w = 1.0
            m.scale.x = 0.08
            m.scale.y = 0.08
            m.scale.z = 0.02
            m.color = ColorRGBA(r=0.2, g=0.7, b=1.0, a=0.8)
            ma.markers.append(m)

            t = Marker()
            t.header.frame_id = "map"
            t.header.stamp = stamp
            t.ns = "junction_labels"
            t.id = nid
            t.type = Marker.TEXT_VIEW_FACING
            t.action = Marker.ADD
            t.pose.position.x = nd["x"] + 0.06
            t.pose.position.y = nd["y"] + 0.06
            t.pose.position.z = 0.08
            t.scale.z = 0.08
            t.color = ColorRGBA(r=0.8, g=0.95, b=1.0, a=0.9)
            t.text = f"#{nid}"
            ma.markers.append(t)

        # 5. 保留的场内扫描点（红色）与被过滤掉的场外/边界点（灰色）
        if kept_pts:
            kp = Marker()
            kp.header.frame_id = "map"
            kp.header.stamp = stamp
            kp.ns = "scan_filtered"
            kp.id = 1
            kp.type = Marker.POINTS
            kp.action = Marker.ADD
            kp.scale.x = 0.025
            kp.scale.y = 0.025
            kp.color = ColorRGBA(r=1.0, g=0.25, b=0.25, a=0.9)
            for px, py in kept_pts:
                kp.points.append(Point(x=float(px), y=float(py), z=0.04))
            ma.markers.append(kp)

        if excluded_pts:
            ep = Marker()
            ep.header.frame_id = "map"
            ep.header.stamp = stamp
            ep.ns = "scan_filtered"
            ep.id = 2
            ep.type = Marker.POINTS
            ep.action = Marker.ADD
            ep.scale.x = 0.018
            ep.scale.y = 0.018
            ep.color = ColorRGBA(r=0.55, g=0.55, b=0.55, a=0.5)
            for px, py in excluded_pts:
                ep.points.append(Point(x=float(px), y=float(py), z=0.02))
            ma.markers.append(ep)

        # 6. 识别到的障碍物实体与坐标文字
        for obs in obstacles:
            oid = obs["id"]
            box = Marker()
            box.header.frame_id = "map"
            box.header.stamp = stamp
            box.ns = "obstacles"
            box.id = oid
            box.type = Marker.CUBE
            box.action = Marker.ADD
            box.pose.position.x = obs["x"]
            box.pose.position.y = obs["y"]
            box.pose.position.z = 0.08
            box.pose.orientation.w = 1.0
            box.scale.x = max(obs["width"], 0.06)
            box.scale.y = max(obs["depth"], 0.06)
            box.scale.z = 0.16
            box.color = ColorRGBA(r=1.0, g=0.15, b=0.15, a=0.85)
            ma.markers.append(box)

            lbl = make_zh_text_marker(
                "map", stamp, "obstacle_labels", oid,
                f"障碍物({obs['x']:.2f},{obs['y']:.2f})",
                obs["x"], obs["y"] + 0.14, 0.18,
                ColorRGBA(r=1.0, g=0.95, b=0.2, a=1.0),
                char_height_m=0.075, line_width=0.005,
            )
            ma.markers.append(lbl)

        self.pub_markers.publish(ma)


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
