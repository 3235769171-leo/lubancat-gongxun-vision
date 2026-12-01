#!/usr/bin/env bash
set -euo pipefail
echo '正在检查 /scan，请保持雷达通电……'
sudo docker exec -i d6-ros2 bash -lc 'source /opt/ros/jazzy/setup.bash && python3 -' <<'PY'
import math
import time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

class ScanCheck(Node):
    def __init__(self):
        super().__init__('scan_check')
        self.times = []
        self.last_scan = None
        self.create_subscription(LaserScan, '/scan', self.receive, 10)
    def receive(self, msg):
        self.times.append(time.monotonic())
        self.last_scan = msg

rclpy.init()
node = ScanCheck()
deadline = time.monotonic() + 10
while time.monotonic() < deadline and len(node.times) < 30:
    rclpy.spin_once(node, timeout_sec=0.5)
if len(node.times) < 2:
    print('没有收到足够的 /scan 数据，请检查驱动、串口和供电。')
    node.destroy_node()
    rclpy.shutdown()
    raise SystemExit(1)
scan = node.last_scan
valid = sum(math.isfinite(x) and scan.range_min <= x <= scan.range_max for x in scan.ranges)
rate = (len(node.times) - 1) / (node.times[-1] - node.times[0])
print(f'/scan 频率：{rate:.1f} Hz；每圈采样位：{len(scan.ranges)}；最后一圈有效距离：{valid}；坐标系：{scan.header.frame_id}')
if not valid:
    print('本圈没有有效距离，请检查雷达和周围环境。')
node.destroy_node()
rclpy.shutdown()
if not valid:
    raise SystemExit(1)
PY
