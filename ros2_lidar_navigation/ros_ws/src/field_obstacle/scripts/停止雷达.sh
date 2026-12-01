#!/usr/bin/env bash
set -euo pipefail
if sudo docker exec d6-ros2 pgrep -f detector_node >/dev/null 2>&1; then
  sudo docker exec d6-ros2 pkill -INT -f detector_node || true
  echo '已请求停止障碍物识别与规划节点。'
fi
if sudo docker exec d6-ros2 pgrep -x cspc_lidar >/dev/null 2>&1; then
  sudo docker exec d6-ros2 pkill -INT -x cspc_lidar || true
  echo '已请求停止雷达驱动。'
else
  echo '雷达驱动未运行。'
fi
