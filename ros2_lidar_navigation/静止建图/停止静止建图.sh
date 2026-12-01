#!/usr/bin/env bash
set -euo pipefail
if [[ "$(sudo docker inspect -f '{{.State.Running}}' d6-ros2 2>/dev/null || true)" != true ]]; then
  echo '静止建图容器未运行。'
  exit 0
fi
sudo docker exec d6-ros2 bash -lc '
  pkill -INT -f "^/usr/bin/python3 /opt/ros/jazzy/bin/ros2 launch slam_toolbox online_async_launch.py .*slam_params_file:=/ws/static-slam.yaml" || true
  pkill -INT -f "^/opt/ros/jazzy/lib/tf2_ros/static_transform_publisher .*--frame-id odom --child-frame-id laser_link" || true
'
echo '已请求停止静止建图与固定位置发布；雷达驱动继续运行。'
