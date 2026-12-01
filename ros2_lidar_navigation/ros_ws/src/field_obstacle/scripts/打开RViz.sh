#!/usr/bin/env bash
set -euo pipefail
if [[ "$(sudo docker inspect -f '{{.State.Running}}' d6-ros2 2>/dev/null || true)" != true ]]; then
  echo '请先运行“启动雷达.sh”。' >&2
  exit 1
fi
if sudo docker exec d6-ros2 pgrep -x rviz2 >/dev/null 2>&1; then
  echo 'RViz2 已经打开。'
  exit 0
fi
config=/ws/rviz-field.rviz
if [[ ! -f /home/cat/Documents/Codex/2026-11-21/hi/work/ros_ws/rviz-field.rviz ]]; then
  config=/ws/rviz-lidar.rviz
fi
sudo docker exec -d -e DISPLAY=:0 -e XAUTHORITY=/tmp/rviz.Xauthority -e QT_X11_NO_MITSHM=1 -e LIBGL_ALWAYS_SOFTWARE=1 d6-ros2 bash -lc 'source /opt/ros/jazzy/setup.bash; exec rviz2 -d "$1" > /ws/rviz.log 2>&1' _ "$config"
sleep 3
if sudo docker exec d6-ros2 pgrep -x rviz2 >/dev/null 2>&1; then
  echo 'RViz2 已在鲁班猫桌面打开（加载赛场障碍物与路网视图）。'
else
  echo 'RViz2 启动失败，请检查鲁班猫图形桌面；日志位于 /ws/rviz.log。' >&2
  exit 1
fi
