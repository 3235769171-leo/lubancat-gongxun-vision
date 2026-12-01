#!/usr/bin/env bash
# 仿真模式：虚拟雷达 + 障碍识别 + 任务规划 + 路径跟踪 + 虚拟小车。不需要场地和底盘。
# 用法：bash 仿真启动.sh [启停区编号1或2]
set -euo pipefail
c=d6-ros2
zone="${1:-1}"
if [[ "$(sudo docker inspect -f '{{.State.Running}}' $c 2>/dev/null || true)" != true ]]; then
  sudo docker start $c >/dev/null
fi
sudo docker exec $c pkill -INT -f 'field_obstacle' >/dev/null 2>&1 || true
sleep 2
sudo docker exec -d $c bash -lc "source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash && exec ros2 launch field_obstacle sim.launch.py start_zone:=$zone > /ws/sim.log 2>&1"
sleep 5
if sudo docker exec $c pgrep -f mission_node >/dev/null 2>&1; then
  echo "仿真已启动（启停区$zone 出发，3 秒后自动开始任务）。"
  echo "  看输出：bash 查看仿真输出.sh"
  echo "  看画面：bash 打开RViz.sh"
  echo "  放障碍：bash 仿真放障碍物.sh 1.2 1.6   （或在 RViz 里用 2D Pose Estimate 点一下）"
  echo "  任务：  bash 任务命令.sh reset / start / stop"
else
  echo '仿真没有起来，请看 /ws/sim.log' >&2
  tail -n 30 /home/cat/Documents/Codex/2026-11-21/hi/work/ros_ws/sim.log >&2
  exit 1
fi
