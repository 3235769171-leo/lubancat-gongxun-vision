#!/usr/bin/env bash
# 用法：bash 任务命令.sh start | stop | reset
#   reset 会把仿真小车放回启停区，然后 start 重新跑一遍
set -euo pipefail
cmd="${1:-}"
case "$cmd" in start|stop|reset) ;; *) echo '用法：bash 任务命令.sh start | stop | reset' >&2; exit 1;; esac
sudo docker exec d6-ros2 bash -lc "source /opt/ros/jazzy/setup.bash && ros2 topic pub --once -w 1 /mission_cmd std_msgs/msg/String \"{data: '$cmd'}\"" >/dev/null
echo "已发送任务命令：$cmd"
