#!/usr/bin/env bash
# 用法：bash 仿真放障碍物.sh 1.2 1.6        把虚拟障碍物移到 (1.2, 1.6)
#       bash 仿真放障碍物.sh 1.2 1.6 0.05   指定半径 5cm
#       bash 仿真放障碍物.sh add 0.3 0.8    再加一个
#       bash 仿真放障碍物.sh clear          清空
set -euo pipefail
data="$*"
if [[ -z "$data" ]]; then echo '用法：bash 仿真放障碍物.sh x y [半径] | add x y | clear' >&2; exit 1; fi
sudo docker exec d6-ros2 bash -lc "source /opt/ros/jazzy/setup.bash && ros2 topic pub --once -w 1 /sim_obstacle std_msgs/msg/String \"{data: '$data'}\"" >/dev/null
echo "已发送：$data"
