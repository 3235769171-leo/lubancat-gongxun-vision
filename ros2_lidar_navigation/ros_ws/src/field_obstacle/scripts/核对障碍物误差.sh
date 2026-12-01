#!/usr/bin/env bash
set -euo pipefail
sudo docker exec -i d6-ros2 bash -lc "source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash && ros2 run field_obstacle probe $*"
