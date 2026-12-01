#!/usr/bin/env bash
set -euo pipefail
container=d6-ros2
serial_id=/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0
if [[ ! -e "$serial_id" ]]; then
  echo '未找到预期的雷达转接板，请检查 USB 连接。' >&2
  exit 1
fi
host_port="$(readlink -f "$serial_id")"
container_port="$(sudo docker inspect -f '{{range .HostConfig.Devices}}{{if eq .PathInContainer "/dev/ttyUSB0"}}{{.PathOnHost}}{{end}}{{end}}' "$container" 2>/dev/null || true)"
if [[ "$host_port" != "$container_port" ]]; then
  echo "雷达串口变为 $host_port（原容器指向 ${container_port:-无}），正在自动更新容器串口映射……"
  sudo docker rm -f "$container" >/dev/null 2>&1 || true
  sudo docker run -d --name "$container" --network host --device="${host_port}:/dev/ttyUSB0" \
    -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
    -v /run/user/1000/gdm/Xauthority:/tmp/rviz.Xauthority:ro \
    -v /home/cat/Documents/Codex/2026-11-21/hi/work/ros_ws:/ws \
    -e NO_PROXY=localhost,127.0.0.1,::1 -e no_proxy=localhost,127.0.0.1,::1 \
    -e HTTP_PROXY=http://127.0.0.1:17897 -e HTTPS_PROXY=http://127.0.0.1:17897 \
    -e http_proxy=http://127.0.0.1:17897 -e https_proxy=http://127.0.0.1:17897 \
    d6-ros2-rviz:local sleep infinity >/dev/null
fi
if [[ "$(sudo docker inspect -f '{{.State.Running}}' "$container")" != true ]]; then
  sudo docker start "$container" >/dev/null
fi
if ! sudo docker exec "$container" pgrep -x cspc_lidar >/dev/null 2>&1; then
  sudo docker exec -d "$container" bash -lc 'source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash && exec ros2 run cspc_lidar cspc_lidar --ros-args -p port:=/dev/ttyUSB0 -p frame_id:=laser_link >> /ws/lidar.log 2>&1' >/dev/null
  sleep 2
fi
if ! sudo docker exec "$container" pgrep -f detector_node >/dev/null 2>&1; then
  sudo docker exec -d "$container" bash -lc 'source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash && exec ros2 launch field_obstacle detect.launch.py >> /ws/detector.log 2>&1' >/dev/null
  sleep 2
fi
if sudo docker exec "$container" pgrep -x cspc_lidar >/dev/null 2>&1 && sudo docker exec "$container" pgrep -f detector_node >/dev/null 2>&1; then
  echo '雷达驱动与障碍物识别/路网规划节点均已启动。运行“查看障碍物与路线.sh”或“打开RViz.sh”查看。'
else
  echo '部分节点未能保持运行，请检查 /ws/lidar.log 和 /ws/detector.log。' >&2
  exit 1
fi
