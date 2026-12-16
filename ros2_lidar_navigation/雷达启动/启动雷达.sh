#!/usr/bin/env bash
set -euo pipefail
container=d6-ros2
cp2102=/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0
ports=()
if [[ -c "$cp2102" ]]; then
  ports+=("$(readlink -f "$cp2102")")
fi
# 这批 CH340 没有独立序列号，逐个核对，避免多个同名转接板共用一个 by-id 链接。
for port in /dev/ttyUSB*; do
  [[ -c "$port" ]] || continue
  props="$(udevadm info -q property -n "$port" 2>/dev/null)" || continue
  if grep -qx 'ID_VENDOR_ID=1a86' <<<"$props" && grep -qx 'ID_MODEL_ID=7523' <<<"$props" &&
     grep -qx 'ID_SERIAL=1a86_USB_Serial' <<<"$props"; then
    ports+=("$port")
  fi
done
if (( ${#ports[@]} == 0 )); then
  echo '未找到 COIN-D6 的 CP2102 或 CH340 转接板，请检查 USB 连接。' >&2
  exit 1
elif (( ${#ports[@]} > 1 )); then
  echo "检测到多个匹配的串口 ${ports[*]}，请只保留雷达对应的转接板。" >&2
  exit 1
fi
host_port="${ports[0]}"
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
