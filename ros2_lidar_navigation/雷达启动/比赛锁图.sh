#!/usr/bin/env bash
# Only runs after K3 in a ROS preset, or an explicit manual scan. No chassis UART.
set -euo pipefail
[[ $# == 1 && "$1" =~ ^[12]$ ]] || { echo '请指定 1 或 2 区' >&2; exit 2; }
ws="$(cd -- "$(dirname "$0")/../ros_ws" && pwd -P)"
exec 9>"${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/d6-competition.lock"
flock -n 9 || { echo '正在锁图' >&2; exit 1; }
ports=()
for port in /dev/ttyUSB*; do
    [[ -c "$port" ]] || continue
    props="$(udevadm info -q property -n "$port")" || continue
    if [[ "$(readlink -f /dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0)" == "$port" ]] ||
       { grep -qx 'ID_VENDOR_ID=1a86' <<<"$props" && grep -qx 'ID_MODEL_ID=7523' <<<"$props" &&
         grep -qx 'ID_SERIAL=1a86_USB_Serial' <<<"$props"; }; then
        ports+=("$port")
    fi
done
mkdir -p "$ws/openings"
if (( ${#ports[@]} == 0 )); then
    # 未插雷达：直接用同一套 ROS MissionPlanner 生成空场地最优路线。
    exec sudo -n docker run --rm --pull=never --network none         --name gx-d6-opening -e PYTHONDONTWRITEBYTECODE=1         -v "$ws:/ws:ro" -v "$ws/openings:/ws/openings:rw" d6-ros2-rviz:local         bash -lc 'source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash && exec python3 -B -m field_obstacle.competition_plan "$1" --no-lidar' _ "$1"
fi
(( ${#ports[@]} == 1 )) || { echo '找到多个 D6 转接板，无法唯一确定' >&2; exit 1; }
port="${ports[0]}"
if sudo -n fuser -s "$port"; then
    echo 'D6 已被占用，先关闭实时标定或雷达驱动' >&2
    exit 1
fi
# A private ROS graph prevents /scan_sim or an old /scan from satisfying a new request.
exec sudo -n docker run --rm --pull=never --network none --device="$port:/dev/ttyUSB0"     --name gx-d6-opening -e PYTHONDONTWRITEBYTECODE=1     -v "$ws:/ws:ro" -v "$ws/openings:/ws/openings:rw" d6-ros2-rviz:local     bash -lc 'source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash && exec python3 -B -m field_obstacle.competition_plan "$1"' _ "$1"
