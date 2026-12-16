#!/usr/bin/env bash
# Offline replay. Closing RViz also ends this isolated simulation.
set -euo pipefail
ws="$(cd -- "$(dirname "$0")/../ros_ws" && pwd -P)"
file="${1:-}"
if [[ -z "$file" ]]; then
    file="$(find "$ws/openings" -maxdepth 1 -type f -regextype posix-extended -regex '.*/z[12]-[0-9]+\.json' -printf '%f\n' | sort -t- -k2,2nr | head -n1)"
fi
file="${file##*/}"
[[ "$file" =~ ^z([12])-[0-9]+\.json$ && -f "$ws/openings/$file" ]] || { echo '没有该局的锁图文件' >&2; exit 2; }
zone="${BASH_REMATCH[1]}"
auth="${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}"
exec sudo -n docker run --rm --pull=never --network none --hostname lubancat --name "gx-replay-$$" \
    -e ROS_DOMAIN_ID=87 -e PYTHONDONTWRITEBYTECODE=1 -e DISPLAY="${DISPLAY:-:0}" -e XAUTHORITY=/tmp/rviz.Xauthority \
    -e QT_X11_NO_MITSHM=1 -e LIBGL_ALWAYS_SOFTWARE=1 -v "$auth:/tmp/rviz.Xauthority:ro" \
    -v /usr/share/fonts/truetype/wqy:/usr/share/fonts/truetype/wqy:ro -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
    -v "$ws:/ws:ro" d6-ros2-rviz:local bash -lc '
        source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash || exit 1
        ros2 launch field_obstacle sim.launch.py start_zone:="$1" capture_file:="/ws/openings/$2" &
        exec rviz2 -d /ws/src/field_obstacle/competition.rviz' _ "$zone" "$file"
