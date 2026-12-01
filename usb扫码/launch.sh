#!/usr/bin/env bash
# 桌面入口只查看后台扫码画面，不重复打开摄像头或串口。
set -euo pipefail
scanner_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec 9>"$scanner_dir/.preview-window.lock"
if ! flock -n 9; then
    exit 0
fi
# 使用普通 X11 绘图，避免板卡缺少桌面 OpenGL 驱动时加载失败。
export QT_XCB_GL_INTEGRATION=none
if setsid --wait /usr/bin/python3 "$scanner_dir/preview_window.py" --fullscreen >>"$scanner_dir/preview.log" 2>&1; then
    exit 0
else
    scanner_status=$?
    if command -v zenity >/dev/null 2>&1; then
        zenity --error --title="USB扫码" \
            --text="预览窗口未能打开。详细信息见：$scanner_dir/preview.log" || true
    fi
    exit "$scanner_status"
fi
