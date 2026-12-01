#!/usr/bin/env python3
"""开机扫码入口：等待 USB 摄像头和 UART9 就绪，再运行扫码程序。"""

import os
from pathlib import Path
import sys
import time

from scanner import list_cameras, select_camera


ROOT = Path(__file__).resolve().parent
SERIAL_DEVICE = "/dev/ttyS9"
SERIAL_BAUD = 115200
PREVIEW_DIRECTORY = "/run/usb-qr-f407"


def wait_for_devices():
    last_status = None
    while True:
        try:
            camera = select_camera("auto", list_cameras())
        except RuntimeError:
            status = "等待 USB 摄像头接入；每 3 秒检查一次。"
        else:
            if os.access(SERIAL_DEVICE, os.R_OK | os.W_OK):
                print(f"设备已就绪：USB 摄像头 {camera}，串口 {SERIAL_DEVICE}。", flush=True)
                return
            status = f"等待串口 {SERIAL_DEVICE} 就绪并具有读写权限；每 3 秒检查一次。"
        if status != last_status:
            print(status, flush=True)
            last_status = status
        time.sleep(3)


def main():
    wait_for_devices()
    # 替换当前进程；运行中的设备错误交给 systemd 重启并重新等待设备。
    os.execv(sys.executable, [
        sys.executable, str(ROOT / "scanner.py"),
        "--no-preview", "--serial", SERIAL_DEVICE,
        "--baud", str(SERIAL_BAUD), "--serial-format", "text",
        "--fourcc", "MJPG",
        "--preview-dir", PREVIEW_DIRECTORY,
    ])


if __name__ == "__main__":
    main()
