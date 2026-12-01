#!/usr/bin/env bash
# 使用发行版 ARM64 软件包，避免在开发板上编译 OpenCV。
set -euo pipefail
if ! command -v apt-get >/dev/null 2>&1; then
    echo '此安装脚本适用于 Debian / Ubuntu；其他发行版请安装 Python 3、OpenCV、pyzbar 和 ZBar。' >&2
    exit 1
fi
if [ "$(id -u)" -eq 0 ]; then
    apt-get update
    apt-get install -y python3-opencv python3-pyzbar libzbar0 python3-serial
else
    sudo apt-get update
    sudo apt-get install -y python3-opencv python3-pyzbar libzbar0 python3-serial
fi
/usr/bin/python3 -c 'import cv2; from pyzbar.pyzbar import decode; print("扫码依赖已就绪，OpenCV:", cv2.__version__)'
