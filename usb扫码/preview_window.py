#!/usr/bin/env python3
"""显示后台扫码服务发布的画面；不打开摄像头或串口。"""

import argparse
import base64
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from scanner import Code, Preview


WINDOW = "USB Scanner Preview - Q / Esc to quit"
RUNTIME = Path("/run/usb-qr-f407")


def load_preview(snapshot_path, renderer):
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    jpeg = base64.b64decode(snapshot["jpeg"], validate=True)
    frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("预览图像无效")

    def codes(items):
        return [Code(item["kind"], base64.b64decode(item["raw"], validate=True),
                     tuple(tuple(point) for point in item["points"])) for item in items]

    renderer.latest = codes(snapshot["latest_codes"])
    renderer.scanned_at = snapshot["scanned_at"]
    return renderer.render(frame, codes(snapshot["codes"]), snapshot["count"])


def show_preview(snapshot_path, request_path, fullscreen=False):
    request_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    request_path.touch()
    last_request = time.monotonic()
    last_stamp = None
    image = None
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        if fullscreen:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        # Qt 中文绘图必须在创建图形窗口后初始化。
        renderer = Preview(cv2)
        waiting = np.full((480, 800, 3), 28, dtype=np.uint8)
        renderer.text(waiting, "等待后台扫码服务 / USB 摄像头", (55, 210), 26)
        renderer.text(waiting, "按 Q 或 Esc 关闭预览；后台继续扫码发送", (55, 265), 20)
        while True:
            now = time.monotonic()
            if now - last_request >= 1:
                request_path.touch()
                last_request = now
            try:
                stat = snapshot_path.stat()
                fresh = stat.st_mtime >= started and time.time() - stat.st_mtime < 5
                if not fresh:
                    image = None
                elif stat.st_mtime_ns != last_stamp:
                    last_stamp = stat.st_mtime_ns
                    image = load_preview(snapshot_path, renderer)
            except (OSError, ValueError, KeyError, TypeError, cv2.error):
                image = None
            cv2.imshow(WINDOW, image if image is not None else waiting)
            if cv2.waitKey(30) & 0xFF in (ord("q"), ord("Q"), 27):
                return
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return
    finally:
        request_path.unlink(missing_ok=True)
        cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fullscreen", action="store_true", help="全屏显示预览")
    parser.add_argument("--snapshot", type=Path, default=RUNTIME / "preview.json")
    parser.add_argument("--request", type=Path, default=RUNTIME / "preview.request")
    args = parser.parse_args(argv)
    try:
        if not os.environ.get("DISPLAY"):
            raise RuntimeError("未检测到图形桌面 DISPLAY，请在鲁班猫桌面打开预览。")
        show_preview(args.snapshot, args.request, args.fullscreen)
        return 0
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, cv2.error) as exc:
        print(f"无法打开扫码预览：{exc}。请检查后台扫码服务及运行目录权限。", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
