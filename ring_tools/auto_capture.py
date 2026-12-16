#!/home/cat/ring_tools/recognition/.venv/bin/python
"""鲁班猫 HBVCAM 自动连拍采图工具（原图无叠加，供 YOLO 训练/标定用）。

快捷键：
    Space   : 开始 / 暂停自动连拍
    S       : 立即手动拍 1 张
    + / -   : 缩短 / 延长自动拍照间隔（0.2s ~ 3.0s，默认 0.5s）
    Q / Esc : 退出
"""
from __future__ import annotations

import argparse
from datetime import datetime
import glob
from pathlib import Path
import sys
import time
import cv2


DEFAULT_CAMERA = "/dev/v4l/by-id/usb-HBVCAM_Camera_USB_Camera_HB2025090001-video-index0"
DEFAULT_OUT_ROOT = Path("/home/cat/ring_photos")


def find_camera(preferred: str | None) -> str:
    if preferred and Path(preferred).exists():
        return preferred
    by_id = sorted(glob.glob("/dev/v4l/by-id/*video-index0"))
    if by_id:
        return by_id[0]
    for dev in sorted(glob.glob("/dev/video*")):
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if cap.isOpened():
            ret, _ = cap.read()
            cap.release()
            if ret:
                return dev
        else:
            cap.release()
    return preferred or "/dev/video0"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=DEFAULT_CAMERA, help="摄像头路径")
    parser.add_argument("--out-dir", type=Path, default=None, help="保存目录（默认 ~/ring_photos/时间戳）")
    parser.add_argument("--interval", type=float, default=0.5, help="自动拍照间隔秒数（默认 0.5s）")
    parser.add_argument("--auto-start", action="store_true", help="启动后立即开始自动连拍")
    parser.add_argument("--quality", type=int, default=95, help="JPEG 质量 1..100（默认 95）")
    args = parser.parse_args()

    save_dir = args.out_dir or (DEFAULT_OUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S"))
    save_dir.mkdir(parents=True, exist_ok=True)

    dev = find_camera(args.device)
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print(f"ERROR: 无法打开摄像头 {dev}", file=sys.stderr, flush=True)
        return 1

    win = "Auto Photo Capture (Space:Auto S:Shot +/-:Interval Q:Quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 540)

    auto_on = bool(args.auto_start)
    interval_s = max(0.2, min(3.0, float(args.interval)))
    saved_count = len(list(save_dir.glob("*.jpg")))
    last_shot_t = 0.0
    flash_until = 0.0

    print(f"AutoCapture started | cam={dev} | save_dir={save_dir} | interval={interval_s:.1f}s", flush=True)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue

            now = time.monotonic()
            take_shot = False
            if auto_on and (now - last_shot_t) >= interval_s:
                take_shot = True

            vis = frame.copy()
            h, w = vis.shape[:2]

            if take_shot:
                saved_count += 1
                out_path = save_dir / f"{saved_count:04d}.jpg"
                cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(args.quality)])
                last_shot_t = now
                flash_until = now + 0.14
                print(f"SAVED {saved_count:04d}: {out_path}", flush=True)

            # 拍照瞬间绿色边框闪一下，直观确认已存图（仅显示，不写入原图）
            if now < flash_until:
                cv2.rectangle(vis, (4, 4), (w - 5, h - 5), (0, 255, 80), 8)

            # 中心参考十字
            cx, cy = w // 2, h // 2
            cv2.line(vis, (cx - 24, cy), (cx + 24, cy), (0, 235, 80), 1, cv2.LINE_AA)
            cv2.line(vis, (cx, cy - 24), (cx, cy + 24), (0, 235, 80), 1, cv2.LINE_AA)

            state_txt = "AUTO: ON (RECORDING)" if auto_on else "AUTO: PAUSED (Press Space)"
            state_col = (0, 255, 100) if auto_on else (0, 210, 255)
            hud1 = f"{state_txt}   Saved: {saved_count}   Interval: {interval_s:.1f}s"
            hud2 = f"Dir: {save_dir}   [Space:Auto  S:Shot  +/-:Speed  Q:Quit]"

            cv2.rectangle(vis, (0, 0), (w, 66), (18, 18, 18), -1)
            cv2.putText(vis, hud1, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, state_col, 2, cv2.LINE_AA)
            cv2.putText(vis, hud2, (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (220, 220, 220), 1, cv2.LINE_AA)

            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            elif key == ord(" "):
                auto_on = not auto_on
                last_shot_t = 0.0
            elif key in (ord("s"), ord("S")):
                saved_count += 1
                out_path = save_dir / f"{saved_count:04d}.jpg"
                cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(args.quality)])
                last_shot_t = now
                flash_until = now + 0.14
                print(f"SAVED {saved_count:04d} (manual): {out_path}", flush=True)
            elif key in (ord("+"), ord("="), ord("]")):
                interval_s = max(0.2, round(interval_s - 0.1, 1))
            elif key in (ord("-"), ord("_"), ord("[")):
                interval_s = min(3.0, round(interval_s + 0.1, 1))

            try:
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"Done. Total saved: {saved_count} -> {save_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
