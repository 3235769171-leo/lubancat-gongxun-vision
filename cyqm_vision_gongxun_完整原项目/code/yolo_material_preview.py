#!/home/cat/ring_tools/recognition/.venv/bin/python
"""独立实时预览脚本：RK3588 NPU YOLO11n 物料识别 + 转盘赛场黑线检测（便携屏显示）。"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path
import sys
import time
import cv2

CODE_DIR = Path("/home/cat/Documents/Codex/2026-11-09/usb-mipi/outputs/cyqm_vision_gongxun_完整原项目/code")
sys.path.insert(0, str(CODE_DIR))

from material_yolo import (
    DEFAULT_CONFIDENCE,
    DEFAULT_IOU,
    DEFAULT_MATERIAL_YOLO_MODEL,
    MaterialYoloDetector,
    draw_material_yolo_detections,
    pick_closest_detection,
)
from material_center import MaterialCenter, draw_material_align_overlay
from turntable_border_line import TurntableBorderLineDetector


def find_camera(preferred: str | None) -> str:
    if preferred and Path(preferred).exists():
        return preferred
    by_id = sorted(glob.glob("/dev/v4l/by-id/*video-index0"))
    if by_id:
        return by_id[0]
    for dev in sorted(glob.glob("/dev/video*")):
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        ok = cap.isOpened()
        if ok:
            ret, _ = cap.read()
            cap.release()
            if ret:
                return dev
        else:
            cap.release()
    return preferred or "/dev/video0"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        default="/dev/v4l/by-id/usb-HBVCAM_Camera_USB_Camera_HB2025090001-video-index0",
    )
    parser.add_argument("--conf", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU)
    args = parser.parse_args()

    dev = find_camera(args.device)
    print(f"Opening camera: {dev}", flush=True)
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print(f"ERROR: cannot open camera {dev}", file=sys.stderr, flush=True)
        return 1

    detector = MaterialYoloDetector(
        model_path=DEFAULT_MATERIAL_YOLO_MODEL,
        confidence_threshold=args.conf,
        iou_threshold=args.iou,
    )
    line_det = TurntableBorderLineDetector()
    win = "YOLO Material + Border Line Preview (Q/Esc to quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 540)

    last_t = time.monotonic()
    fps = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue
            h, w = frame.shape[:2]
            line_res = line_det.detect(frame)
            dets, yolo_ms = detector.detect(frame)
            target = pick_closest_detection(dets, w / 2.0, h / 2.0)

            vis = frame.copy()
            draw_material_yolo_detections(vis, dets, highlight=target)
            top = (
                MaterialCenter(
                    target.center_x_px,
                    target.center_y_px,
                    target.radius_px,
                    target.center_x_px - w / 2.0,
                    target.center_y_px - h / 2.0,
                )
                if target is not None
                else None
            )
            draw_material_align_overlay(vis, top, line_res=line_res)

            now = time.monotonic()
            dt = max(1e-4, now - last_t)
            last_t = now
            fps = (1.0 / dt) if fps <= 0 else (fps * 0.85 + 0.15 / dt)

            hud = f"YOLO Material | Count:{len(dets)} | NPU:{yolo_ms:.1f}ms | FPS:{fps:.1f} | Cam:{Path(dev).name} | [Q/Esc: Quit]"
            cv2.rectangle(vis, (0, 0), (w, 42), (18, 18, 18), -1)
            cv2.putText(vis, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            try:
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
