#!/usr/bin/env python3
"""标定夹爪正下方唯一的物料抓取框 DOWN。

    python3 code/物料抓取区域标定.py

在矫正后的画面上拖动一次即可新建或替换下框。拖动时画面冻结。
S 保存，U 撤销，R 清空重画，Q 或 Esc 退出。
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import cv2
import numpy as np

from camera_controls import apply_camera_controls
from material_pickup_detector import draw_down_region
from material_pickup_detector import build_default_material_pickup_config
from material_pickup_detector import load_material_pickup_config
from material_pickup_detector import MaterialPickupError
from material_pickup_detector import save_material_pickup_config


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CALIBRATION = SCRIPT_DIR / "config" / "realtek_rgb_camera.yaml"
DEFAULT_CONFIG = SCRIPT_DIR / "config" / "material_pickup_detector.json"


class MaterialSlotCalibrationError(RuntimeError):
    """摄像头、内参或交互标定失败。"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="框选夹爪正下方的物料抓取区 DOWN"
    )
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def _read_matrix(storage: cv2.FileStorage, name: str):
    matrix = storage.getNode(name).mat()
    if matrix is None or matrix.size == 0:
        raise MaterialSlotCalibrationError(f"标定文件缺少矩阵：{name}")
    return matrix


def load_camera_calibration(path: Path):
    resolved = path.expanduser().resolve()
    storage = cv2.FileStorage(str(resolved), cv2.FILE_STORAGE_READ)
    if not storage.isOpened():
        raise MaterialSlotCalibrationError(f"无法打开摄像头标定文件：{resolved}")
    try:
        width = int(storage.getNode("image_width").real())
        height = int(storage.getNode("image_height").real())
        camera_matrix = _read_matrix(storage, "camera_matrix")
        distortion = _read_matrix(storage, "distortion_coefficients")
        new_camera_matrix = _read_matrix(storage, "new_camera_matrix")
    finally:
        storage.release()
    if (width, height) != (1280, 720):
        raise MaterialSlotCalibrationError(
            f"高位区域标定要求1280x720内参，当前为{width}x{height}"
        )
    return (width, height), camera_matrix, distortion, new_camera_matrix


def open_camera(device: str, fps: float):
    camera = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not camera.isOpened():
        camera.release()
        raise MaterialSlotCalibrationError(f"无法打开摄像头：{device}")
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    camera.set(cv2.CAP_PROP_FPS, float(fps))
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 4)
    for _ in range(10):
        ok, frame = camera.read()
        if ok and frame is not None:
            if frame.shape[:2] != (720, 1280):
                camera.release()
                raise MaterialSlotCalibrationError(
                    f"摄像头实际输出{frame.shape[1]}x{frame.shape[0]}，"
                    "需要1280x720"
                )
            if apply_camera_controls(device):
                for _ in range(5):
                    camera.read()
            return camera
    camera.release()
    raise MaterialSlotCalibrationError(f"摄像头已打开但无法读取画面：{device}")


class RegionSelector:
    """保存拖框状态，并保证一次拖动始终使用同一张冻结帧。"""

    def __init__(self, document: dict):
        self.document = copy.deepcopy(document)
        self.rectangle = copy.deepcopy(document["regions"]["down"])
        self.history = []
        self.latest_frame = None
        self.frozen_frame = None
        self.drag_start = None
        self.drag_end = None
        self.message = "Drag to replace DOWN" if self.rectangle else "Drag to select DOWN"

    @property
    def complete(self) -> bool:
        return self.rectangle is not None and self.drag_start is None

    @staticmethod
    def _rectangle(first, second):
        x1, y1 = first
        x2, y2 = second
        left, top = min(x1, x2), min(y1, y2)
        return {
            "x": int(left), "y": int(top),
            "width": int(abs(x2 - x1)), "height": int(abs(y2 - y1)),
        }

    def mouse_callback(self, event, x_value, y_value, _flags, _parameter):
        point = (
            max(0, min(1279, int(x_value))),
            max(0, min(719, int(y_value))),
        )
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = point
            self.drag_end = point
            if self.latest_frame is not None:
                self.frozen_frame = self.latest_frame.copy()
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start is not None:
            self.drag_end = point
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
            self.drag_end = point
            rectangle = self._rectangle(self.drag_start, self.drag_end)
            margin = self.document["detection"]["slot_interior_margin_px"]
            if min(rectangle["width"], rectangle["height"]) > 2 * float(margin):
                self.history.append(self.rectangle)
                self.rectangle = rectangle
                self.message = "DOWN selected - press S to save"
            else:
                self.message = "Selection too small - drag again"
            self._cancel_drag()

    def _cancel_drag(self):
        self.drag_start = None
        self.drag_end = None
        self.frozen_frame = None

    def undo(self):
        if self.drag_start is None:
            self.rectangle = self.history.pop() if self.history else None
        self._cancel_drag()
        self.message = "Previous DOWN restored" if self.rectangle else "Drag to select DOWN"

    def reset(self):
        self._cancel_drag()
        self.rectangle = None
        self.history.clear()
        self.message = "Drag to select DOWN"

    def save(self, path: Path):
        if not self.complete:
            self.message = "Select DOWN before saving"
            return False
        document = copy.deepcopy(self.document)
        document["calibrated"] = True
        document["regions"] = {"down": copy.deepcopy(self.rectangle)}
        try:
            save_material_pickup_config(path, document)
        except MaterialPickupError as error:
            self.message = f"Save failed: {error}"
            return False
        self.document = document
        self.message = "DOWN saved - drag to replace or press Q to quit"
        return True

    def draw(self, live_frame: np.ndarray) -> np.ndarray:
        self.latest_frame = live_frame
        base = (
            self.frozen_frame.copy()
            if self.frozen_frame is not None else live_frame.copy()
        )
        rectangle = self.rectangle
        if self.drag_start is not None:
            rectangle = self._rectangle(self.drag_start, self.drag_end)
        if rectangle is not None:
            draw_down_region(base, rectangle)

        cv2.rectangle(base, (8, 8), (1270, 86), (0, 0, 0), -1)
        cv2.putText(
            base,
            "DOWN | Drag=select/replace   U=undo   R=reset   S=save   Q=quit",
            (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.67,
            (255, 255, 255), 2, cv2.LINE_AA,
        )
        cv2.putText(
            base, self.message[:100], (18, 70),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1,
            cv2.LINE_AA,
        )
        return base


def run(args: argparse.Namespace) -> None:
    try:
        document = load_material_pickup_config(args.config)
    except MaterialPickupError:
        document = build_default_material_pickup_config()
    size, camera_matrix, distortion, new_camera_matrix = (
        load_camera_calibration(args.calibration)
    )
    map1, map2 = cv2.initUndistortRectifyMap(
        camera_matrix, distortion, None, new_camera_matrix,
        size, cv2.CV_16SC2,
    )
    camera = open_camera(args.device, args.fps)
    selector = RegionSelector(document)
    window_name = "Material Pickup Region Calibrator"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)
    cv2.setMouseCallback(window_name, selector.mouse_callback)
    print("拖动鼠标框选夹爪正下方的物料，S 保存，U 撤销，R 重画，Q 退出。")
    try:
        while True:
            if selector.frozen_frame is None:
                ok, raw = camera.read()
                if not ok or raw is None:
                    raise MaterialSlotCalibrationError("标定过程中摄像头读取失败")
                corrected = cv2.remap(raw, map1, map2, cv2.INTER_LINEAR)
            else:
                corrected = selector.frozen_frame
            cv2.imshow(window_name, selector.draw(corrected))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("u"), ord("U")):
                selector.undo()
            elif key in (ord("r"), ord("R")):
                selector.reset()
            elif key in (ord("s"), ord("S")):
                if selector.save(args.config):
                    print(f"已保存下框 {selector.rectangle} 到 {args.config}")
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> int:
    args = parse_args()
    try:
        run(args)
    except (MaterialSlotCalibrationError, MaterialPickupError, cv2.error) as error:
        print(f"错误：{error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
