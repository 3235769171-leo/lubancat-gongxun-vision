#!/usr/bin/env python3
"""离线与协议回归测试：验证 LAB 色度门控、跨颜色去重、One-Euro 测速、外推门控与双摄协同。"""

from __future__ import annotations

import copy
import io
from pathlib import Path
import random
import sys
import time
import unittest

import cv2
import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from material_pickup_detector import (
    MaterialPickupDetector,
    load_material_pickup_config,
)
from turntable_serial import TurntableSerialLink
from vision_io import (
    LatestFrameGrabber,
    find_secondary_usb_camera,
    normalise_qr_task_text,
)
from 颜色标定 import (
    build_default_color_config,
    estimate_hsv_bounds,
    load_color_config,
)


def _hsv_pixel_to_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
    patch = np.uint8([[[h, s, v]]])
    bgr = cv2.cvtColor(patch, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


class MaterialUpgradeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pickup_cfg = load_material_pickup_config(
            CODE_DIR / "config" / "material_pickup_detector.json"
        )
        self.user_color_cfg = load_color_config(
            CODE_DIR / "config" / "material_color_thresholds.json"
        )
        self.default_color_cfg = build_default_color_config()

    def _slot_center(self, slot_name: str) -> tuple[int, int]:
        rect = self.pickup_cfg["regions"][slot_name]
        return (
            rect["x"] + rect["width"] // 2,
            rect["y"] + rect["height"] // 2,
        )

    def test_lab_guard_rejects_bright_turntable_and_separates_blue_light_blue_black(self):
        # 在正常黑色 V_HIGH<=120 且 blue/light_blue H=99..104 重叠的配置下：
        cfg_colors = copy.deepcopy(self.user_color_cfg)
        for item in cfg_colors["colors"]:
            if item["color_id"] == 5:
                item["ranges"] = [{"lower": [0, 0, 0], "upper": [179, 130, 110]}]
        detector = MaterialPickupDetector(self.pickup_cfg, cfg_colors)

        # 1. 亮灰色转盘底面不应被误判成黑色或黄色物块
        blank = np.full((720, 1280, 3), (165, 165, 165), dtype=np.uint8)
        res_blank = detector.detect(blank, timestamp=1.0)
        self.assertFalse(res_blank.detected, res_blank.detail)
        self.assertEqual(res_blank.material_count, 0)

        # 2. 在左/右/下分别画深蓝(3)、浅蓝(6)、纯黑(5)，其中深蓝特意取重叠色相 H=102?
        #    深蓝取 H=108,S=210,V=180；浅蓝取 H=98,S=190,V=210；黑取 BGR=(35,35,35)
        frame = np.full((720, 1280, 3), (165, 165, 165), dtype=np.uint8)
        lx, ly = self._slot_center("left")
        rx, ry = self._slot_center("right")
        dx, dy = self._slot_center("down")
        cv2.circle(frame, (lx, ly), 32, _hsv_pixel_to_bgr(109, 210, 185), -1)
        cv2.circle(frame, (rx, ry), 32, _hsv_pixel_to_bgr(98, 190, 210), -1)
        cv2.circle(frame, (dx, dy), 32, (35, 35, 35), -1)

        res = detector.detect(frame, timestamp=2.0)
        self.assertEqual(res.material_count, 3, res.regions)
        self.assertEqual(res.slot_colors, (3, 6, 5))

    def test_cross_color_overlap_never_produces_duplicate_boxes_on_one_block(self):
        # 故意构造 blue(3) 与 light_blue(6) 完全重叠的极端阈值，验证像素消歧 + NMS 保证单框
        overlap_color_cfg = copy.deepcopy(self.default_color_cfg)
        for item in overlap_color_cfg["colors"]:
            if item["color_id"] == 3:
                item["ranges"] = [{"lower": [96, 120, 90], "upper": [114, 255, 255]}]
            elif item["color_id"] == 6:
                item["ranges"] = [{"lower": [92, 120, 90], "upper": [106, 255, 255]}]

        detector = MaterialPickupDetector(self.pickup_cfg, overlap_color_cfg)
        frame = np.full((720, 1280, 3), (160, 160, 160), dtype=np.uint8)
        lx, ly = self._slot_center("left")
        # H=102 同时落在 [96..114] 与 [92..106] 中
        cv2.circle(frame, (lx, ly), 34, _hsv_pixel_to_bgr(102, 200, 200), -1)
        res = detector.detect(frame, timestamp=1.0)
        self.assertEqual(res.material_count, 1)

    def test_one_euro_suppresses_stationary_jitter_and_confirms_real_cycle(self):
        detector = MaterialPickupDetector(self.pickup_cfg, self.default_color_cfg)
        lx, ly = self._slot_center("left")
        rx, ry = self._slot_center("right")
        dx, dy = self._slot_center("down")
        rng = random.Random(42)

        def make_frame(ox: int = 0, oy: int = 0, jitter: int = 0) -> np.ndarray:
            img = np.full((720, 1280, 3), (165, 165, 165), dtype=np.uint8)
            jx = rng.randint(-jitter, jitter) if jitter else 0
            jy = rng.randint(-jitter, jitter) if jitter else 0
            cv2.circle(img, (lx + ox + jx, ly + oy + jy), 30, _hsv_pixel_to_bgr(0, 210, 200), -1)
            cv2.circle(img, (rx + ox - jx, ry + oy + jy), 30, _hsv_pixel_to_bgr(70, 200, 180), -1)
            cv2.circle(img, (dx + ox + jx, dy + oy - jy), 30, (30, 30, 30), -1)
            return img

        # 阶段1：静止但每帧 ±2px 随机抖动（旧算法会飙到 60~85 px/s 误触发 MOVING）
        t = 10.0
        for _ in range(18):
            r = detector.detect(make_frame(jitter=2), timestamp=t)
            self.assertFalse(r.motion_confirmed, f"静止抖动误触发转动: speed={r.max_speed_px_s}")
            self.assertFalse(r.ready)
            t += 1.0 / 30.0

        # 阶段2：真实转动（每帧移动 8px ≈ 240 px/s）
        offset = 0
        for _ in range(4):
            offset += 8
            r = detector.detect(make_frame(ox=offset), timestamp=t)
            t += 1.0 / 30.0
        self.assertTrue(r.motion_confirmed)
        self.assertEqual(r.state, "MOVING")

        # 阶段3：回到工位停稳（仍带 ±1px 真实轮廓噪声），应顺利收敛到 READY
        ready_seen = False
        for _ in range(12):
            r = detector.detect(make_frame(ox=0, jitter=1), timestamp=t)
            t += 1.0 / 30.0
            if r.ready:
                ready_seen = True
                break
        self.assertTrue(ready_seen, f"停稳后未达到 READY: last={r}")
        self.assertEqual(r.slot_colors, (1, 4, 5))

    def test_lookahead_blocks_premature_ready_when_drifting_out_of_slot(self):
        cfg = copy.deepcopy(self.pickup_cfg)
        cfg["motion"]["near_stop_speed_px_s"] = 35.0
        cfg["motion"]["moving_speed_px_s"] = 60.0
        cfg["motion"]["grab_lookahead_s"] = 0.20
        detector = MaterialPickupDetector(cfg, self.default_color_cfg)

        left_rect = cfg["regions"]["left"]
        # 靠近 left 右边界内部 6px（刚好满足 margin=5px），但向右以 32px/s 滑出（0.2s 外推 +6.4px 越界）
        border_x = left_rect["x"] + left_rect["width"] - 7
        cy = left_rect["y"] + left_rect["height"] // 2

        def frame_at(x_pos: float) -> np.ndarray:
            img = np.full((720, 1280, 3), (165, 165, 165), dtype=np.uint8)
            cv2.circle(img, (int(round(x_pos)), cy), 28, _hsv_pixel_to_bgr(0, 210, 200), -1)
            return img

        t = 1.0
        detector.detect(frame_at(border_x - 40), timestamp=t); t += 0.04
        detector.detect(frame_at(border_x - 32), timestamp=t); t += 0.04
        r_mov = detector.detect(frame_at(border_x - 24), timestamp=t); t += 0.04
        self.assertTrue(r_mov.motion_confirmed)

        # 以 30 px/s（每 0.05s 移动 +1.5px，小于 near_stop=35）逼近右边界至距边 6px 处
        cfg["motion"]["grab_lookahead_s"] = 0.30
        x = float(border_x - 18)
        for _ in range(13):
            r = detector.detect(frame_at(x), timestamp=t)
            x += 1.5
            t += 0.05
        self.assertFalse(r.ready, f"unexpected ready: speed={r.max_speed_px_s} detail={r.detail}")
        self.assertIn("外推将滑出", r.detail)

    def test_estimate_hsv_bounds_guards_against_glare_and_black_explosion(self):
        # 黑色样本混入少量高饱和反光噪点时，V_HIGH 不应爆到 255
        black_sample = np.vstack([
            np.tile([90, 30, 45], (200, 1)),
            np.tile([90, 190, 240], (5, 1)),
        ])
        b_bounds = estimate_hsv_bounds([black_sample], 5)
        self.assertLessEqual(b_bounds[5], 155)
        self.assertGreaterEqual(b_bounds[5], 50)

        # 黄色样本边缘混入少量灰白底色时，S_LOW 不应塌陷到 13
        yellow_sample = np.vstack([
            np.tile([26, 185, 220], (200, 1)),
            np.tile([30, 12, 200], (10, 1)),
        ])
        y_bounds = estimate_hsv_bounds([yellow_sample], 2)
        self.assertGreaterEqual(y_bounds[2], 40)


class VisionIoAndQrTests(unittest.TestCase):
    def test_latest_frame_grabber_skips_stale_frames_and_keeps_capture_timestamp(self):
        class FakeCamera:
            def __init__(self):
                self.idx = 0
                self.released = False

            def read(self):
                self.idx += 1
                if self.idx > 6:
                    time.sleep(0.05)
                else:
                    time.sleep(0.015)
                frame = np.full((10, 10, 3), self.idx, dtype=np.uint8)
                return True, frame

            def release(self):
                self.released = True

        fake = FakeCamera()
        grabber = LatestFrameGrabber(fake)
        try:
            # 模拟主循环卡顿 70ms，期间后台已采集多帧；read_latest 应直接返回最新帧
            time.sleep(0.07)
            call_time = time.monotonic()
            frame, captured_ts = grabber.read_latest(timeout_s=0.1)
            self.assertIsNotNone(frame)
            self.assertGreaterEqual(int(frame[0, 0, 0]), 3)
            self.assertLessEqual(captured_ts, call_time)
        finally:
            grabber.close()
        self.assertTrue(fake.released)

    def test_qr_normalisation_and_serial_frame_encoding(self):
        self.assertEqual(normalise_qr_task_text("123321123213"), "123+321+123+213")
        self.assertEqual(normalise_qr_task_text("123+321+123+213"), "123+321+123+213")

        class MemorySerial:
            is_open = True
            in_waiting = 0

            def __init__(self, **_kwargs):
                self.written = bytearray()

            def write(self, data: bytes) -> int:
                self.written.extend(data)
                return len(data)

            def close(self) -> None:
                self.is_open = False

        mem = MemorySerial()
        link = TurntableSerialLink(
            device="/dev/null", baudrate=115200, serial_factory=lambda **kw: mem
        )
        ok = link.send_qr_code("123+321+123+213")
        self.assertTrue(ok)
        self.assertEqual(bytes(mem.written), b"\xAA\x55123+321+123+213\x55\xAA")
        self.assertIsNotNone(link.last_task_code)
        self.assertEqual(link.last_task_code.text, "123+321+123+213")


if __name__ == "__main__":
    unittest.main()
