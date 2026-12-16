#!/usr/bin/env python3
"""离线与协议回归测试：验证 LAB 色度门控、跨颜色去重、One-Euro 测速、外推门控与双摄协同。"""

from __future__ import annotations

import copy
import json
import tempfile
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
    build_default_material_pickup_config,
    draw_material_pickup_detection,
    MaterialPickupError,
    save_material_pickup_config,
    MaterialPickupDetector,
    load_material_pickup_config,
)
from 物料抓取区域标定 import RegionSelector
from turntable_serial import TurntableSerialLink
from vision_io import (
    LatestFrameGrabber,
    find_secondary_usb_camera,
    normalise_qr_task_text,
)
from 颜色标定 import (
    build_default_color_config,
    estimate_hsv_bounds,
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
        self.pickup_cfg["calibrated"] = True
        # 固定测试坐标，不依赖操作者日后拖动的实际标定框。
        self.pickup_cfg["regions"]["down"] = dict(x=579, y=269, width=319, height=246)
        self.default_color_cfg = build_default_color_config()

    def _down_center(self) -> tuple[int, int]:
        rect = self.pickup_cfg["regions"]["down"]
        return (
            rect["x"] + rect["width"] // 2,
            rect["y"] + rect["height"] // 2,
        )

    def test_loading_old_calibration_preserves_only_down(self):
        old = copy.deepcopy(self.pickup_cfg)
        old["format_version"] = 1
        old["detection"]["maximum_material_count"] = 3
        old["regions"].update(
            workspace=dict(x=251, y=62, width=1007, height=469),
            left=dict(x=325, y=79, width=249, height=153),
            right=dict(x=893, y=75, width=265, height=168),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.json"
            path.write_text(json.dumps(old), encoding="utf-8")
            cfg = load_material_pickup_config(path)
            save_material_pickup_config(path, cfg)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["regions"], {"down": dict(x=579,y=269,width=319,height=246)})
            self.assertEqual(saved["detection"]["maximum_material_count"], 1)

    def test_single_drag_save_redraw_and_undo(self):
        selector = RegionSelector(build_default_material_pickup_config())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "down.json"
            self.assertFalse(selector.save(path))
            selector.mouse_callback(cv2.EVENT_LBUTTONDOWN, 880, 510, 0, None)
            selector.mouse_callback(cv2.EVENT_LBUTTONUP, 580, 260, 0, None)
            self.assertTrue(selector.save(path), selector.message)
            first = load_material_pickup_config(path)
            self.assertEqual(first["regions"], {"down": dict(x=580, y=260, width=300, height=250)})
            selector = RegionSelector(first)
            selector.mouse_callback(cv2.EVENT_LBUTTONDOWN, 500, 200, 0, None)
            selector.mouse_callback(cv2.EVENT_LBUTTONUP, 800, 420, 0, None)
            self.assertTrue(selector.save(path))
            self.assertEqual(load_material_pickup_config(path)["regions"],
                             {"down": dict(x=500, y=200, width=300, height=220)})
            selector.undo()
            self.assertTrue(selector.save(path))
            self.assertEqual(load_material_pickup_config(path)["regions"], first["regions"])
            selector.reset()
            self.assertFalse(selector.save(path))
            self.assertEqual(load_material_pickup_config(path)["regions"], first["regions"])

    def test_missing_or_invalid_down_never_enables_pickup(self):
        cfg = build_default_material_pickup_config()
        res = MaterialPickupDetector(cfg, self.default_color_cfg).detect(np.full((720,1280,3), 165, np.uint8))
        self.assertEqual(res.state, "UNCALIBRATED")
        self.assertFalse(res.ready)
        for invalid in [None, dict(x=1200, y=330, width=100, height=70),
                        dict(x=500, y=250, width=8, height=100)]:
            cfg = copy.deepcopy(self.pickup_cfg)
            cfg["regions"]["down"] = invalid
            with self.assertRaises(MaterialPickupError):
                MaterialPickupDetector(cfg, self.default_color_cfg)

    def test_only_down_is_visible_in_calibrator_and_detector(self):
        frame = np.full((720,1280,3), 165, np.uint8)
        detector = MaterialPickupDetector(self.pickup_cfg, self.default_color_cfg)
        for view in (RegionSelector(self.pickup_cfg).draw(frame),
                     draw_material_pickup_detection(frame.copy(), detector.detect(frame), self.pickup_cfg)):
            self.assertTrue(np.any(view[269:515, 579:898] != 165))
            # 状态栏以下，除 DOWN 及其线宽外不应出现其他标定框。
            view[265:520, 575:903] = 165
            self.assertFalse(np.any(view[110:] != 165))

    def test_motion_outside_down_does_not_arm_or_report(self):
        detector = MaterialPickupDetector(self.pickup_cfg, self.default_color_cfg)
        for i in range(20):
            frame = np.full((720,1280,3), 165, np.uint8)
            for x,y in [(380 + min(i,8)*10,150), (1000,160), (470,375)]:
                cv2.circle(frame, (x,y), 29, _hsv_pixel_to_bgr(0,210,200), -1)
            if i >= 9:
                cv2.circle(frame, self._down_center(), 31, _hsv_pixel_to_bgr(110,200,180), -1)
            result = detector.detect(frame, timestamp=10.0 + i/30)
            self.assertEqual(result.material_count, int(i >= 9))
            self.assertFalse(result.motion_confirmed)
            self.assertFalse(result.ready)

    def test_ambiguous_or_partly_visible_material_must_not_trigger(self):
        for targets in [((700,392), (814,392)), ((886,392),), ((595,392),), ((740,280),)]:
            detector = MaterialPickupDetector(self.pickup_cfg, self.default_color_cfg)
            for i in range(27):
                frame = np.full((720,1280,3), 165, np.uint8)
                centers = [(715 + i*9,392)] if i < 6 else targets
                for center in centers:
                    cv2.circle(frame, center, 31, _hsv_pixel_to_bgr(0,210,200), -1)
                result = detector.detect(frame, timestamp=10.0 + i/30)
                self.assertFalse(result.ready, targets)
            self.assertTrue(result.motion_confirmed)
            if len(targets) == 2:
                self.assertEqual(result.state, "AMBIGUOUS")

    def test_lab_guard_rejects_bright_turntable_and_separates_blue_light_blue_black(self):
        # 颜色样本采用固定测试阈值，不依赖现场重新采样后的 HSV 上限。
        cfg_colors = copy.deepcopy(self.default_color_cfg)
        for item in cfg_colors["colors"]:
            if item["color_id"] == 5:
                item["ranges"] = [{"lower": [0, 0, 0], "upper": [179, 130, 110]}]
        detector = MaterialPickupDetector(self.pickup_cfg, cfg_colors)

        # 1. 亮灰色转盘底面不应被误判成黑色或黄色物块
        blank = np.full((720, 1280, 3), (165, 165, 165), dtype=np.uint8)
        res_blank = detector.detect(blank, timestamp=1.0)
        self.assertFalse(res_blank.detected, res_blank.detail)
        self.assertEqual(res_blank.material_count, 0)

        for color_id, bgr in [(3, _hsv_pixel_to_bgr(109, 210, 185)),
                              (6, _hsv_pixel_to_bgr(98, 190, 210)),
                              (5, (35, 35, 35))]:
            frame = blank.copy()
            cv2.circle(frame, self._down_center(), 32, bgr, -1)
            res = detector.detect(frame, timestamp=2.0 + color_id)
            self.assertEqual(res.material_count, 1)
            self.assertEqual(res.slot_colors, (0, 0, color_id))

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
        lx, ly = self._down_center()
        # H=102 同时落在 [96..114] 与 [92..106] 中
        cv2.circle(frame, (lx, ly), 34, _hsv_pixel_to_bgr(102, 200, 200), -1)
        res = detector.detect(frame, timestamp=1.0)
        self.assertEqual(res.material_count, 1)

    def test_one_euro_suppresses_stationary_jitter_and_confirms_real_cycle(self):
        detector = MaterialPickupDetector(self.pickup_cfg, self.default_color_cfg)
        dx, dy = self._down_center()
        rng = random.Random(42)

        def make_frame(ox: int = 0, oy: int = 0, jitter: int = 0) -> np.ndarray:
            img = np.full((720, 1280, 3), (165, 165, 165), dtype=np.uint8)
            jx = rng.randint(-jitter, jitter) if jitter else 0
            jy = rng.randint(-jitter, jitter) if jitter else 0
            # 旧的左右框内即使有其它颜色也不能影响 DOWN 的停稳判定。
            cv2.circle(img, (420 + ox, 160), 30, _hsv_pixel_to_bgr(0, 210, 200), -1)
            cv2.circle(img, (1020, 160), 30, _hsv_pixel_to_bgr(70, 200, 180), -1)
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
        self.assertEqual(r.slot_colors, (0, 0, 5))
        self.assertEqual(TurntableSerialLink.encode_material_slots(*r.slot_colors),
                         bytes.fromhex("CC 02 00 00 05 DD"))

    def test_lookahead_blocks_premature_ready_when_drifting_out_of_slot(self):
        cfg = copy.deepcopy(self.pickup_cfg)
        cfg["motion"]["near_stop_speed_px_s"] = 35.0
        cfg["motion"]["moving_speed_px_s"] = 60.0
        cfg["motion"]["grab_lookahead_s"] = 0.20
        detector = MaterialPickupDetector(cfg, self.default_color_cfg)

        down = cfg["regions"]["down"]
        # 圆半径 28 px，接近右边界时中心仍在框内，外推轮廓会越界。
        border_x = down["x"] + down["width"] - 28 - 7
        cy = down["y"] + down["height"] // 2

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
        self.assertEqual(r.state, "POSITIONING")
        self.assertLessEqual(r.max_speed_px_s, 35.0)
        self.assertGreater(r.max_speed_px_s, 10.0)
        cfg["motion"]["grab_lookahead_s"] = 0.0
        for i in range(6):
            r = detector.detect(frame_at(x-1.5), timestamp=t + 0.05*i)
        self.assertTrue(r.ready, r.detail)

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
