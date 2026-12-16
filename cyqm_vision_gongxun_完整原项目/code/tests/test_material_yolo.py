"""物料 YOLO11n RKNN 解码、颜色协议映射与主程序接线回归测试（无 NPU 依赖）。"""
import sys
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from material_pickup_detector import MaterialPickupDetector, build_default_material_pickup_config
from material_yolo import (
    INPUT_SIZE,
    MaterialYoloDetection,
    MaterialYoloError,
    YOLO_TO_SERIAL_COLOR_ID,
    decode_material_outputs,
    detections_in_box,
    detections_to_material_regions,
    draw_material_yolo_detections,
    letterbox_bgr,
    pick_closest_detection,
)
from 颜色标定 import build_default_color_config


DOWN = dict(x=460, y=180, width=360, height=360)


def blank():
    return np.full((720, 1280, 3), 225, np.uint8)


class MaterialYoloTests(unittest.TestCase):
    def test_serial_color_mapping_matches_six_color_protocol(self):
        self.assertEqual(YOLO_TO_SERIAL_COLOR_ID, {0: 1, 1: 2, 2: 3, 3: 5})

    def test_letterbox_and_decode_box_center_and_nms(self):
        frame = blank()
        tensor, gain, pad = letterbox_bgr(frame, INPUT_SIZE)
        self.assertEqual(tensor.shape, (1, 320, 512, 3))
        self.assertEqual(tensor.dtype, np.uint8)

        out = np.zeros((1, 8, 3360), dtype=np.float32)
        # Put two overlapping black (class_id=3 -> color_id=5) predictions at (640, 360)
        cx_l = 640 * gain + pad[0]
        cy_l = 360 * gain + pad[1]
        out[:4, 10] = [cx_l, cy_l, 52.0, 52.0]
        out[4 + 3, 10] = 0.91
        out[:4, 11] = [cx_l + 1.0, cy_l + 1.0, 52.0, 52.0]
        out[4 + 3, 11] = 0.72
        # Put one red (class_id=0 -> color_id=1) far left
        out[:4, 50] = [200 * gain + pad[0], 300 * gain + pad[1], 48.0, 48.0]
        out[4 + 0, 50] = 0.85

        dets = decode_material_outputs(out, frame.shape, gain, pad, 0.35, 0.45, INPUT_SIZE)
        self.assertEqual(len(dets), 2)
        self.assertEqual(dets[0].name, "black")
        self.assertEqual(dets[0].color_id, 5)
        self.assertAlmostEqual(dets[0].center_x_px, 640.0, delta=0.5)
        self.assertAlmostEqual(dets[0].center_y_px, 360.0, delta=0.5)
        self.assertEqual(dets[1].name, "red")
        self.assertEqual(dets[1].color_id, 1)

    def test_decode_rejects_unexpected_output_shape(self):
        with self.assertRaises(MaterialYoloError):
            decode_material_outputs(np.zeros((1, 7, 3360), np.float32), (720, 1280, 3), 0.4, (0, 16))

    def test_down_box_filtering_and_ambiguity_guard(self):
        inside_black = MaterialYoloDetection(3, 5, "black", 0.95, 580, 300, 700, 420, 640, 360, 60)
        outside_blue = MaterialYoloDetection(2, 3, "blue", 0.90, 100, 300, 220, 420, 160, 360, 60)
        inside_yellow = MaterialYoloDetection(1, 2, "yellow", 0.88, 500, 240, 620, 360, 560, 300, 60)

        cfg = build_default_material_pickup_config()
        cfg.update(calibrated=True, regions={"down": DOWN})
        cfg["motion"]["require_motion_before_ready"] = False
        detector = MaterialPickupDetector(cfg, build_default_color_config())

        # Outside blue must be ignored so single inside black becomes READY with slot color 5
        down_dets = detections_in_box([inside_black, outside_blue], DOWN)
        self.assertEqual(len(down_dets), 1)
        regions = detections_to_material_regions(down_dets)
        res = None
        for i in range(6):
            res = detector.detect(blank(), timestamp=1.0 + i / 30.0, regions_override=regions)
        self.assertTrue(res.ready)
        self.assertEqual(res.slot_colors, (0, 0, 5))

        # Two blocks inside DOWN must return AMBIGUOUS
        amb = detector.detect(
            blank(), timestamp=2.0,
            regions_override=detections_to_material_regions([inside_black, inside_yellow], DOWN),
        )
        self.assertEqual(amb.state, "AMBIGUOUS")
        self.assertFalse(amb.ready)

    def test_main_process_material_pickup_uses_yolo_without_hsv_or_circle_fit(self):
        import main

        cfg = build_default_material_pickup_config()
        cfg.update(calibrated=True, regions={"down": DOWN})
        cfg["motion"]["require_motion_before_ready"] = False
        pickup_det = MaterialPickupDetector(cfg, build_default_color_config())
        black_det = MaterialYoloDetection(3, 5, "black", 0.94, 580, 300, 700, 420, 640, 360, 60)
        yolo = Mock()
        yolo.detect.return_value = ([black_det], 24.5)
        serial = Mock()
        serial.send_material_slots.return_value = True

        with patch.multiple(
            main,
            material_pickup_detector=pickup_det,
            material_yolo_detector=yolo,
            serial_link=serial,
            material_cycle_pending=True,
            material_reported=False,
            last_material_yolo_ms=0.0,
        ), patch.object(main, "find_material_center", side_effect=AssertionError("should not call circle fit")), \
                patch.object(pickup_det, "_find_regions", side_effect=AssertionError("should not call HSV")):
            frame = blank()
            for i in range(6):
                main.process_material_pickup(frame.copy(), 10.0 + i / 30.0)
            serial.send_material_slots.assert_called_once_with(0, 0, 5)
            self.assertTrue(main.material_reported)
            self.assertFalse(main.material_cycle_pending)
            self.assertAlmostEqual(main.last_material_yolo_ms, 24.5)
            draw_material_yolo_detections(frame, [black_det], highlight=black_det)
            self.assertIs(pick_closest_detection([black_det], 640, 360), black_det)


if __name__ == "__main__":
    unittest.main()
