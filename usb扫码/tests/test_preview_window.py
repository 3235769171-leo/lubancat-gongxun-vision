"""仅模拟图形窗口验证预览，不打开摄像头、串口或真实 GUI。"""

import base64
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import preview_window
from scanner import Code


class PreviewWindowTests(unittest.TestCase):
    def test_decodes_coherent_image_and_unicode_metadata(self):
        raw = "中文二维码\n第二行".encode()
        code = {"kind": "QRCODE", "raw": base64.b64encode(raw).decode(),
                "points": [[1, 2], [3, 4]]}
        snapshot = {"jpeg": base64.b64encode(b"JPEG bytes").decode(),
                    "codes": [code], "latest_codes": [code],
                    "scanned_at": "12:34:56", "count": 7}
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        renderer = Mock()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "preview.json"
            path.write_text(json.dumps(snapshot), encoding="utf-8")
            with patch.object(preview_window.cv2, "imdecode", return_value=frame) as decode:
                image = preview_window.load_preview(path, renderer)
        np.testing.assert_array_equal(decode.call_args.args[0],
                                      np.frombuffer(b"JPEG bytes", dtype=np.uint8))
        expected = [Code("QRCODE", raw, ((1, 2), (3, 4)))]
        self.assertEqual(renderer.latest, expected)
        self.assertEqual(renderer.scanned_at, "12:34:56")
        renderer.render.assert_called_once_with(frame, expected, 7)
        self.assertIs(image, renderer.render.return_value)

    def test_lease_freshness_changed_snapshots_and_cleanup(self):
        gui = Mock()
        gui.error = RuntimeError
        gui.getWindowProperty.return_value = 1
        renderer = Mock()
        image = np.ones((8, 8, 3), dtype=np.uint8)
        events = []
        gui.namedWindow.side_effect = lambda *_: events.append("window")
        original_touch = Path.touch
        with tempfile.TemporaryDirectory() as temp:
            snapshot = Path(temp) / "preview.json"
            request = Path(temp) / "preview.request"
            snapshot.write_text("producer snapshot", encoding="utf-8")
            os.utime(snapshot, (99, 99))
            polls = 0

            def poll(_):
                nonlocal polls
                polls += 1
                if polls == 1:
                    os.utime(snapshot, (100.5, 100.5))
                return ord("q") if polls == 4 else -1

            gui.waitKey.side_effect = poll
            with patch.object(preview_window, "cv2", gui), \
                    patch.object(preview_window, "Preview",
                                 side_effect=lambda _: events.append("renderer") or renderer), \
                    patch.object(preview_window.time, "time", side_effect=[100, 101, 101, 107]), \
                    patch.object(preview_window.time, "monotonic", side_effect=[0, 0, 1.2, 1.4, 2.5]), \
                    patch.object(preview_window, "load_preview", return_value=image) as load, \
                    patch.object(Path, "touch", autospec=True, side_effect=original_touch) as touch:
                preview_window.show_preview(snapshot, request, fullscreen=True)

            self.assertFalse(request.exists())
            self.assertEqual(snapshot.read_text(), "producer snapshot")
            self.assertEqual(touch.call_args_list, [call(request)] * 3)
            load.assert_called_once_with(snapshot, renderer)
        self.assertEqual(events, ["window", "renderer"])
        shown = [entry.args[1] for entry in gui.imshow.call_args_list]
        self.assertIs(shown[1], image)
        self.assertIs(shown[2], image)
        self.assertIs(shown[0], shown[3])
        self.assertIsNot(shown[0], image)
        gui.setWindowProperty.assert_called_once_with(
            preview_window.WINDOW, gui.WND_PROP_FULLSCREEN, gui.WINDOW_FULLSCREEN)
        gui.destroyAllWindows.assert_called_once_with()

    def test_missing_display_reports_friendly_error_without_gui(self):
        stderr = io.StringIO()
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(preview_window.cv2, "namedWindow") as window, \
                contextlib.redirect_stderr(stderr):
            self.assertEqual(preview_window.main([]), 1)
        window.assert_not_called()
        self.assertIn("未检测到图形桌面 DISPLAY", stderr.getvalue())

    def test_unwritable_runtime_directory_reports_error_without_gui(self):
        stderr = io.StringIO()
        with patch.dict(os.environ, {"DISPLAY": ":0"}), \
                patch.object(Path, "mkdir", side_effect=PermissionError("Permission denied")), \
                patch.object(preview_window.cv2, "namedWindow") as window, \
                contextlib.redirect_stderr(stderr):
            self.assertEqual(preview_window.main([]), 1)
        window.assert_not_called()
        self.assertIn("运行目录权限", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
