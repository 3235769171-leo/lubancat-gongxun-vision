"""验证后台预览传输，不使用显示器、摄像头或真实串口。"""

import base64
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scanner


class PreviewPublisherTests(unittest.TestCase):
    def test_waits_for_viewer_and_retains_last_result(self):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        code = scanner.Code("QRCODE", "中文-123".encode(), ((1, 2), (3, 4)))
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            publisher = scanner.PreviewPublisher(cv2, directory)
            with patch.object(cv2, "imencode", wraps=cv2.imencode) as encode:
                publisher.publish(frame, [code], 1)
                encode.assert_not_called()
                self.assertFalse((directory / "preview.json").exists())
                (directory / "preview.request").touch()
                publisher.publish(frame, [], 1)
                encode.assert_called_once()
            snapshot = json.loads((directory / "preview.json").read_text())
            decoded = cv2.imdecode(np.frombuffer(base64.b64decode(snapshot["jpeg"]), np.uint8),
                                   cv2.IMREAD_COLOR)
            self.assertEqual(decoded.shape, frame.shape)
            self.assertEqual(snapshot["codes"], [])
            self.assertEqual(base64.b64decode(snapshot["latest_codes"][0]["raw"]), code.raw)
            self.assertEqual(snapshot["latest_codes"][0]["points"], [[1, 2], [3, 4]])
            self.assertEqual(snapshot["count"], 1)
            self.assertTrue(snapshot["scanned_at"])
            self.assertFalse((directory / ".preview.json.tmp").exists())

    def test_expired_viewer_lease_skips_jpeg_work(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            request = directory / "preview.request"
            request.touch()
            publisher = scanner.PreviewPublisher(cv2, directory)
            with patch.object(scanner.time, "time", return_value=request.stat().st_mtime + 6), \
                    patch.object(cv2, "imencode") as encode:
                publisher.publish(np.zeros((8, 8, 3), np.uint8), [], 0)
            encode.assert_not_called()

    def test_preview_write_failure_keeps_previous_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "preview.request").touch()
            snapshot = directory / "preview.json"
            snapshot.write_text("previous snapshot")
            publisher = scanner.PreviewPublisher(cv2, directory)
            with patch.object(Path, "write_text", side_effect=PermissionError("read-only")), \
                    contextlib.redirect_stderr(io.StringIO()) as stderr:
                publisher.publish(np.zeros((8, 8, 3), np.uint8), [], 0)
            self.assertEqual(snapshot.read_text(), "previous snapshot")
            self.assertIn("read-only", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
