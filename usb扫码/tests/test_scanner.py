"""离线验证解码及程序输出，不占用摄像头。"""

import contextlib
import csv
import io
import json
import os
import pty
import select
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scanner


def qr_image(text):
    modules = cv2.QRCodeEncoder_create().encode(text)
    modules = cv2.copyMakeBorder(modules, 4, 4, 4, 4,
                                 cv2.BORDER_CONSTANT, value=255)
    return cv2.resize(modules, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)


def ean13_image():
    """生成带校验位的标准 EAN-13 测试图（5901234123457）。"""
    digits = "5901234123457"
    left = ["0001101", "0011001", "0010011", "0111101", "0100011",
            "0110001", "0101111", "0111011", "0110111", "0001011"]
    right = ["".join("1" if bit == "0" else "0" for bit in item) for item in left]
    alternate = [item[::-1] for item in right]
    bits = "0" * 12 + "101"
    for digit, parity in zip(digits[1:7], "LGGLLG"):
        bits += (left if parity == "L" else alternate)[int(digit)]
    bits += "01010" + "".join(right[int(digit)] for digit in digits[7:])
    bits += "101" + "0" * 12
    image = np.full((180, len(bits) * 4), 255, dtype=np.uint8)
    for column, bit in enumerate(bits):
        if bit == "1":
            image[25:155, column * 4:(column + 1) * 4] = 0
    return image


class DecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decoder = scanner.Decoder()

    def test_qr_unicode_and_multiple_codes(self):
        first = qr_image("USB-SCAN-123")
        second = qr_image("扫码测试，中文")
        canvas = np.full((max(first.shape[0], second.shape[0]),
                          first.shape[1] + second.shape[1] + 40), 255, dtype=np.uint8)
        canvas[:first.shape[0], :first.shape[1]] = first
        canvas[:second.shape[0], first.shape[1] + 40:] = second
        codes = self.decoder.scan(cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR))
        self.assertEqual({scanner.decode_text(code.raw) for code in codes},
                         {"USB-SCAN-123", "扫码测试，中文"})
        self.assertTrue(all(code.kind == "QRCODE" and code.points for code in codes))

    def test_ean13(self):
        codes = self.decoder.scan(ean13_image())
        self.assertIn(("EAN13", b"5901234123457"),
                      [(code.kind, code.raw) for code in codes])

    def test_blank_image(self):
        self.assertEqual(self.decoder.scan(np.full((240, 320), 255, np.uint8)), [])


class OutputTests(unittest.TestCase):
    def test_dedup_csv_append_and_unicode(self):
        payload = '中文,"逗号"\n第二行'
        code = scanner.Code("QRCODE", payload.encode(), ())
        stdout = io.StringIO()
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "中文目录" / "results.csv"
            with contextlib.redirect_stdout(stdout):
                reporter = scanner.Reporter(output, 2.0, "/dev/video20")
                try:
                    self.assertEqual(reporter.report([code, code], now=0), 1)
                    self.assertEqual(reporter.report([code], now=1.99), 0)
                    self.assertEqual(reporter.report([code], now=2), 1)
                finally:
                    reporter.close()
                reporter = scanner.Reporter(output, 0, "image.png")
                try:
                    self.assertEqual(reporter.report([code, code], now=3), 2)
                finally:
                    reporter.close()
            with output.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(row["data"] == payload for row in rows))
            self.assertEqual(output.read_bytes().count(b"\xef\xbb\xbf"), 1)
        records = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(len(records), 4)
        self.assertEqual(records[0]["data"], payload)

    def test_image_command_end_to_end(self):
        with tempfile.TemporaryDirectory() as temp:
            image = Path(temp) / "测试.png"
            output = Path(temp) / "scan.csv"
            cv2.imwrite(str(image), qr_image("离线扫码成功"))
            result = subprocess.run(
                [sys.executable, str(ROOT / "scanner.py"), "--image", str(image),
                 "--output", str(output)], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["data"], "离线扫码成功")
            with output.open(encoding="utf-8-sig", newline="") as handle:
                self.assertEqual(list(csv.DictReader(handle))[0]["data"], "离线扫码成功")
            cv2.imwrite(str(image), np.full((240, 320), 255, np.uint8))
            blank = subprocess.run(
                [sys.executable, str(ROOT / "scanner.py"), "--image", str(image),
                 "--output", str(output)], capture_output=True, text=True, timeout=10)
            self.assertEqual(blank.returncode, 2, blank.stderr)
            self.assertEqual(blank.stdout, "")


class SerialTests(unittest.TestCase):
    def test_image_sends_framed_utf8_to_serial(self):
        master, slave = pty.openpty()
        try:
            with tempfile.TemporaryDirectory() as temp:
                image = Path(temp) / "qr.png"
                cv2.imwrite(str(image), qr_image("STM32-中文-123"))
                result = subprocess.run(
                    [sys.executable, str(ROOT / "scanner.py"), "--image", str(image),
                     "--serial", os.ttyname(slave), "--output", str(Path(temp) / "scan.csv")],
                    capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(select.select([master], [], [], 2)[0])
                self.assertEqual(os.read(master, 4096),
                                 b"\xaa\x55" + "STM32-中文-123".encode() + b"\x55\xaa")
        finally:
            os.close(slave)
            os.close(master)

    def test_image_sends_framed_json_with_unicode_and_newline(self):
        payload = "二维码第一行\n第二行-123"
        master, slave = pty.openpty()
        try:
            with tempfile.TemporaryDirectory() as temp:
                image = Path(temp) / "qr.png"
                cv2.imwrite(str(image), qr_image(payload))
                result = subprocess.run(
                    [sys.executable, str(ROOT / "scanner.py"), "--image", str(image),
                     "--serial", os.ttyname(slave), "--serial-format", "json",
                     "--output", str(Path(temp) / "scan.csv")],
                    capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(select.select([master], [], [], 2)[0])
                frame = os.read(master, 4096)
                self.assertTrue(frame.startswith(b"\xaa\x55"))
                self.assertTrue(frame.endswith(b"\x55\xaa"))
                record = json.loads(frame[2:-2].decode("utf-8"))
                self.assertEqual(record["data"], payload)
                self.assertEqual(record["type"], "QRCODE")
                self.assertEqual(record, json.loads(result.stdout))
                self.assertEqual(frame,
                                 b"\xaa\x55" + json.dumps(record, ensure_ascii=False).encode()
                                 + b"\x55\xaa")
        finally:
            os.close(slave)
            os.close(master)

    def test_text_frames_keep_empty_data_and_embedded_newlines(self):
        serial_output = io.BytesIO()
        payload = "中文\r\n第二行"
        codes = [scanner.Code("QRCODE", b"", ()),
                 scanner.Code("QRCODE", payload.encode(), ())]
        with tempfile.TemporaryDirectory() as temp, \
                contextlib.redirect_stdout(io.StringIO()):
            reporter = scanner.Reporter(Path(temp) / "scan.csv", 0, "image.png",
                                        serial_port=serial_output)
            try:
                self.assertEqual(reporter.report(codes), 2)
            finally:
                reporter.close()
        self.assertEqual(serial_output.getvalue(),
                         b"\xaa\x55\x55\xaa\xaa\x55" + payload.encode() + b"\x55\xaa")


class CameraSelectionTests(unittest.TestCase):
    def test_auto_skips_board_camera_metadata_and_denied_usb(self):
        cameras = [scanner.Camera("/dev/video0", "rkisp", False, True),
                   scanner.Camera("/dev/video20", "USB metadata", True, False),
                   scanner.Camera("/dev/video21", "USB denied", True, False, "permission denied"),
                   scanner.Camera("/dev/video22", "USB capture", True, True)]
        self.assertEqual(scanner.select_camera("auto", cameras), "/dev/video22")
        self.assertEqual(scanner.select_camera("0", cameras), "/dev/video0")
        self.assertEqual(scanner.select_camera("/dev/v4l/by-id/usb-test", cameras),
                         "/dev/v4l/by-id/usb-test")
        with self.assertRaisesRegex(RuntimeError, "USB"):
            scanner.select_camera("auto", cameras[:3])

    def test_auto_prefers_secondary_usb_over_hbvcam_when_dual_cameras_present(self):
        dual = [
            scanner.Camera("/dev/video20", "HBVCAM USB Camera", True, True),
            scanner.Camera("/dev/video22", "USB 2.0 QR Camera", True, True),
        ]
        self.assertEqual(scanner.select_camera("auto", dual), "/dev/video22")
        # 单摄像头时仍正常回退到唯一可用的 HBVCAM，保持向后兼容。
        self.assertEqual(scanner.select_camera("auto", dual[:1]), "/dev/video20")

    def test_no_usb_command_fails_clearly(self):
        stderr = io.StringIO()
        with patch.object(scanner, "list_cameras", return_value=[]), \
                contextlib.redirect_stderr(stderr):
            self.assertEqual(scanner.main(["--no-preview"]), 1)
        self.assertIn("未找到可用的 USB 摄像头", stderr.getvalue())

    def test_camera_released_after_first_scan(self):
        class Capture:
            released = False

            def isOpened(self):
                return True

            def set(self, *_):
                return True

            def get(self, *_):
                return 320

            def read(self):
                return True, cv2.cvtColor(qr_image("CAMERA-LOOP-OK"), cv2.COLOR_GRAY2BGR)

            def release(self):
                self.released = True

        capture = Capture()
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(scanner, "select_camera", return_value="/dev/video99"), \
                patch.object(scanner, "list_cameras", return_value=[]), \
                patch.object(scanner.os, "access", return_value=True), \
                patch.object(cv2, "VideoCapture", return_value=capture), \
                contextlib.redirect_stdout(io.StringIO()) as stdout, \
                contextlib.redirect_stderr(io.StringIO()):
            code = scanner.main(["--once", "--no-preview", "--output", str(Path(temp) / "scan.csv")])
        self.assertEqual(code, 0)
        self.assertTrue(capture.released)
        self.assertEqual(json.loads(stdout.getvalue())["data"], "CAMERA-LOOP-OK")

    def test_camera_disconnect_closes_camera_and_serial_for_restart(self):
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 320
        capture.read.return_value = (False, None)
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(scanner, "select_camera", return_value="/dev/video99"), \
                patch.object(scanner, "list_cameras", return_value=[]), \
                patch.object(scanner.os, "access", return_value=True), \
                patch.object(cv2, "VideoCapture", return_value=capture), \
                patch.object(scanner.time, "sleep"), \
                patch("serial.Serial") as serial_factory, \
                contextlib.redirect_stdout(io.StringIO()) as stdout, \
                contextlib.redirect_stderr(stderr):
            code = scanner.main(["--no-preview", "--serial", "/dev/ttyS9",
                                 "--output", str(Path(temp) / "scan.csv")])

        self.assertEqual(code, 1)
        self.assertEqual(capture.read.call_count, 20)
        capture.release.assert_called_once_with()
        serial_factory.return_value.close.assert_called_once_with()
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("连续读取摄像头失败", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
