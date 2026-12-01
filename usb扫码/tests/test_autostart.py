"""开机入口的离线验证；设备查询、等待和进程启动均使用模拟。"""

import contextlib
import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import call, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import auto_scan
import scanner


class AutostartTests(unittest.TestCase):
    def test_waits_for_late_camera_and_uart_without_repeating_status(self):
        camera = scanner.Camera("/dev/video22", "USB camera", True, True)
        stdout = io.StringIO()
        with patch.object(auto_scan, "list_cameras",
                          side_effect=[[], [], [camera], [camera], [camera]]) as cameras, \
                patch.object(auto_scan.os, "access", side_effect=[False, False, True]) as access, \
                patch.object(auto_scan.time, "sleep") as sleep, \
                contextlib.redirect_stdout(stdout):
            auto_scan.wait_for_devices()

        self.assertEqual(cameras.call_count, 5)
        self.assertEqual(sleep.call_args_list, [call(3)] * 4)
        self.assertEqual(access.call_args_list,
                         [call("/dev/ttyS9", os.R_OK | os.W_OK)] * 3)
        messages = stdout.getvalue().splitlines()
        self.assertEqual(len(messages), 3)
        self.assertIn("等待 USB 摄像头", messages[0])
        self.assertIn("等待串口 /dev/ttyS9", messages[1])
        self.assertIn("设备已就绪", messages[2])
        self.assertIn("/dev/video22", messages[2])

    def test_executes_headless_scanner_with_uart9_text_protocol(self):
        with patch.object(auto_scan, "wait_for_devices") as wait, \
                patch.object(auto_scan.os, "execv") as execute:
            auto_scan.main()

        wait.assert_called_once_with()
        execute.assert_called_once_with(sys.executable, [
            sys.executable, str(ROOT / "scanner.py"),
            "--no-preview", "--serial", "/dev/ttyS9",
            "--baud", "115200", "--serial-format", "text",
            "--fourcc", "MJPG",
            "--preview-dir", "/run/usb-qr-f407",
        ])


if __name__ == "__main__":
    unittest.main()
