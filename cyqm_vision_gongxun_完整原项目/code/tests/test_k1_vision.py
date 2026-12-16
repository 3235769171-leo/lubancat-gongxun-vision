"""用虚拟串口和合成图像检查 K1 唤醒。不会占用实际串口或摄像头。"""
import fcntl
import os
from pathlib import Path
import pty
import select
import subprocess
import sys
import tempfile
import time
import unittest

CODE = Path(__file__).resolve().parents[1]
PICK = b"\xaa\x02\xbb"
IDLE = b"\xaa\x01\xbb"

# 保留真实的串口解析、取帧后处理、检测、回传和窗口代码。
CHILD = r"""
import sys, time, os
from pathlib import Path
import cv2, numpy as np
import main, k1_vision
from material_pickup_detector import build_default_material_pickup_config
from 颜色标定 import build_default_color_config
root = Path(os.environ['XDG_RUNTIME_DIR'])
# 不依赖用户日后拖框或重设颜色阈值。
cfg = build_default_material_pickup_config()
cfg["calibrated"] = True
cfg["regions"]["down"] = dict(x=564, y=206, width=270, height=276)
cfg["motion"]["require_motion_before_ready"] = False
main.load_material_pickup_config = lambda path: cfg
main.load_color_config = lambda path: build_default_color_config()
from material_yolo import MaterialYoloDetection
class _FakeYolo:
    def __init__(self, *args, **kwargs):
        pass
    def detect(self, frame):
        return ([MaterialYoloDetection(2, 3, "blue", 0.96, 640, 290, 760, 410, 700, 350, 60)], 19.0)
    def close(self):
        pass
main.MaterialYoloDetector = _FakeYolo
image = np.full((720,1280,3), 248, np.uint8)
cv2.circle(image, (700,350), 46, (180,90,39), -1)
def capture():
    (root/'capture').touch()
    time.sleep(.034)
    main.camera_last_frame_timestamp = time.monotonic()
    return image if (root/'target').exists() else None
def release():
    (root/'capture').unlink(missing_ok=True)
main.read_camera = capture
main.close_camera = release
k1_vision.listen(main.parse_args())
"""


class K1VisionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.camera = self.root/'capture'
        self.master, slave = pty.openpty()
        self.addCleanup(os.close, self.master)
        self.addCleanup(os.close, slave)
        self.log = (self.root / "run.log").open("wb")
        self.addCleanup(self.log.close)
        self.child = subprocess.Popen(
            [sys.executable, "-Bu", "-c", CHILD, "--device", "/dev/unused",
             "--serial-device", os.ttyname(slave), "--qr-device", "none"],
            cwd=CODE, stdout=self.log, stderr=subprocess.STDOUT,
            env=dict(os.environ, XDG_RUNTIME_DIR=str(self.root), QT_QPA_PLATFORM="offscreen"),
        )
        self.addCleanup(self.stop)
        self.wait_for(lambda: self.log_text().count("Serial connected") >= 1)

    def log_text(self):
        return (self.root / "run.log").read_text(errors="replace")

    def stop(self):
        self.child.terminate()
        self.child.wait(timeout=4)

    def wait_for(self, condition, seconds=5):
        until = time.monotonic()+seconds
        while time.monotonic() < until:
            if self.child.poll() is not None:
                self.fail(self.log_text())
            if condition():
                return
            time.sleep(.025)
        self.fail(self.log_text())

    def silent(self, seconds=.18):
        self.assertFalse(select.select([self.master], [], [], seconds)[0], self.log_text())

    def test_start_cancel_recognize_release_repeat(self):
        os.write(self.master, b"\x00\xaa\x02\xff"+IDLE+PICK+IDLE)
        self.silent()
        self.assertFalse(self.camera.exists())
        os.write(self.master, PICK[:2])
        self.silent()
        self.assertFalse(self.camera.exists())
        os.write(self.master, PICK[2:])
        self.wait_for(self.camera.exists)
        self.silent()
        os.write(self.master, IDLE)
        self.wait_for(lambda: not self.camera.exists())
        (self.root/"target").touch()
        self.silent()
        for _ in range(2):
            os.write(self.master, PICK)
            self.wait_for(lambda: select.select([self.master], [], [], 0)[0])
            self.assertEqual(os.read(self.master, 1024), b"\xcc\x02\x00\x00\x03\xdd")
            os.write(self.master, IDLE)
            self.wait_for(lambda: not self.camera.exists())
            self.silent()

    def test_manual_tool_owns_camera_and_uart(self):
        with (self.root/"cyqm-vision-desktop.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            time.sleep(.25)
            os.write(self.master, PICK)
            self.silent()
            self.assertFalse(self.camera.exists())
        self.wait_for(lambda: self.log_text().count("Serial connected") >= 2)
        self.silent()
        self.assertFalse(self.camera.exists())
        os.write(self.master, PICK)
        self.wait_for(self.camera.exists)


if __name__ == "__main__":
    unittest.main()
