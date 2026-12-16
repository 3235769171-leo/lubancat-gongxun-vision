#!/usr/bin/env python3
"""web_stream_server 核心推流、像素取色、目标跟踪、模式切换与录像单元测试。"""

from __future__ import annotations

import json
import threading
import time
import unittest
from urllib.request import Request, urlopen

import cv2
import numpy as np

from web_stream_server import StreamHTTPServer, VisionStreamHub


class WebStreamServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hub = VisionStreamHub(device="demo", width=1280, height=720, fps=25.0)
        cls.server = StreamHTTPServer(("127.0.0.1", 0), cls.hub)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        # 等待首帧生成就绪
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if cls.hub.get_status()["fps"] >= 0 and cls.hub._frame_seq >= 2:
                break
            time.sleep(0.03)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.hub.close()

    def _get_json(self, path: str) -> dict:
        with urlopen(f"{self.base_url}{path}", timeout=5.0) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path: str, body: dict) -> dict:
        req = Request(
            f"{self.base_url}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=5.0) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def test_index_and_mjpeg_stream(self) -> None:
        with urlopen(f"{self.base_url}/", timeout=5.0) as resp:
            html = resp.read().decode("utf-8")
            self.assertIn("鲁班猫 RK3588", html)
            self.assertIn("/stream.mjpg", html)

        with urlopen(f"{self.base_url}/stream.mjpg", timeout=5.0) as stream:
            chunk = b""
            while len(chunk) < 250000:
                part = stream.read(8192)
                if not part:
                    break
                chunk += part
                start = chunk.find(b"\xff\xd8")
                end = chunk.find(b"\xff\xd9", start + 2) if start >= 0 else -1
                if start >= 0 and end > start:
                    jpeg_bytes = chunk[start : end + 2]
                    decoded = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                    self.assertIsNotNone(decoded)
                    self.assertEqual(decoded.shape, (720, 1280, 3))
                    return
            self.fail("未能从 /stream.mjpg 解析出完整的 1280x720 JPEG 帧")

    def test_pixel_inspector_and_vision_modes(self) -> None:
        # 220, 210 位于虚拟场景左侧红色色环外环区域 (半径 54，内孔半径 28 -> 取 220+40=260, 210)
        px = self._get_json("/api/pixel?x=260&y=210")
        self.assertEqual(px["width"], 1280)
        self.assertEqual(px["height"], 720)
        self.assertEqual(len(px["hsv"]), 3)
        self.assertGreater(px["rgb"][0], px["rgb"][2])  # R > B

        for mode in ("turntable", "material_pickup", "ring_station", "ring_stacking", "idle"):
            st = self._post_json("/api/settings", {"vision_mode": mode, "color_highlight": 1 if mode == "idle" else 0})
            self.assertEqual(st["vision_mode"], mode)
            time.sleep(0.06)

        # 模拟浏览器直接打开 /stream.mjpg 时应自动跳转回完整交互控制台首页 /
        nav_req = Request(
            f"{self.base_url}/stream.mjpg",
            headers={"Accept": "text/html,application/xhtml+xml", "Sec-Fetch-Mode": "navigate"},
        )
        with urlopen(nav_req, timeout=5.0) as nav_resp:
            redirected_html = nav_resp.read().decode("utf-8")
            self.assertIn("体感拍气泡游戏", redirected_html)

        for fx in ("bubble_pop", "motion_radar", "light_trail", "cyber_edge", "none"):
            st = self._post_json("/api/settings", {"interactive_fx": fx})
            self.assertEqual(st["interactive_fx"], fx)
            if fx == "bubble_pop":
                self._post_json("/api/fx/click", {"x": 640, "y": 360})
            time.sleep(0.05)
        self._post_json("/api/fx/reset", {})

        self._post_json("/api/settings", {"color_highlight": 0})

    def test_tracker_snapshot_and_recording(self) -> None:
        started = self._post_json(
            "/api/tracker/start",
            {"x": 180, "y": 170, "w": 80, "h": 80, "algorithm": "csrt"},
        )
        self.assertTrue(started["tracker"]["active"])
        self.assertIsNotNone(started["tracker"]["bbox"])

        with urlopen(f"{self.base_url}/api/snapshot?mode=overlay", timeout=5.0) as snap:
            png = snap.read()
            img = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(img)
            self.assertEqual(img.shape, (720, 1280, 3))

        stopped = self._post_json("/api/tracker/stop", {})
        self.assertFalse(stopped["tracker"]["active"])

        rec_on = self._post_json("/api/record/start", {})
        self.assertTrue(rec_on["recording"]["active"])
        time.sleep(0.35)
        rec_off = self._post_json("/api/record/stop", {})
        self.assertFalse(rec_off["recording"]["active"])
        saved_name = rec_off.get("last_saved_recording")
        self.assertTrue(saved_name)

        rec_list = self._get_json("/api/recordings")["recordings"]
        names = [item["name"] for item in rec_list]
        self.assertIn(saved_name, names)

        del_req = Request(f"{self.base_url}/api/recordings/{saved_name}", method="DELETE")
        with urlopen(del_req, timeout=5.0) as resp:
            self.assertEqual(resp.status, 200)


if __name__ == "__main__":
    unittest.main()
