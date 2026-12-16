#!/usr/bin/env python3
"""鲁班猫摄像头实时网页回传与交互式视觉控制台服务端。

特点：
1. 零第三方 Web 依赖（仅使用 Python 标准库 ``http.server`` + OpenCV + NumPy）。
2. 支持多客户端低延迟 MJPEG 推流（开启 ``TCP_NODELAY``，电脑浏览器打开即看，
   同时兼容电脑端 ``cv2.VideoCapture("http://<IP>:8080/stream.mjpg")`` 直接拉流）。
3. 画面交互能力：
   - 鼠标框选任意目标实时跟踪（OpenCV CSRT / KCF，带运动轨迹与像素速度测算）
   - 画面任意像素真实 BGR / RGB / OpenCV HSV(0~179,0~255,0~255) / LAB 读取与六色匹配判定
   - 画面冻结定格（配合网页端两点亚像素测距标尺、放大镜与画笔标注）
4. 工训赛视觉深度联动：
   - 远程一键切换 Idle / 转盘定位 / 高位六色物料 / 三圆环工位 / 码垛叠放 识别叠加与遥测数据
   - 六色分割掩膜单色透视高亮检查
   - 远程实时调节 V4L2 曝光、增益、白平衡、亮度、对比度、饱和度，支持一键写回 ``camera_controls.json``
5. 多摄与录制：
   - 自动枚举所有 USB 摄像头并支持热插拔重连、网页端一键切流；无硬件接入时提供动态工训虚拟演练源
   - 一键抓取板载无损 PNG 原图/叠加图下载到电脑，支持板载 H.264 MP4 录像与在线下载管理
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import random
import re
import socket
import subprocess
import threading
import time
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

from camera_controls import (
    CameraControlError,
    DEFAULT_CAMERA_CONTROLS_CONFIG,
    DEFAULT_CAMERA_DEVICE,
    apply_camera_controls,
    apply_camera_controls_dict,
    load_camera_controls_config,
    read_camera_controls,
    save_camera_controls_config,
    validate_camera_controls_config,
)
from material_pickup_detector import (
    MaterialPickupDetector,
    draw_material_pickup_detection,
    load_material_pickup_config,
)
from ring_station_detector import (
    RingStationDetector,
    draw_ring_station_detection,
    load_ring_station_config,
)
from stacked_ring_detector import (
    StackedRingDetector,
    camera_geometry_signature,
    draw_stacked_ring_detection,
    load_stacked_ring_config,
)
from turntable_detector import (
    TurntableDetector,
    draw_turntable_detection,
    load_turntable_detector_config,
)
from turntable_material_seed import (
    ThreeMaterialTurntableSeeder,
    load_three_material_seed_config,
)
from vision_io import LatestFrameGrabber, list_usb_capture_nodes
from 颜色标定 import COLOR_SPECS, load_color_config, make_color_mask


SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_DIR = SCRIPT_DIR / "config"
WEB_UI_DIR = SCRIPT_DIR / "web_ui"
RECORDINGS_DIR = SCRIPT_DIR / "recordings"

DEFAULT_CALIBRATION = CONFIG_DIR / "realtek_rgb_camera.yaml"
DEFAULT_CAMERA_PROCESSING_CONFIG = CONFIG_DIR / "camera_processing.json"
DEFAULT_TURNTABLE_CONFIG = CONFIG_DIR / "turntable_detector.json"
DEFAULT_TURNTABLE_MATERIAL_SEED_CONFIG = CONFIG_DIR / "turntable_material_seed.json"
DEFAULT_RING_STATION_CONFIG = CONFIG_DIR / "ring_station_detector.json"
DEFAULT_STACKED_RING_CONFIG = CONFIG_DIR / "stacked_ring_detector.json"
DEFAULT_MATERIAL_PICKUP_CONFIG = CONFIG_DIR / "material_pickup_detector.json"
DEFAULT_MATERIAL_COLOR_CONFIG = CONFIG_DIR / "material_color_thresholds.json"

VISION_MODES = (
    "idle",
    "turntable",
    "material_pickup",
    "ring_station",
    "ring_stacking",
)

INTERACTIVE_FX_MODES = (
    "none",
    "bubble_pop",
    "motion_radar",
    "light_trail",
    "cyber_edge",
)

COLOR_CN_NAMES = {
    1: "1号 红色 (red)",
    2: "2号 黄色 (yellow)",
    3: "3号 蓝色 (blue)",
    4: "4号 绿色 (green)",
    5: "5号 黑色 (black)",
    6: "6号 浅蓝 (light_blue)",
}

SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.(mp4|avi)$")

ADJUSTABLE_V4L2_KEYS = (
    "auto_exposure",
    "exposure_time_absolute",
    "gain",
    "white_balance_automatic",
    "white_balance_temperature",
    "brightness",
    "contrast",
    "saturation",
    "sharpness",
    "power_line_frequency",
)


def detect_host_ips() -> list[str]:
    """探测鲁班猫当前可用的局域网 IPv4 地址，方便终端和网页直接展示访问链接。"""
    ips: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.168.123.1", 80))
            primary = probe.getsockname()[0]
            if primary and not primary.startswith("127."):
                ips.append(primary)
    except OSError:
        pass
    try:
        proc = subprocess.run(
            ["hostname", "-I"], capture_output=True, text=True, timeout=2.0, check=False
        )
        for token in proc.stdout.split():
            if "." in token and not token.startswith("127.") and token not in ips:
                ips.append(token)
    except (OSError, subprocess.SubprocessError):
        pass
    return ips or ["127.0.0.1"]


def _iter_color_entries(color_cfg: dict | None) -> list[dict]:
    """兼容列表或字典形式的六色阈值配置项读取。"""
    if not isinstance(color_cfg, dict):
        return []
    colors = color_cfg.get("colors")
    if isinstance(colors, list):
        return [item for item in colors if isinstance(item, dict)]
    if isinstance(colors, dict):
        result = []
        for cid, (cname, bgr) in COLOR_SPECS.items():
            entry = colors.get(cname)
            if isinstance(entry, dict):
                result.append({"color_id": cid, "name": cname, "display_bgr": list(bgr), **entry})
        return result
    return []


def create_opencv_tracker(algorithm: str = "csrt"):
    """兼容 OpenCV 4.x 主命名空间与 legacy 命名空间创建目标跟踪器。"""
    algo = (algorithm or "csrt").strip().lower()
    mapping = {
        "csrt": "TrackerCSRT_create",
        "kcf": "TrackerKCF_create",
        "mil": "TrackerMIL_create",
    }
    factory_name = mapping.get(algo, "TrackerCSRT_create")
    factory = getattr(cv2, factory_name, None)
    if factory is None:
        legacy = getattr(cv2, "legacy", None)
        factory = getattr(legacy, factory_name, None) if legacy is not None else None
    if factory is None:
        raise RuntimeError(f"当前 OpenCV 不支持跟踪器：{algo}")
    return factory(), algo if algo in mapping else "csrt"


def load_undistort_maps(calibration_path: Path) -> tuple[tuple[int, int], np.ndarray, np.ndarray] | None:
    """加载相机标定文件并预生成定点畸变矫正映射表。"""
    resolved = calibration_path.expanduser().resolve()
    if not resolved.is_file():
        return None
    storage = cv2.FileStorage(str(resolved), cv2.FILE_STORAGE_READ)
    if not storage.isOpened():
        return None
    try:
        width = int(storage.getNode("image_width").real())
        height = int(storage.getNode("image_height").real())
        camera_matrix = storage.getNode("camera_matrix").mat()
        distortion = storage.getNode("distortion_coefficients").mat()
        new_camera_matrix = storage.getNode("new_camera_matrix").mat()
        if any(m is None or m.size == 0 for m in (camera_matrix, distortion, new_camera_matrix)):
            return None
    finally:
        storage.release()
    map1, map2 = cv2.initUndistortRectifyMap(
        camera_matrix,
        distortion,
        None,
        new_camera_matrix,
        (width, height),
        cv2.CV_16SC2,
    )
    return (width, height), map1, map2


def render_demo_scene(width: int, height: int, timestamp_s: float) -> np.ndarray:
    """生成动态虚拟工训场景画面（无摄像头接入时也可完整体验跟踪、取色、测距和视觉模式）。"""
    canvas = np.full((height, width, 3), (218, 222, 225), dtype=np.uint8)
    # 浅灰网格桌面背景
    step = 64
    for x in range(0, width, step):
        cv2.line(canvas, (x, 0), (x, height), (204, 208, 212), 1)
    for y in range(0, height, step):
        cv2.line(canvas, (0, y), (width, y), (204, 208, 212), 1)

    # 左侧：三个工位定位色环（红、绿、蓝同心环，可供三圆环检测与测距体验）
    ring_specs = [
        ((220, 210), (45, 50, 225), "R1"),
        ((220, 360), (55, 185, 55), "R2"),
        ((220, 510), (225, 95, 35), "R3"),
    ]
    for (rx, ry), bgr, tag in ring_specs:
        cv2.circle(canvas, (rx, ry), 54, bgr, -1, cv2.LINE_AA)
        cv2.circle(canvas, (rx, ry), 28, (230, 232, 235), -1, cv2.LINE_AA)
        cv2.circle(canvas, (rx, ry), 6, bgr, -1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (rx - 14, ry - 64), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (60, 60, 60), 2, cv2.LINE_AA)

    # 右侧：模拟旋转转盘与六色工训物料积木（坐标与色彩贴合实机标定范围，可直接触发检测器）
    cx, cy = 755, 305
    turntable_r = 205
    cv2.circle(canvas, (cx, cy), turntable_r + 8, (145, 150, 156), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), turntable_r, (238, 240, 242), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), turntable_r, (95, 100, 108), 3, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 10, (90, 95, 100), -1, cv2.LINE_AA)

    # 周期性启停旋转（模拟真实转盘转动 -> 停稳抓取节奏）
    phase = timestamp_s % 8.0
    if phase < 4.5:
        angle_base = (phase / 4.5) * (2.0 * math.pi / 3.0) + math.floor(timestamp_s / 8.0) * (2.0 * math.pi / 3.0)
    else:
        angle_base = (math.floor(timestamp_s / 8.0) + 1.0) * (2.0 * math.pi / 3.0)

    # 六色物料块（通过精确 OpenCV HSV 转 BGR 生成，兼顾实机标定区间）
    hsv_samples = [
        ("1:RED", (3, 210, 132)),
        ("2:YEL", (32, 210, 150)),
        ("3:BLU", (110, 215, 125)),
        ("4:GRN", (70, 185, 165)),
        ("5:BLK", (0, 15, 36)),
        ("6:CYN", (99, 195, 205)),
    ]
    demo_blocks = []
    for label, hsv_tuple in hsv_samples:
        bgr_arr = cv2.cvtColor(np.array([[hsv_tuple]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
        demo_blocks.append((label, (int(bgr_arr[0]), int(bgr_arr[1]), int(bgr_arr[2]))))
    orbit_r = int(turntable_r * 0.60)
    for idx, (label, bgr) in enumerate(demo_blocks):
        theta = angle_base + idx * (math.pi / 3.0)
        bx = int(round(cx + orbit_r * math.cos(theta)))
        by = int(round(cy + orbit_r * math.sin(theta)))
        cv2.circle(canvas, (bx + 4, by + 5), 34, (175, 178, 182), -1, cv2.LINE_AA)
        cv2.circle(canvas, (bx, by), 33, bgr, -1, cv2.LINE_AA)
        cv2.circle(canvas, (bx, by), 33, (40, 40, 40), 2, cv2.LINE_AA)
        text_color = (245, 245, 245) if idx in (0, 2, 4) else (25, 25, 25)
        cv2.putText(
            canvas, label, (bx - 24, by + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.44, text_color, 1, cv2.LINE_AA,
        )

    # 顶部提示条
    cv2.rectangle(canvas, (16, 14), (560, 52), (28, 34, 44), -1)
    cv2.putText(
        canvas,
        "DEMO VIRTUAL CAMERA | Plug USB camera for live feed",
        (28, 39),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (90, 230, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def render_waiting_scene(width: int, height: int, device_desc: str, detail: str, tick: float) -> np.ndarray:
    """当物理摄像头尚未插入时生成清晰的待机引导画面。"""
    canvas = np.full((height, width, 3), (18, 22, 30), dtype=np.uint8)
    for x in range(0, width, 80):
        cv2.line(canvas, (x, 0), (x, height), (26, 32, 44), 1)
    for y in range(0, height, 80):
        cv2.line(canvas, (0, y), (width, y), (26, 32, 44), 1)

    cx, cy = width // 2, height // 2 - 20
    pulse_r = int(52 + 8 * math.sin(tick * 3.2))
    cv2.circle(canvas, (cx, cy - 40), pulse_r, (45, 110, 235), 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy - 40), 36, (35, 65, 135), -1, cv2.LINE_AA)
    cv2.putText(canvas, "USB", (cx - 24, cy - 33), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

    lines = [
        ("WAITING FOR USB CAMERA HOT-PLUG", 0.95, (80, 195, 255), 2),
        (f"Target: {device_desc}", 0.62, (210, 218, 230), 1),
        ("Plug in USB camera to auto-connect within 1s, or select [Demo Virtual Scene] on right panel", 0.56, (150, 225, 170), 1),
    ]
    for i, (text, scale, color, thick) in enumerate(lines):
        tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]
        cv2.putText(
            canvas,
            text,
            (max(20, (width - tw) // 2), cy + 38 + i * 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thick,
            cv2.LINE_AA,
        )
    if detail:
        cv2.putText(
            canvas,
            str(detail)[:105],
            (28, height - 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (130, 140, 155),
            1,
            cv2.LINE_AA,
        )
    return canvas


class VisionStreamHub:
    """负责摄像头采集、热插拔切换、工训视觉识别、目标跟踪、录像与 MJPEG 帧广播的核心引擎。"""

    def __init__(
        self,
        *,
        device: str = "auto",
        width: int = 1280,
        height: int = 720,
        fps: float = 30.0,
        jpeg_quality: int = 82,
    ) -> None:
        self.requested_device = device
        self.target_width = int(width)
        self.target_height = int(height)
        self.target_fps = float(fps)
        self.jpeg_quality = max(35, min(95, int(jpeg_quality)))

        self._lock = threading.RLock()
        self._frame_cond = threading.Condition()
        self._stopped = False

        # 视图与交互开关
        self.vision_mode: str = "idle"
        self.interactive_fx: str = "none"
        self.undistort_enabled: bool = self._load_default_undistort()
        self.flip_h: bool = False
        self.flip_v: bool = False
        self.frozen: bool = False
        self.color_highlight: int = 0  # 0=关闭，1~6=高亮对应标定颜色掩膜

        # 实时体感/画面互动状态（气泡拍击游戏、移动雷达、光绘残影、鼠标波纹）
        self._prev_small_gray: np.ndarray | None = None
        self._trail_buffer: np.ndarray | None = None
        self._bubbles: list[dict] = []
        self._pop_bursts: list[dict] = []
        self._click_ripples: list[dict] = []
        self._bubble_score: int = 0
        self._bubble_combo: int = 0
        self._last_pop_s: float = 0.0
        self._last_fx_tick_s: float = time.monotonic()

        # 标定与视觉检测器初始化
        self._calib = load_undistort_maps(DEFAULT_CALIBRATION)
        self._color_config: dict | None = None
        self._turntable_detector: TurntableDetector | None = None
        self._material_detector: MaterialPickupDetector | None = None
        self._ring_detector: RingStationDetector | None = None
        self._stacked_detector: StackedRingDetector | None = None
        self._init_vision_detectors()

        # 摄像头运行态
        self._active_device_path: str = ""
        self._camera_connected: bool = False
        self._camera_error: str = ""
        self._next_camera_retry_s: float = 0.0
        self._grabber: LatestFrameGrabber | None = None
        self._frozen_clean_frame: np.ndarray | None = None

        # OpenCV 交互目标跟踪器状态
        self._tracker = None
        self._tracker_algo: str = "csrt"
        self._tracker_bbox: tuple[int, int, int, int] | None = None
        self._tracker_trail: deque[tuple[int, int, float]] = deque(maxlen=48)
        self._tracker_speed_px_s: float = 0.0
        self._tracker_lost_frames: int = 0
        self._pending_tracker_init: tuple[int, int, int, int, str] | None = None

        # 板载录像状态
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        self._writer: cv2.VideoWriter | None = None
        self._recording_path: Path | None = None
        self._recording_started_s: float = 0.0
        self._recording_frames: int = 0

        # 最新帧缓存与统计
        self._latest_clean_frame: np.ndarray | None = None
        self._latest_display_frame: np.ndarray | None = None
        self._latest_jpeg: bytes = b""
        self._frame_seq: int = 0
        self._measured_fps: float = 0.0
        self._frame_size: tuple[int, int] = (self.target_width, self.target_height)
        self._vision_telemetry: dict = {"mode": "idle", "summary": "纯预览模式"}
        self._host_ips = detect_host_ips()

        self._worker = threading.Thread(
            target=self._loop, name="VisionStreamHubWorker", daemon=True
        )
        self._worker.start()

    def _load_default_undistort(self) -> bool:
        try:
            doc = json.loads(DEFAULT_CAMERA_PROCESSING_CONFIG.read_text(encoding="utf-8"))
            return bool(doc.get("undistort_enabled", True))
        except Exception:
            return True

    def _init_vision_detectors(self) -> None:
        """加载工训视觉四大检测器与六色阈值配置（配置缺失时降级而不阻断推流）。"""
        try:
            self._color_config = load_color_config(DEFAULT_MATERIAL_COLOR_CONFIG)
            turntable_cfg = load_turntable_detector_config(DEFAULT_TURNTABLE_CONFIG)
            seed_cfg = load_three_material_seed_config(DEFAULT_TURNTABLE_MATERIAL_SEED_CONFIG)
            ring_cfg = load_ring_station_config(DEFAULT_RING_STATION_CONFIG)
            stacked_cfg = load_stacked_ring_config(DEFAULT_STACKED_RING_CONFIG)
            material_cfg = load_material_pickup_config(DEFAULT_MATERIAL_PICKUP_CONFIG)

            seeder = ThreeMaterialTurntableSeeder(seed_cfg, self._color_config)
            self._turntable_detector = TurntableDetector(turntable_cfg, seeder)
            self._ring_detector = RingStationDetector(ring_cfg)
            self._material_detector = MaterialPickupDetector(material_cfg, self._color_config)
            self._stacked_detector = StackedRingDetector(stacked_cfg, ring_cfg)
            self._stacked_detector.set_camera_geometry(
                camera_geometry_signature(
                    self.target_width,
                    self.target_height,
                    self.undistort_enabled,
                    DEFAULT_CALIBRATION,
                )
            )
        except Exception as exc:
            print(f"[warn] 工训检测器初始化告警（基础推流不受影响）：{exc}", flush=True)

    def reset_detectors(self) -> None:
        with self._lock:
            for det in (
                self._turntable_detector,
                self._ring_detector,
                self._material_detector,
                self._stacked_detector,
            ):
                if det is not None:
                    try:
                        det.reset()
                    except Exception:
                        pass

    def reload_color_thresholds(self) -> None:
        """重新读取六色标定文件，使颜色调整即时生效。"""
        with self._lock:
            self._init_vision_detectors()

    # ---------- 摄像头发现与切换 ----------
    def list_cameras(self) -> list[dict]:
        nodes = list_usb_capture_nodes()
        primary_real = (
            os.path.realpath(DEFAULT_CAMERA_DEVICE)
            if Path(DEFAULT_CAMERA_DEVICE).exists()
            else ""
        )
        items: list[dict] = [
            {
                "id": "auto",
                "label": "自动选择 USB 摄像头（优先主视觉 HBVCAM，支持热插拔）",
                "available": bool(nodes),
            }
        ]
        for node in nodes:
            is_primary = bool(primary_real and node.real_path == primary_real)
            tag = " [主视觉 HBVCAM]" if is_primary else ""
            items.append(
                {
                    "id": node.path,
                    "label": f"{node.name} ({node.path}){tag}",
                    "available": True,
                }
            )
        items.append(
            {
                "id": "demo",
                "label": "虚拟工训演练画面（无物理摄像头时测试跟踪/测距/识别）",
                "available": True,
            }
        )
        return items

    def _resolve_target_camera(self) -> str | None:
        req = self.requested_device
        if req == "demo":
            return "demo"
        if req == "auto":
            if Path(DEFAULT_CAMERA_DEVICE).exists():
                return str(Path(DEFAULT_CAMERA_DEVICE).resolve())
            nodes = list_usb_capture_nodes()
            return nodes[0].path if nodes else None
        if Path(req).exists():
            try:
                return str(Path(req).resolve())
            except OSError:
                return req
        return None

    def _close_grabber(self) -> None:
        if self._grabber is not None:
            self._grabber.close()
            self._grabber = None
        self._camera_connected = False
        self._active_device_path = ""

    def _open_physical_camera(self, dev_path: str) -> LatestFrameGrabber:
        cap = cv2.VideoCapture(dev_path, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开摄像头节点 {dev_path}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)

        frame = None
        for _ in range(12):
            ok, candidate = cap.read()
            if ok and candidate is not None:
                frame = candidate
                break
        if frame is None:
            cap.release()
            raise RuntimeError(f"摄像头已打开但未读到有效帧：{dev_path}")

        # 仅当接入的是主视觉 HBVCAM（或默认单摄）时应用曝光锁定配置，避免误锁副摄不支持的寄存器
        primary_real = (
            os.path.realpath(DEFAULT_CAMERA_DEVICE)
            if Path(DEFAULT_CAMERA_DEVICE).exists()
            else ""
        )
        if not primary_real or os.path.realpath(dev_path) == primary_real:
            if apply_camera_controls(dev_path, verbose=False):
                for _ in range(4):
                    cap.read()
        return LatestFrameGrabber(cap)

    def select_camera(self, device: str) -> dict:
        with self._lock:
            self.requested_device = str(device or "auto").strip()
            self._close_grabber()
            self._next_camera_retry_s = 0.0
            self._camera_error = ""
            self._frozen_clean_frame = None
            self.frozen = False
            self.stop_tracker()
            self.reset_detectors()
        return self.get_status()

    # ---------- 交互控制接口 ----------
    def update_settings(self, payload: dict) -> dict:
        with self._lock:
            if "vision_mode" in payload:
                mode = str(payload["vision_mode"]).strip().lower()
                if mode not in VISION_MODES:
                    raise ValueError(f"不支持的视觉模式：{mode}")
                if mode != self.vision_mode:
                    self.vision_mode = mode
                    self.reset_detectors()
            if "undistort_enabled" in payload:
                self.undistort_enabled = bool(payload["undistort_enabled"])
            if "flip_h" in payload:
                self.flip_h = bool(payload["flip_h"])
            if "flip_v" in payload:
                self.flip_v = bool(payload["flip_v"])
            if "frozen" in payload:
                want_freeze = bool(payload["frozen"])
                if want_freeze and self._latest_clean_frame is not None:
                    self._frozen_clean_frame = self._latest_clean_frame.copy()
                    self.frozen = True
                elif not want_freeze:
                    self._frozen_clean_frame = None
                    self.frozen = False
            if "jpeg_quality" in payload:
                self.jpeg_quality = max(35, min(95, int(payload["jpeg_quality"])))
            if "color_highlight" in payload:
                cid = int(payload["color_highlight"])
                self.color_highlight = cid if cid in range(0, 7) else 0
            if "interactive_fx" in payload:
                fx = str(payload["interactive_fx"]).strip().lower()
                if fx not in INTERACTIVE_FX_MODES:
                    raise ValueError(f"不支持的互动特效模式：{fx}")
                if fx != self.interactive_fx:
                    self.interactive_fx = fx
                    self._prev_small_gray = None
                    self._trail_buffer = None
        return self.get_status()

    def trigger_fx_click(self, x: int, y: int) -> dict:
        """响应电脑端鼠标点击画面：产生水波纹，并在气泡游戏模式下支持点击戳破气泡。"""
        now_s = time.monotonic()
        popped = 0
        with self._lock:
            self._click_ripples.append({"x": int(x), "y": int(y), "t": now_s})
            if self.interactive_fx == "bubble_pop":
                remaining = []
                for b in self._bubbles:
                    if math.hypot(b["x"] - x, b["y"] - y) <= b["r"] + 16:
                        popped += 1
                        self._record_bubble_pop(b, now_s)
                    else:
                        remaining.append(b)
                self._bubbles = remaining
        return {"popped": popped, "score": self._bubble_score, "combo": self._bubble_combo}

    def reset_fx_score(self) -> dict:
        with self._lock:
            self._bubble_score = 0
            self._bubble_combo = 0
            self._bubbles.clear()
            self._pop_bursts.clear()
            self._trail_buffer = None
        return self.get_status()

    def start_tracker(self, x: int, y: int, w: int, h: int, algorithm: str = "csrt") -> dict:
        fw, fh = self._frame_size
        x0 = max(0, min(fw - 8, int(round(x))))
        y0 = max(0, min(fh - 8, int(round(y))))
        bw = max(12, min(fw - x0, int(round(w))))
        bh = max(12, min(fh - y0, int(round(h))))
        with self._lock:
            self._pending_tracker_init = (x0, y0, bw, bh, str(algorithm or "csrt").lower())
        # 等待工作线程在下一帧完成初始化（最多 250ms）
        deadline = time.monotonic() + 0.25
        while time.monotonic() < deadline:
            with self._lock:
                if self._pending_tracker_init is None:
                    break
            time.sleep(0.015)
        return self.get_status()

    def stop_tracker(self) -> dict:
        with self._lock:
            self._pending_tracker_init = None
            self._tracker = None
            self._tracker_bbox = None
            self._tracker_trail.clear()
            self._tracker_speed_px_s = 0.0
            self._tracker_lost_frames = 0
        return self.get_status()

    def inspect_pixel(self, x: int, y: int) -> dict:
        with self._lock:
            frame = self._latest_clean_frame
            color_cfg = self._color_config
        if frame is None:
            raise RuntimeError("当前尚无可用画面帧")
        height, width = frame.shape[:2]
        px = max(0, min(width - 1, int(round(x))))
        py = max(0, min(height - 1, int(round(y))))
        bgr_pixel = frame[py, px].reshape(1, 1, 3)
        b, g, r = (int(v) for v in bgr_pixel[0, 0])
        hsv_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2HSV)[0, 0]
        lab_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2LAB)[0, 0]
        h_val, s_val, v_val = (int(v) for v in hsv_pixel)
        l_val, a_val, b_lab = (int(v) for v in lab_pixel)

        matched_colors: list[str] = []
        for entry in _iter_color_entries(color_cfg):
            cid = int(entry.get("color_id", 0))
            cname = str(entry.get("name", ""))
            for rng in entry.get("ranges", []):
                lo = rng.get("lower", [0, 0, 0])
                hi = rng.get("upper", [179, 255, 255])
                if (
                    lo[0] <= h_val <= hi[0]
                    and lo[1] <= s_val <= hi[1]
                    and lo[2] <= v_val <= hi[2]
                ):
                    matched_colors.append(COLOR_CN_NAMES.get(cid, cname))
                    break

        return {
            "x": px,
            "y": py,
            "width": width,
            "height": height,
            "rgb": [r, g, b],
            "bgr": [b, g, r],
            "hex": f"#{r:02X}{g:02X}{b:02X}",
            "hsv": [h_val, s_val, v_val],
            "lab": [l_val, a_val, b_lab],
            "matched_colors": matched_colors,
        }

    # ---------- V4L2 硬件参数读取与实时修改 ----------
    def get_camera_controls_state(self) -> dict:
        config_doc = {}
        if DEFAULT_CAMERA_CONTROLS_CONFIG.is_file():
            try:
                config_doc = load_camera_controls_config(DEFAULT_CAMERA_CONTROLS_CONFIG)
            except CameraControlError:
                config_doc = {}
        dev = self._active_device_path
        live: dict[str, int] = {}
        supported = False
        if dev and dev != "demo" and Path(dev).exists():
            try:
                raw_read = read_camera_controls(dev, keys=ADJUSTABLE_V4L2_KEYS)
                for k, text_val in raw_read.items():
                    token = text_val.split()[0]
                    if token.lstrip("-").isdigit():
                        live[k] = int(token)
                supported = bool(live)
            except CameraControlError:
                supported = False
        fallback_controls = config_doc.get("controls", {}) if isinstance(config_doc, dict) else {}
        merged = {k: live.get(k, fallback_controls.get(k, 0)) for k in ADJUSTABLE_V4L2_KEYS}
        return {
            "device": dev or "unconnected",
            "supported": supported,
            "config_enabled": bool(config_doc.get("enabled", True)),
            "controls": merged,
        }

    def apply_v4l2_controls(self, updates: dict, *, save: bool = False, auto: bool = False) -> dict:
        doc = (
            load_camera_controls_config(DEFAULT_CAMERA_CONTROLS_CONFIG)
            if DEFAULT_CAMERA_CONTROLS_CONFIG.is_file()
            else {"format_version": 1, "enabled": True, "controls": {}}
        )
        if auto:
            doc["controls"]["auto_exposure"] = 3
            doc["controls"]["white_balance_automatic"] = 1
        else:
            for key, val in updates.items():
                if key in ADJUSTABLE_V4L2_KEYS:
                    doc["controls"][key] = int(val)
        doc["enabled"] = not auto
        doc = validate_camera_controls_config(doc)

        dev = self._active_device_path
        applied_live = False
        if dev and dev != "demo" and Path(dev).exists():
            apply_camera_controls_dict(dev, doc["controls"], strict=False, verbose=False)
            applied_live = True
        if save:
            save_camera_controls_config(DEFAULT_CAMERA_CONTROLS_CONFIG, doc)
        state = self.get_camera_controls_state()
        state["applied_live"] = applied_live
        state["saved"] = bool(save)
        return state

    # ---------- 抓拍与板载录像 ----------
    def get_snapshot_png(self, *, clean: bool = False) -> tuple[bytes, str]:
        with self._lock:
            target = self._latest_clean_frame if clean else self._latest_display_frame
            if target is None:
                target = self._latest_clean_frame
            frame_copy = None if target is None else target.copy()
        if frame_copy is None:
            raise RuntimeError("暂无可抓拍画面")
        ok, encoded = cv2.imencode(".png", frame_copy)
        if not ok:
            raise RuntimeError("PNG 图像编码失败")
        suffix = "raw" if clean else "view"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        return encoded.tobytes(), f"lubancat_{suffix}_{stamp}.png"

    def start_recording(self) -> dict:
        with self._lock:
            if self._writer is not None:
                return self.get_status()
            RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
            w, h = self._frame_size
            rec_fps = max(10.0, min(30.0, self._measured_fps or 25.0))
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            target = RECORDINGS_DIR / f"lubancat_{stamp}.mp4"
            writer = None
            for fourcc_name in ("avc1", "mp4v"):
                candidate = cv2.VideoWriter(
                    str(target),
                    cv2.VideoWriter_fourcc(*fourcc_name),
                    rec_fps,
                    (w, h),
                )
                if candidate.isOpened():
                    writer = candidate
                    break
                candidate.release()
            if writer is None:
                target = RECORDINGS_DIR / f"lubancat_{stamp}.avi"
                candidate = cv2.VideoWriter(
                    str(target),
                    cv2.VideoWriter_fourcc(*"MJPG"),
                    rec_fps,
                    (w, h),
                )
                if not candidate.isOpened():
                    candidate.release()
                    raise RuntimeError("无法初始化板载视频编码器")
                writer = candidate
            self._writer = writer
            self._recording_path = target
            self._recording_started_s = time.monotonic()
            self._recording_frames = 0
        return self.get_status()

    def stop_recording(self) -> dict:
        with self._lock:
            writer = self._writer
            self._writer = None
            saved_path = self._recording_path
            self._recording_path = None
            self._recording_frames = 0
        if writer is not None:
            try:
                writer.release()
            except Exception:
                pass
        status = self.get_status()
        status["last_saved_recording"] = saved_path.name if saved_path else None
        return status

    def list_recordings(self) -> list[dict]:
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        files: list[dict] = []
        for item in sorted(RECORDINGS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if item.is_file() and SAFE_FILENAME_RE.fullmatch(item.name):
                st = item.stat()
                files.append(
                    {
                        "name": item.name,
                        "size_bytes": st.st_size,
                        "modified": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
        return files[:30]

    def delete_recording(self, filename: str) -> None:
        if not SAFE_FILENAME_RE.fullmatch(filename or ""):
            raise ValueError("非法录像文件名")
        target = (RECORDINGS_DIR / filename).resolve()
        if target.parent != RECORDINGS_DIR.resolve() or not target.is_file():
            raise FileNotFoundError("录像文件不存在")
        target.unlink()

    # ---------- 主工作循环 ----------
    def _apply_vision_overlay(self, frame: np.ndarray, timestamp_s: float) -> dict:
        mode = self.vision_mode
        if mode == "idle":
            return {"mode": "idle", "summary": "纯预览（未叠加算法检测）"}

        try:
            if mode == "turntable" and self._turntable_detector is not None:
                res = self._turntable_detector.detect(frame)
                draw_turntable_detection(frame, res)
                return {
                    "mode": mode,
                    "detected": bool(res.detected),
                    "stable": bool(res.stable),
                    "processing_ms": round(float(res.processing_ms), 2),
                    "summary": (
                        f"圆心 ({res.center_x_px:.1f}, {res.center_y_px:.1f}) | 半径 {res.radius_px:.1f}px | 稳定={res.stable}"
                        if res.detected
                        else f"搜索转盘中 ({res.detail})"
                    ),
                }
            if mode == "material_pickup" and self._material_detector is not None:
                res = self._material_detector.detect(frame, timestamp=timestamp_s)
                draw_material_pickup_detection(frame, res, self._material_detector.config)
                return {
                    "mode": mode,
                    "detected": bool(res.detected),
                    "ready": bool(res.ready),
                    "processing_ms": round(float(res.processing_ms), 2),
                    "slots": list(res.slot_colors) if res.slot_colors else [],
                    "speed_px_s": round(float(res.max_speed_px_s), 1),
                    "summary": f"状态={res.state} | 下框颜色编号={res.slot_colors[2]} | 速度={res.max_speed_px_s:.1f}px/s",
                }
            if mode == "ring_station" and self._ring_detector is not None:
                res = self._ring_detector.detect(frame)
                draw_ring_station_detection(frame, res)
                return {
                    "mode": mode,
                    "detected": bool(res.detected),
                    "stable": bool(res.stable),
                    "aligned": bool(res.within_tolerance),
                    "processing_ms": round(float(res.processing_ms), 2),
                    "summary": (
                        f"误差 ΔX={res.error_x_mm:+.1f}mm ΔY={res.error_y_mm:+.1f}mm Δθ={res.angle_error_deg:+.2f}° | 到位={res.within_tolerance}"
                        if res.detected
                        else f"搜索三圆环中 ({res.detail})"
                    ),
                }
            if mode == "ring_stacking" and self._stacked_detector is not None:
                res = self._stacked_detector.detect(frame)
                draw_stacked_ring_detection(frame, res)
                return {
                    "mode": mode,
                    "detected": bool(res.detected),
                    "stable": bool(res.stable),
                    "aligned": bool(res.within_tolerance),
                    "processing_ms": round(float(res.processing_ms), 2),
                    "summary": (
                        f"中环误差 ΔX={res.error_x_mm:+.1f}mm ΔY={res.error_y_mm:+.1f}mm Δθ={res.angle_error_deg:+.2f}°"
                        if res.detected
                        else f"搜索码垛中环与直线 ({res.detail})"
                    ),
                }
        except Exception as exc:
            return {"mode": mode, "error": str(exc), "summary": f"检测异常：{exc}"}
        return {"mode": mode, "summary": "检测器未就绪"}

    def _apply_color_highlight(self, clean_frame: np.ndarray, display_frame: np.ndarray) -> None:
        cid = self.color_highlight
        if cid not in COLOR_SPECS or not self._color_config:
            return
        cname, bgr = COLOR_SPECS[cid]
        mask = make_color_mask(clean_frame, cid, self._color_config, validate=False)
        # 将未命中区域压暗，命中区域用高对比边缘+原色高亮
        dimmed = (display_frame.astype(np.uint16) * 38 // 100).astype(np.uint8)
        hit = mask > 0
        dimmed[hit] = display_frame[hit]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        draw_color = (255, 255, 255) if cid == 5 else bgr
        cv2.drawContours(dimmed, contours, -1, draw_color, 2, cv2.LINE_AA)
        ratio = float(np.count_nonzero(hit)) * 100.0 / float(mask.size)
        cv2.rectangle(dimmed, (14, display_frame.shape[0] - 50), (430, display_frame.shape[0] - 14), (15, 20, 28), -1)
        cv2.putText(
            dimmed,
            f"HSV Mask #{cid} ({cname}) | Hit: {ratio:.2f}%",
            (24, display_frame.shape[0] - 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (90, 240, 255),
            2,
            cv2.LINE_AA,
        )
        np.copyto(display_frame, dimmed)

    def _record_bubble_pop(self, bubble: dict, now_s: float) -> None:
        if now_s - self._last_pop_s <= 1.6:
            self._bubble_combo += 1
        else:
            self._bubble_combo = 1
        self._last_pop_s = now_s
        pts = 10 * min(5, self._bubble_combo)
        self._bubble_score += pts
        self._pop_bursts.append(
            {
                "x": bubble["x"],
                "y": bubble["y"],
                "r": bubble["r"],
                "color": bubble["color"],
                "pts": pts,
                "t": now_s,
            }
        )

    def _compute_motion_mask_small(self, clean_frame: np.ndarray) -> tuple[np.ndarray, float, float]:
        """在 320x180 缩略图上高速计算帧间运动掩膜，单帧耗时 <0.8ms。"""
        h, w = clean_frame.shape[:2]
        sw, sh = 320, max(90, int(round(320 * h / max(1, w))))
        small = cv2.resize(clean_frame, (sw, sh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if self._prev_small_gray is None or self._prev_small_gray.shape != gray.shape:
            self._prev_small_gray = gray
            return np.zeros_like(gray), w / sw, h / sh
        diff = cv2.absdiff(gray, self._prev_small_gray)
        self._prev_small_gray = gray
        _, mask = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
        mask = cv2.dilate(mask, None, iterations=2)
        return mask, w / sw, h / sh

    def _apply_interactive_fx(self, clean_frame: np.ndarray, display_frame: np.ndarray, now_s: float) -> None:
        """执行摄像头真人实时体感互动（拍气泡游戏、运动侦测雷达、霓虹光绘、赛博轮廓）与鼠标点击波纹。"""
        dt = max(0.005, min(0.12, now_s - self._last_fx_tick_s))
        self._last_fx_tick_s = now_s
        h, w = display_frame.shape[:2]
        fx = self.interactive_fx

        if fx == "cyber_edge":
            gray = cv2.cvtColor(clean_frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 55, 145)
            edges = cv2.dilate(edges, None, iterations=1)
            neon = cv2.applyColorMap(edges, cv2.COLORMAP_COOL)
            neon[edges == 0] = 0
            dark_bg = (display_frame.astype(np.uint16) * 28 // 100).astype(np.uint8)
            cv2.add(dark_bg, neon, dst=display_frame)

        elif fx == "light_trail":
            motion_small, _, _ = self._compute_motion_mask_small(clean_frame)
            motion_full = cv2.resize(motion_small, (w, h), interpolation=cv2.INTER_NEAREST)
            hsv = cv2.cvtColor(clean_frame, cv2.COLOR_BGR2HSV)
            bright_or_vivid = (hsv[:, :, 2] > 185) | ((hsv[:, :, 1] > 135) & (hsv[:, :, 2] > 95))
            active = (motion_full > 0) & bright_or_vivid
            if self._trail_buffer is None or self._trail_buffer.shape != display_frame.shape:
                self._trail_buffer = np.zeros_like(display_frame)
            else:
                self._trail_buffer = (self._trail_buffer.astype(np.uint16) * 90 // 100).astype(np.uint8)
            boosted = cv2.convertScaleAbs(clean_frame, alpha=1.35, beta=25)
            self._trail_buffer[active] = boosted[active]
            cv2.add(display_frame, self._trail_buffer, dst=display_frame)
            cv2.rectangle(display_frame, (14, 14), (430, 50), (18, 22, 34), -1)
            cv2.putText(
                display_frame,
                "LIGHT TRAIL | Wave phone light or colorful object!",
                (24, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 180, 250),
                2,
                cv2.LINE_AA,
            )

        elif fx == "motion_radar":
            motion_small, sx, sy = self._compute_motion_mask_small(clean_frame)
            contours, _ = cv2.findContours(motion_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            moving_targets = 0
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 42:
                    continue
                moving_targets += 1
                rx, ry, rw, rh = cv2.boundingRect(cnt)
                x1, y1 = int(rx * sx), int(ry * sy)
                x2, y2 = int((rx + rw) * sx), int((ry + rh) * sy)
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 230, 255), 2, cv2.LINE_AA)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.drawMarker(display_frame, (cx, cy), (60, 255, 120), cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
                cv2.putText(
                    display_frame,
                    f"MOTION ({cx},{cy})",
                    (x1, max(24, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (0, 230, 255),
                    2,
                    cv2.LINE_AA,
                )
            energy = min(100.0, float(np.count_nonzero(motion_small)) * 100.0 / max(1, motion_small.size) * 4.0)
            cv2.rectangle(display_frame, (14, 14), (390, 54), (16, 22, 32), -1)
            cv2.putText(
                display_frame,
                f"MOTION RADAR | Targets: {moving_targets} | Energy: {energy:.0f}%",
                (24, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (80, 240, 255),
                2,
                cv2.LINE_AA,
            )

        elif fx == "bubble_pop":
            motion_small, sx, sy = self._compute_motion_mask_small(clean_frame)
            palette = [
                (255, 190, 60),
                (180, 105, 255),
                (95, 245, 160),
                (80, 180, 255),
                (130, 130, 255),
                (90, 235, 255),
            ]
            with self._lock:
                while len(self._bubbles) < 8:
                    r = random.randint(30, 48)
                    self._bubbles.append(
                        {
                            "x": float(random.randint(r + 40, max(r + 45, w - r - 40))),
                            "y": float(h + random.randint(10, 240)),
                            "vx": random.uniform(-38.0, 38.0),
                            "vy": random.uniform(-135.0, -75.0),
                            "r": r,
                            "color": random.choice(palette),
                        }
                    )
                alive_bubbles = []
                sh_m, sw_m = motion_small.shape[:2]
                for b in self._bubbles:
                    b["x"] += b["vx"] * dt
                    b["y"] += b["vy"] * dt
                    if b["x"] < b["r"] + 10 or b["x"] > w - b["r"] - 10:
                        b["vx"] *= -1.0
                    if b["y"] < -b["r"] - 10:
                        continue
                    # 检查球体范围内是否有手部/物体挥动
                    mx1 = max(0, int((b["x"] - b["r"] * 0.75) / sx))
                    mx2 = min(sw_m, int((b["x"] + b["r"] * 0.75) / sx) + 1)
                    my1 = max(0, int((b["y"] - b["r"] * 0.75) / sy))
                    my2 = min(sh_m, int((b["y"] + b["r"] * 0.75) / sy) + 1)
                    patch = motion_small[my1:my2, mx1:mx2]
                    if patch.size > 0 and np.count_nonzero(patch) >= max(6, int(patch.size * 0.16)):
                        self._record_bubble_pop(b, now_s)
                    else:
                        alive_bubbles.append(b)
                self._bubbles = alive_bubbles
                bubbles_snap = [dict(item) for item in self._bubbles]
                self._pop_bursts = [p for p in self._pop_bursts if now_s - p["t"] < 0.55]
                bursts_snap = list(self._pop_bursts)
                score = self._bubble_score
                combo = self._bubble_combo

            overlay_layer = display_frame.copy()
            for b in bubbles_snap:
                bx, by, br = int(round(b["x"])), int(round(b["y"])), int(b["r"])
                if 0 <= by < h + br:
                    cv2.circle(overlay_layer, (bx, by), br, b["color"], -1, cv2.LINE_AA)
            cv2.addWeighted(overlay_layer, 0.36, display_frame, 0.64, 0, dst=display_frame)
            for b in bubbles_snap:
                bx, by, br = int(round(b["x"])), int(round(b["y"])), int(b["r"])
                cv2.circle(display_frame, (bx, by), br, b["color"], 2, cv2.LINE_AA)
                cv2.circle(display_frame, (bx - br // 3, by - br // 3), max(4, br // 5), (255, 255, 255), -1, cv2.LINE_AA)

            for burst in bursts_snap:
                age = (now_s - burst["t"]) / 0.55
                rad = int(burst["r"] * (1.0 + 0.9 * age))
                bx, by = int(round(burst["x"])), int(round(burst["y"]))
                cv2.circle(display_frame, (bx, by), rad, burst["color"], max(1, int(3 * (1.0 - age))), cv2.LINE_AA)
                cv2.putText(
                    display_frame,
                    f"+{burst['pts']}",
                    (bx - 18, int(by - 28 * age)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (120, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.rectangle(display_frame, (14, 14), (510, 58), (16, 22, 34), -1)
            cv2.putText(
                display_frame,
                f"AR BUBBLE POP | Score: {score}  Combo: x{max(1, combo)}  (Wave hand or click!)",
                (24, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.54,
                (110, 245, 180),
                2,
                cv2.LINE_AA,
            )

        # 绘制鼠标远程点击波纹反馈（任何模式下点击都有实时视觉回馈）
        with self._lock:
            self._click_ripples = [r for r in self._click_ripples if now_s - r["t"] < 0.5]
            ripples = list(self._click_ripples)
        for rp in ripples:
            age = (now_s - rp["t"]) / 0.5
            rad = int(10 + 38 * age)
            cv2.circle(display_frame, (rp["x"], rp["y"]), rad, (90, 220, 255), max(1, int(3 * (1.0 - age))), cv2.LINE_AA)

    def _update_and_draw_tracker(
        self, clean_frame: np.ndarray, display_frame: np.ndarray, now_s: float
    ) -> None:
        with self._lock:
            pending = self._pending_tracker_init
        if pending is not None:
            x, y, w, h, algo = pending
            try:
                tracker, resolved_algo = create_opencv_tracker(algo)
                tracker.init(clean_frame, (x, y, w, h))
                with self._lock:
                    if self._pending_tracker_init == pending:
                        self._tracker = tracker
                        self._tracker_algo = resolved_algo
                        self._tracker_bbox = (x, y, w, h)
                        self._tracker_trail.clear()
                        self._tracker_trail.append((x + w // 2, y + h // 2, now_s))
                        self._tracker_speed_px_s = 0.0
                        self._tracker_lost_frames = 0
                        self._pending_tracker_init = None
            except Exception as exc:
                with self._lock:
                    if self._pending_tracker_init == pending:
                        self._pending_tracker_init = None
                print(f"[warn] 初始化目标跟踪失败：{exc}", flush=True)

        with self._lock:
            tracker = self._tracker
            algo_name = self._tracker_algo.upper()
        if tracker is None:
            return

        ok, raw_box = tracker.update(clean_frame)
        if ok and raw_box is not None:
            bx, by, bw, bh = (int(round(v)) for v in raw_box)
            cx, cy = bx + bw // 2, by + bh // 2
            with self._lock:
                self._tracker_lost_frames = 0
                self._tracker_bbox = (bx, by, bw, bh)
                if self._tracker_trail:
                    px_prev, py_prev, ts_prev = self._tracker_trail[-1]
                    dt = max(1e-3, now_s - ts_prev)
                    inst_speed = math.hypot(cx - px_prev, cy - py_prev) / dt
                    self._tracker_speed_px_s = 0.72 * self._tracker_speed_px_s + 0.28 * inst_speed
                self._tracker_trail.append((cx, cy, now_s))
                trail_snapshot = list(self._tracker_trail)
                speed = self._tracker_speed_px_s

            # 绘制渐变运动轨迹线
            for idx in range(1, len(trail_snapshot)):
                p1 = (trail_snapshot[idx - 1][0], trail_snapshot[idx - 1][1])
                p2 = (trail_snapshot[idx][0], trail_snapshot[idx][1])
                thickness = max(1, int(round(1 + 3 * idx / len(trail_snapshot))))
                cv2.line(display_frame, p1, p2, (255, 200, 40), thickness, cv2.LINE_AA)

            # 绘制四角锁定框与中心准星
            color = (60, 245, 130)
            cv2.rectangle(display_frame, (bx, by), (bx + bw, by + bh), (30, 120, 65), 1, cv2.LINE_AA)
            corner = max(10, min(26, min(bw, bh) // 3))
            for (x0, y0, dx, dy) in (
                (bx, by, 1, 1),
                (bx + bw, by, -1, 1),
                (bx, by + bh, 1, -1),
                (bx + bw, by + bh, -1, -1),
            ):
                cv2.line(display_frame, (x0, y0), (x0 + dx * corner, y0), color, 3, cv2.LINE_AA)
                cv2.line(display_frame, (x0, y0), (x0, y0 + dy * corner), color, 3, cv2.LINE_AA)
            cv2.drawMarker(display_frame, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)

            tag = f"LOCK [{algo_name}] ({cx},{cy}) {speed:.0f}px/s"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
            ty = by - 10 if by > 32 else by + bh + th + 12
            cv2.rectangle(display_frame, (bx, ty - th - 6), (bx + tw + 12, ty + 6), (16, 24, 20), -1)
            cv2.putText(display_frame, tag, (bx + 6, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 2, cv2.LINE_AA)
        else:
            with self._lock:
                self._tracker_lost_frames += 1
                lost_count = self._tracker_lost_frames
                last_box = self._tracker_bbox
            if last_box is not None:
                bx, by, bw, bh = last_box
                cv2.rectangle(display_frame, (bx, by), (bx + bw, by + bh), (0, 90, 255), 2, cv2.LINE_AA)
                cv2.putText(
                    display_frame,
                    f"TRACK LOST ({lost_count})",
                    (bx, max(26, by - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (0, 90, 255),
                    2,
                    cv2.LINE_AA,
                )

    def _obtain_raw_frame(self, now_s: float) -> tuple[np.ndarray, float, bool]:
        """获取最新原始帧：(frame, timestamp_s, is_real_or_demo_ready)。"""
        target_dev = self._resolve_target_camera()
        if target_dev == "demo":
            if self._grabber is not None:
                self._close_grabber()
            self._active_device_path = "demo"
            self._camera_connected = True
            self._camera_error = ""
            return render_demo_scene(self.target_width, self.target_height, now_s), now_s, True

        if target_dev is None:
            if self._grabber is not None:
                self._close_grabber()
            self._camera_error = "未检测到 USB 摄像头节点"
            return (
                render_waiting_scene(
                    self.target_width, self.target_height, self.requested_device, self._camera_error, now_s
                ),
                now_s,
                False,
            )

        if self._grabber is None or self._active_device_path != target_dev:
            if now_s < self._next_camera_retry_s:
                return (
                    render_waiting_scene(
                        self.target_width, self.target_height, target_dev, self._camera_error, now_s
                    ),
                    now_s,
                    False,
                )
            self._close_grabber()
            try:
                self._grabber = self._open_physical_camera(target_dev)
                self._active_device_path = target_dev
                self._camera_connected = True
                self._camera_error = ""
                print(f"[stream] 已连接摄像头：{target_dev}", flush=True)
            except Exception as exc:
                self._camera_error = str(exc)
                self._next_camera_retry_s = now_s + 1.0
                return (
                    render_waiting_scene(
                        self.target_width, self.target_height, target_dev, self._camera_error, now_s
                    ),
                    now_s,
                    False,
                )

        frame, captured_ts = self._grabber.read_latest(timeout_s=0.12)
        if frame is None:
            self._camera_error = self._grabber.error or "摄像头断开或读取超时"
            self._close_grabber()
            self._next_camera_retry_s = now_s + 1.0
            return (
                render_waiting_scene(
                    self.target_width, self.target_height, target_dev, self._camera_error, now_s
                ),
                now_s,
                False,
            )
        return frame, captured_ts, True

    def _loop(self) -> None:
        fps_window: deque[float] = deque(maxlen=60)
        frame_interval_target = 1.0 / max(5.0, self.target_fps)

        while not self._stopped:
            loop_start = time.monotonic()
            raw_frame, frame_ts, source_ready = self._obtain_raw_frame(loop_start)

            with self._lock:
                frozen = self.frozen
                frozen_frame = self._frozen_clean_frame
                undistort_on = self.undistort_enabled
                flip_h = self.flip_h
                flip_v = self.flip_v
                quality = self.jpeg_quality

            if frozen and frozen_frame is not None:
                clean_frame = frozen_frame.copy()
            else:
                if (
                    source_ready
                    and self._active_device_path != "demo"
                    and undistort_on
                    and self._calib is not None
                    and (raw_frame.shape[1], raw_frame.shape[0]) == self._calib[0]
                ):
                    clean_frame = cv2.remap(raw_frame, self._calib[1], self._calib[2], cv2.INTER_LINEAR)
                else:
                    clean_frame = raw_frame.copy()

                if flip_h and flip_v:
                    clean_frame = cv2.flip(clean_frame, -1)
                elif flip_h:
                    clean_frame = cv2.flip(clean_frame, 1)
                elif flip_v:
                    clean_frame = cv2.flip(clean_frame, 0)

            display_frame = clean_frame.copy()
            if source_ready or frozen:
                vision_info = self._apply_vision_overlay(display_frame, frame_ts)
                try:
                    self._apply_color_highlight(clean_frame, display_frame)
                    self._apply_interactive_fx(clean_frame, display_frame, loop_start)
                    self._update_and_draw_tracker(clean_frame, display_frame, loop_start)
                except Exception as exc:
                    print(f"[warn] 叠加绘制告警：{exc}", flush=True)
            else:
                vision_info = {"mode": self.vision_mode, "summary": "等待摄像头接入"}

            if frozen:
                cv2.rectangle(display_frame, (display_frame.shape[1] - 185, 14), (display_frame.shape[1] - 14, 50), (140, 65, 10), -1)
                cv2.putText(
                    display_frame,
                    "FROZEN FRAME",
                    (display_frame.shape[1] - 172, 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
                    (255, 240, 180),
                    2,
                    cv2.LINE_AA,
                )

            # 板载录像写入
            with self._lock:
                writer = self._writer
                if writer is not None:
                    expected_w, expected_h = self._frame_size
                    rec_frame = (
                        display_frame
                        if (display_frame.shape[1], display_frame.shape[0]) == (expected_w, expected_h)
                        else cv2.resize(display_frame, (expected_w, expected_h))
                    )
                    try:
                        writer.write(rec_frame)
                        self._recording_frames += 1
                    except Exception:
                        pass

            ok, encoded = cv2.imencode(
                ".jpg", display_frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
            )
            now_done = time.monotonic()
            fps_window.append(now_done)
            measured_fps = 0.0
            if len(fps_window) >= 2 and (fps_window[-1] - fps_window[0]) > 0:
                measured_fps = (len(fps_window) - 1) / (fps_window[-1] - fps_window[0])

            if ok:
                jpeg_bytes = encoded.tobytes()
                with self._lock:
                    self._latest_clean_frame = clean_frame
                    self._latest_display_frame = display_frame
                    self._frame_size = (clean_frame.shape[1], clean_frame.shape[0])
                    self._measured_fps = measured_fps
                    self._vision_telemetry = vision_info
                with self._frame_cond:
                    self._latest_jpeg = jpeg_bytes
                    self._frame_seq += 1
                    self._frame_cond.notify_all()

            # 无物理相机或处于虚拟源时按目标帧率节流，避免空转占满单核
            if not source_ready or self._active_device_path == "demo" or frozen:
                elapsed = time.monotonic() - loop_start
                sleep_s = frame_interval_target - elapsed
                if sleep_s > 0.002:
                    time.sleep(sleep_s)

    def wait_next_jpeg(self, last_seq: int, timeout_s: float = 0.5) -> tuple[bytes, int]:
        with self._frame_cond:
            if self._frame_seq == last_seq and not self._stopped:
                self._frame_cond.wait(timeout=timeout_s)
            return self._latest_jpeg, self._frame_seq

    def get_status(self) -> dict:
        with self._lock:
            rec_active = self._writer is not None
            rec_name = self._recording_path.name if self._recording_path else None
            rec_sec = (
                round(time.monotonic() - self._recording_started_s, 1)
                if rec_active
                else 0.0
            )
            rec_size = (
                self._recording_path.stat().st_size
                if (rec_active and self._recording_path and self._recording_path.exists())
                else 0
            )
            tracker_active = self._tracker is not None
            bbox = list(self._tracker_bbox) if self._tracker_bbox else None
            return {
                "connected": self._camera_connected,
                "requested_device": self.requested_device,
                "active_device": self._active_device_path or "waiting",
                "camera_error": self._camera_error,
                "width": self._frame_size[0],
                "height": self._frame_size[1],
                "fps": round(self._measured_fps, 1),
                "jpeg_quality": self.jpeg_quality,
                "vision_mode": self.vision_mode,
                "undistort_enabled": self.undistort_enabled,
                "flip_h": self.flip_h,
                "flip_v": self.flip_v,
                "frozen": self.frozen,
                "color_highlight": self.color_highlight,
                "interactive_fx": self.interactive_fx,
                "fx_score": self._bubble_score,
                "fx_combo": self._bubble_combo,
                "vision": dict(self._vision_telemetry),
                "tracker": {
                    "active": tracker_active,
                    "algorithm": self._tracker_algo,
                    "bbox": bbox,
                    "speed_px_s": round(self._tracker_speed_px_s, 1),
                    "lost_frames": self._tracker_lost_frames,
                },
                "recording": {
                    "active": rec_active,
                    "filename": rec_name,
                    "seconds": rec_sec,
                    "size_bytes": rec_size,
                    "frames": self._recording_frames,
                },
                "host_ips": self._host_ips,
            }

    def close(self) -> None:
        self._stopped = True
        with self._frame_cond:
            self._frame_cond.notify_all()
        self.stop_recording()
        self._worker.join(timeout=1.5)
        with self._lock:
            self._close_grabber()


class StreamHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], hub: VisionStreamHub):
        super().__init__(server_address, StreamRequestHandler)
        self.hub = hub


class StreamRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        super().setup()
        # 关闭 Nagle 算法，消除局域网小帧缓冲引起的 40ms 额外延迟
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def log_message(self, fmt: str, *args) -> None:
        # 屏蔽高频 /api/status 与 /api/pixel 刷屏，只记录关键错误或首次页面加载
        if self.path.startswith(("/api/status", "/api/pixel", "/stream.mjpg")):
            return
        super().log_message(fmt, *args)

    @property
    def hub(self) -> VisionStreamHub:
        return self.server.hub  # type: ignore[attr-defined]

    def _send_json(self, payload: object, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        if length > 65536:
            raise ValueError("请求体过大")
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON 请求体必须是对象")
        return parsed

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path
        query = parse_qs(parsed.query)

        try:
            if route in ("/", "/index.html"):
                html_path = WEB_UI_DIR / "index.html"
                if not html_path.is_file():
                    self._send_json({"error": "找不到前端页面 web_ui/index.html"}, HTTPStatus.NOT_FOUND)
                    return
                data = html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return

            if route == "/stream.mjpg":
                is_embed = query.get("embed", ["0"])[0] == "1"
                fetch_dest = (self.headers.get("Sec-Fetch-Dest") or "").lower()
                fetch_mode = (self.headers.get("Sec-Fetch-Mode") or "").lower()
                accept = (self.headers.get("Accept") or "").lower()
                if not is_embed and (
                    fetch_dest == "document"
                    or fetch_mode == "navigate"
                    or ("text/html" in accept and not accept.startswith("image/"))
                ):
                    self.send_response(HTTPStatus.FOUND)
                    self.send_header("Location", "/")
                    self.end_headers()
                    return
                self._handle_mjpeg_stream()
                return

            if route == "/api/status":
                self._send_json(self.hub.get_status())
                return

            if route == "/api/cameras":
                self._send_json({"cameras": self.hub.list_cameras(), "status": self.hub.get_status()})
                return

            if route == "/api/pixel":
                x = float(query.get("x", ["0"])[0])
                y = float(query.get("y", ["0"])[0])
                self._send_json(self.hub.inspect_pixel(int(round(x)), int(round(y))))
                return

            if route == "/api/camera/controls":
                self._send_json(self.hub.get_camera_controls_state())
                return

            if route == "/api/snapshot":
                clean = query.get("mode", ["overlay"])[0] == "clean"
                png_bytes, filename = self.hub.get_snapshot_png(clean=clean)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Content-Length", str(len(png_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(png_bytes)
                return

            if route == "/api/recordings":
                self._send_json({"recordings": self.hub.list_recordings()})
                return

            if route.startswith("/api/recordings/"):
                name = unquote(route.removeprefix("/api/recordings/"))
                if not SAFE_FILENAME_RE.fullmatch(name):
                    self._send_json({"error": "非法文件名"}, HTTPStatus.BAD_REQUEST)
                    return
                file_path = (RECORDINGS_DIR / name).resolve()
                if file_path.parent != RECORDINGS_DIR.resolve() or not file_path.is_file():
                    self._send_json({"error": "录像文件不存在"}, HTTPStatus.NOT_FOUND)
                    return
                size = file_path.stat().st_size
                mime = "video/mp4" if name.endswith(".mp4") else "video/x-msvideo"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Disposition", f'attachment; filename="{name}"')
                self.send_header("Content-Length", str(size))
                self.end_headers()
                with file_path.open("rb") as fh:
                    while chunk := fh.read(131072):
                        self.wfile.write(chunk)
                return

            self._send_json({"error": f"未知路径：{route}"}, HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def do_POST(self) -> None:
        route = urlparse(self.path).path
        try:
            body = self._read_json_body()
            if route == "/api/camera/select":
                self._send_json(self.hub.select_camera(str(body.get("device", "auto"))))
                return
            if route == "/api/settings":
                self._send_json(self.hub.update_settings(body))
                return
            if route == "/api/tracker/start":
                self._send_json(
                    self.hub.start_tracker(
                        int(body["x"]),
                        int(body["y"]),
                        int(body["w"]),
                        int(body["h"]),
                        str(body.get("algorithm", "csrt")),
                    )
                )
                return
            if route == "/api/tracker/stop":
                self._send_json(self.hub.stop_tracker())
                return
            if route == "/api/camera/controls":
                controls = body.get("controls", {})
                if not isinstance(controls, dict):
                    raise ValueError("controls 必须是对象")
                self._send_json(
                    self.hub.apply_v4l2_controls(
                        controls,
                        save=bool(body.get("save", False)),
                        auto=bool(body.get("auto", False)),
                    )
                )
                return
            if route == "/api/record/start":
                self._send_json(self.hub.start_recording())
                return
            if route == "/api/record/stop":
                self._send_json(self.hub.stop_recording())
                return
            if route == "/api/vision/reload":
                self.hub.reload_color_thresholds()
                self._send_json({"ok": True, "status": self.hub.get_status()})
                return
            if route == "/api/fx/click":
                self._send_json(self.hub.trigger_fx_click(int(body["x"]), int(body["y"])))
                return
            if route == "/api/fx/reset":
                self._send_json(self.hub.reset_fx_score())
                return
            self._send_json({"error": f"未知接口：{route}"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def do_DELETE(self) -> None:
        route = urlparse(self.path).path
        try:
            if route.startswith("/api/recordings/"):
                name = unquote(route.removeprefix("/api/recordings/"))
                self.hub.delete_recording(name)
                self._send_json({"ok": True, "recordings": self.hub.list_recordings()})
                return
            self._send_json({"error": f"未知接口：{route}"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def _handle_mjpeg_stream(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()

        seq = 0
        try:
            while not self.hub._stopped:
                jpeg, next_seq = self.hub.wait_next_jpeg(seq, timeout_s=0.6)
                if not jpeg or next_seq == seq:
                    continue
                seq = next_seq
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                )
                self.wfile.write(header)
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="鲁班猫实时网页视频回传与交互式视觉控制台")
    parser.add_argument("--host", default="0.0.0.0", help="HTTP 监听地址（默认 0.0.0.0 允许局域网电脑访问）")
    parser.add_argument("--port", type=int, default=8080, help="HTTP 监听端口（默认 8080）")
    parser.add_argument(
        "--device",
        default="auto",
        help="摄像头选择：auto=自动发现USB相机，demo=虚拟演练画面，或指定 /dev/videoX",
    )
    parser.add_argument("--width", type=int, default=1280, help="请求采集宽度")
    parser.add_argument("--height", type=int, default=720, help="请求采集高度")
    parser.add_argument("--fps", type=float, default=30.0, help="请求采集帧率")
    parser.add_argument("--jpeg-quality", type=int, default=82, help="MJPEG 编码画质 (35~95)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    hub = VisionStreamHub(
        device=args.device,
        width=args.width,
        height=args.height,
        fps=args.fps,
        jpeg_quality=args.jpeg_quality,
    )
    server = StreamHTTPServer((args.host, args.port), hub)
    ips = detect_host_ips()
    print("=" * 66, flush=True)
    print("  鲁班猫摄像头网页实时回传与视觉交互控制台已启动！", flush=True)
    for ip in ips:
        print(f"  电脑浏览器访问:  http://{ip}:{args.port}", flush=True)
        print(f"  OpenCV直接拉流:  http://{ip}:{args.port}/stream.mjpg", flush=True)
    print("  按 Ctrl + C 停止服务。", flush=True)
    print("=" * 66, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭视频回传服务……", flush=True)
    finally:
        server.server_close()
        hub.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
