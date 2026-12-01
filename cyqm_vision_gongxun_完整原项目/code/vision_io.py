#!/usr/bin/env python3
"""最新帧无积压采集器与副 USB 摄像头后台扫码器。

1. ``LatestFrameGrabber``：后台线程实时排空 V4L2 缓冲并打上真实到帧单调时间戳，
   主循环始终拿到最新一帧，避免处理耗时波动引发旧帧堆积和测速失真。
2. ``SecondaryQrScanner``：自动发现除主视觉相机以外的第二颗 USB 摄像头（支持热插拔），
   后台独立扫码并通过主程序同一个串口句柄发送，彻底避免双进程抢相机、抢串口。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import re
import struct
import threading
import time

import cv2


VIDIOC_QUERYCAP = 0x80685600
V4L2_CAP_DEVICE_CAPS = 0x80000000
V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_VIDEO_CAPTURE_MPLANE = 0x00001000
V4L2_CAP_STREAMING = 0x04000000

CONTINUOUS_TASK_RE = re.compile(r"^[1-6]{3}[1-3]{3}[1-6]{3}[1-3]{3}$")


def normalise_qr_task_text(text: str) -> str:
    """若二维码内容是紧凑12位任务码，规范化为 ddd+ddd+ddd+ddd；其余内容原样保留。"""

    stripped = text.strip()
    if CONTINUOUS_TASK_RE.fullmatch(stripped):
        return "+".join(stripped[i:i + 3] for i in range(0, 12, 3))
    return text


class LatestFrameGrabber:
    """包装已打开的 VideoCapture，始终向消费端提供最新一帧及其真实采集时间戳。"""

    def __init__(self, capture: cv2.VideoCapture):
        self._capture = capture
        self._condition = threading.Condition()
        self._latest_frame = None
        self._latest_timestamp_s = 0.0
        self._frame_seq = 0
        self._consumed_seq = 0
        self._failed = False
        self._error = ""
        self._stopped = False
        self._thread = threading.Thread(
            target=self._reader_loop, name="LatestFrameGrabber", daemon=True
        )
        self._thread.start()

    @property
    def error(self) -> str:
        with self._condition:
            return self._error

    def _reader_loop(self) -> None:
        consecutive_failures = 0
        while True:
            with self._condition:
                if self._stopped:
                    return
            try:
                ok, frame = self._capture.read()
                captured_at_s = time.monotonic()
            except (OSError, cv2.error) as exc:
                with self._condition:
                    self._failed = True
                    self._error = str(exc)
                    self._condition.notify_all()
                return

            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    with self._condition:
                        self._failed = True
                        self._error = "采集过程中摄像头连续读取失败"
                        self._condition.notify_all()
                    return
                time.sleep(0.005)
                continue

            consecutive_failures = 0
            with self._condition:
                if self._stopped:
                    return
                self._latest_frame = frame
                self._latest_timestamp_s = captured_at_s
                self._frame_seq += 1
                self._condition.notify_all()

    def read_latest(
        self, timeout_s: float = 0.15
    ) -> tuple[object | None, float]:
        """等待并返回尚未消费的最新一帧及其真实到帧时间戳。"""

        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._condition:
            while (
                not self._stopped
                and not self._failed
                and self._frame_seq == self._consumed_seq
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._condition.wait(timeout=remaining)

            if self._failed or self._stopped:
                return None, time.monotonic()
            if self._frame_seq == self._consumed_seq or self._latest_frame is None:
                return None, time.monotonic()
            self._consumed_seq = self._frame_seq
            return self._latest_frame, self._latest_timestamp_s

    def close(self) -> None:
        with self._condition:
            if self._stopped:
                return
            self._stopped = True
            self._condition.notify_all()
        self._thread.join(timeout=1.0)
        try:
            self._capture.release()
        except (OSError, cv2.error):
            pass


@dataclass(frozen=True)
class UsbCaptureNode:
    path: str
    real_path: str
    name: str


def list_usb_capture_nodes() -> list[UsbCaptureNode]:
    """枚举当前系统上所有具备视频流采集能力的 USB 摄像头节点。"""

    v4l_root = Path("/sys/class/video4linux")
    if not v4l_root.is_dir():
        return []
    nodes = sorted(
        (item for item in v4l_root.glob("video*") if item.name[5:].isdigit()),
        key=lambda item: int(item.name[5:]),
    )
    results: list[UsbCaptureNode] = []
    for node in nodes:
        dev_path = f"/dev/{node.name}"
        try:
            real_sys = node.resolve()
            is_usb = any(part.startswith("usb") for part in real_sys.parts)
            card_name = (node / "name").read_text(encoding="utf-8", errors="replace").strip()
            with open(dev_path, "rb", buffering=0) as handle:
                buf = bytearray(104)
                fcntl.ioctl(handle.fileno(), VIDIOC_QUERYCAP, buf, True)
            driver, card, bus, _, caps, device_caps, *_ = struct.unpack(
                "=16s32s32sIII3I", buf
            )
            is_usb = (
                is_usb
                or driver.rstrip(b"\0") == b"uvcvideo"
                or bus.startswith(b"usb")
            )
            card_text = card.split(b"\0", 1)[0].decode("utf-8", errors="replace").strip()
            if card_text:
                card_name = card_text
            effective_caps = device_caps if (caps & V4L2_CAP_DEVICE_CAPS) else caps
            can_capture = bool(
                effective_caps & (V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_VIDEO_CAPTURE_MPLANE)
            ) and bool(effective_caps & V4L2_CAP_STREAMING)
            if is_usb and can_capture:
                results.append(
                    UsbCaptureNode(
                        path=dev_path,
                        real_path=os.path.realpath(dev_path),
                        name=card_name,
                    )
                )
        except OSError:
            continue
    return results


def find_secondary_usb_camera(primary_device: str) -> str | None:
    """返回除主视觉相机以外的第一颗可用 USB 扫码摄像头路径；仅单摄时返回 None。"""

    primary_real = os.path.realpath(str(primary_device))
    for node in list_usb_capture_nodes():
        if node.real_path != primary_real and node.path != str(primary_device):
            return node.path
    return None


class SecondaryQrScanner:
    """后台副 USB 摄像头扫码服务（支持热插拔，单摄时零开销休眠）。"""

    def __init__(
        self,
        *,
        primary_device: str,
        qr_device: str = "auto",
        cooldown_s: float = 2.0,
        rescan_interval_s: float = 3.0,
    ):
        self.primary_device = str(primary_device)
        self.qr_device = str(qr_device).strip()
        self.cooldown_s = float(cooldown_s)
        self.rescan_interval_s = float(rescan_interval_s)
        self._lock = threading.Lock()
        self._pending: deque[tuple[str, int]] = deque(maxlen=16)
        self._recent: dict[str, float] = {}
        self._active_device: str | None = None
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None

        if self.qr_device.lower() not in ("none", "off", "disable", "disabled", ""):
            self._thread = threading.Thread(
                target=self._worker_loop, name="SecondaryQrScanner", daemon=True
            )
            self._thread.start()

    @property
    def status(self) -> str:
        if self._thread is None:
            return "OFF"
        with self._lock:
            return f"ACTIVE({self._active_device})" if self._active_device else "STANDBY"

    @staticmethod
    def _build_decoder():
        try:
            from pyzbar.pyzbar import decode as pyzbar_decode

            def _decode_pyzbar(frame) -> list[str]:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
                texts: list[str] = []
                for sym in pyzbar_decode(gray):
                    for enc in ("utf-8", "gb18030"):
                        try:
                            texts.append(sym.data.decode(enc))
                            break
                        except UnicodeDecodeError:
                            continue
                return texts

            return _decode_pyzbar
        except (ImportError, OSError):
            detector = cv2.QRCodeDetector()

            def _decode_opencv(frame) -> list[str]:
                ok, decoded_info, _, _ = detector.detectAndDecodeMulti(frame)
                if not ok or not decoded_info:
                    single, _, _ = detector.detectAndDecode(frame)
                    return [single] if single else []
                return [item for item in decoded_info if item]

            return _decode_opencv

    def _resolve_target_device(self) -> str | None:
        if self.qr_device.lower() == "auto":
            return find_secondary_usb_camera(self.primary_device)
        target = (
            f"/dev/video{int(self.qr_device)}"
            if self.qr_device.isdigit()
            else self.qr_device
        )
        if os.path.realpath(target) == os.path.realpath(self.primary_device):
            return None
        return target if Path(target).exists() else None

    def _enqueue_scanned_text(self, raw_text: str) -> None:
        normalized = normalise_qr_task_text(raw_text)
        if not normalized:
            return
        now = time.monotonic()
        with self._lock:
            self._recent = {
                k: ts for k, ts in self._recent.items() if now - ts < self.cooldown_s
            }
            if self.cooldown_s > 0.0 and normalized in self._recent:
                return
            self._recent[normalized] = now
            self._pending.append((normalized, 0))

    def poll_codes(self) -> list[tuple[str, int]]:
        with self._lock:
            items = list(self._pending)
            self._pending.clear()
            return items

    def requeue_for_retry(self, text: str, attempt: int, max_retries: int = 3) -> None:
        if attempt + 1 > max_retries:
            return
        with self._lock:
            self._pending.appendleft((text, attempt + 1))

    def _worker_loop(self) -> None:
        decode_fn = self._build_decoder()
        while not self._stopped.is_set():
            device = self._resolve_target_device()
            if device is None:
                self._stopped.wait(self.rescan_interval_s)
                continue

            capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
            if not capture.isOpened():
                capture.release()
                self._stopped.wait(self.rescan_interval_s)
                continue

            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            capture.set(cv2.CAP_PROP_FPS, 30)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            with self._lock:
                self._active_device = device
            print(f"Secondary QR camera connected: {device} (640x480 MJPG)", flush=True)

            failures = 0
            try:
                while not self._stopped.is_set():
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        failures += 1
                        if failures >= 15:
                            print(f"Secondary QR camera disconnected: {device}", flush=True)
                            break
                        self._stopped.wait(0.05)
                        continue
                    failures = 0
                    try:
                        texts = decode_fn(frame)
                    except cv2.error:
                        texts = []
                    for item in texts:
                        self._enqueue_scanned_text(item)
            finally:
                with self._lock:
                    self._active_device = None
                try:
                    capture.release()
                except (OSError, cv2.error):
                    pass
            self._stopped.wait(1.0)

    def close(self) -> None:
        self._stopped.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
