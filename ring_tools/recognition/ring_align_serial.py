#!/usr/bin/env python3
"""统一视觉对准程序：黑线水平摆正 + YOLO 2 号圆标（蓝/红十字）中心对准。

工作流程（配合 F407 底盘 CAL 4/4 RING ALIGN 一键两阶段）：
1. 黑线水平检测（方向黑帽 1x19 + 霍夫长线 + Huber 拟合）：
   只求黑线左右两端的高度差（倾角 angle_deg），供底盘阶段 1 原地转正至左右端点水平；
2. YOLO11n NPU 检测 2 号圆标（ring_2）+ 椭圆精修圆心：
   蓝十字（检测框中心）粗拉回，红十字（精修圆心）精停准，供底盘阶段 2 纯平移（vx + vy）
   将屏幕中心 (640, 360) 送到 2 号圆环中心。

串口协议（直接复用 F407 vision_uart.c 现有的 11 字节 0x03 帧）：
    CC 03 X_L X_H Y_L Y_H ANG(float32 LE) DD
字段编码：
    - X, Y : 2 号圆标坐标（1280x720）
        * X == 0              : 未检测到 2 号圆标
        * 1 <= X < 10000      : 红十字精修圆心，真实坐标 = (X, Y)
        * X >= 10000          : 蓝十字粗框中心，真实坐标 = (X - 10000, Y)
    - ANG  : 黑线水平倾角（度，左右端点在同一水平线时为 0.0°）
        * |ANG| <= 90.0       : 黑线有效倾角
        * ANG = 999.0         : 未检测到黑线

快捷键（桌面窗口模式）：
    + / -   : 调低 / 调高黑线黑帽阈值（默认 24）
    T       : 切换串口连续发送 / 等待命令
    P       : 开关终端坐标打印
    Q / Esc : 退出
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
import sys
import time

import cv2
import numpy as np
import serial

import ring_recognize as rr


DEFAULT_SERIAL_DEVICE = "/dev/ttyS9"
DEFAULT_SERIAL_BAUD = 115200
WINDOW_NAME = "Line Level + Ring 2 Alignment"
BLUE_X_OFFSET = 10000
INVALID_LINE_ANGLE = 999.0


@dataclass
class LineLevelResult:
    detected: bool
    angle_deg: float
    dy_lr_px: float
    span_px: float
    center_y_px: float
    endpoints: tuple[tuple[int, int], tuple[int, int]] | None


@dataclass
class TrackedRingTarget:
    detected: bool
    center_valid: bool  # True = 红十字精修圆心, False = 蓝十字框中心
    x_px: float
    y_px: float
    confidence: float


class HorizontalLineLevelDetector:
    """只检测水平细黑线的左右端点水平度（倾角），彻底过滤圆环与阴影干扰。"""

    def __init__(
        self,
        *,
        bh_thresh: int = 24,
        s_max: int = 110,
        max_angle_deg: float = 60.0,
        min_span_px: float = 260.0,
        min_continuity: float = 0.65,
        max_empty_gap_px: float = 90.0,
        ema_alpha: float = 0.60,
        detect_scale: float = 0.5,
    ):
        self.bh_thresh = int(bh_thresh)
        self.s_max = int(s_max)
        self.max_angle_deg = float(max_angle_deg)
        self.min_span_px = float(min_span_px)
        self.min_continuity = float(min_continuity)
        self.max_empty_gap_px = float(max_empty_gap_px)
        self.ema_alpha = float(ema_alpha)
        self.detect_scale = max(0.25, min(1.0, float(detect_scale)))

        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        bh_h = max(5, int(round(19 * self.detect_scale)) | 1)
        br_w = max(3, int(round(9 * self.detect_scale)) | 1)
        self._bh_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, bh_h))
        self._bridge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (br_w, 1))
        self._smooth_y: float | None = None
        self._smooth_ang: float | None = None

    def reset(self) -> None:
        self._smooth_y = None
        self._smooth_ang = None

    def detect(self, frame_bgr: np.ndarray) -> LineLevelResult:
        h, w = frame_bgr.shape[:2]
        x0 = int(round(w * 0.05))
        y0 = int(round(h * 0.08))
        x1 = int(round(w * 0.95))
        y1 = int(round(h * 0.92))
        roi_bgr = frame_bgr[y0:y1, x0:x1]
        s = self.detect_scale
        if s < 0.999:
            roi_proc = cv2.resize(
                roi_bgr,
                (max(32, int(round((x1 - x0) * s))), max(32, int(round((y1 - y0) * s)))),
                interpolation=cv2.INTER_AREA,
            )
            inv_s = (x1 - x0) / float(roi_proc.shape[1])
            inv_sy = (y1 - y0) / float(roi_proc.shape[0])
        else:
            roi_proc = roi_bgr
            inv_s = 1.0
            inv_sy = 1.0
        roi_w = roi_proc.shape[1]

        gray = cv2.cvtColor(roi_proc, cv2.COLOR_BGR2GRAY)
        gray = self._clahe.apply(gray)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, self._bh_kernel)

        sat = cv2.cvtColor(roi_proc, cv2.COLOR_BGR2HSV)[:, :, 1]
        mask = np.zeros_like(gray)
        mask[(blackhat >= self.bh_thresh) & (sat <= self.s_max)] = 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._bridge_kernel)

        raw_lines = cv2.HoughLinesP(
            mask,
            rho=1.0,
            theta=math.pi / 180.0,
            threshold=max(20, int(round(80 * s))),
            minLineLength=max(30, int(round(150 * s))),
            maxLineGap=max(4, int(round(12 * s))),
        )

        ref_mid = roi_w * 0.5
        min_seg_len = 60.0 * s
        intercept_tol = 18.0 * s
        min_span_s = self.min_span_px * s
        max_gap_s = self.max_empty_gap_px * s
        segments: list[tuple[float, float, float, float, float, float, float]] = []
        if raw_lines is not None:
            for item in raw_lines.reshape(-1, 4):
                sx1, sy1, sx2, sy2 = (float(v) for v in item)
                dx = sx2 - sx1
                dy = sy2 - sy1
                seg_len = math.hypot(dx, dy)
                if seg_len < min_seg_len:
                    continue
                if dx < 0.0:
                    sx1, sy1, sx2, sy2 = sx2, sy2, sx1, sy1
                    dx, dy = -dx, -dy
                ang = math.degrees(math.atan2(dy, dx))
                if abs(ang) > self.max_angle_deg:
                    continue
                slope = dy / max(1e-4, dx)
                intercept = sy1 + (ref_mid - sx1) * slope
                segments.append((sx1, sy1, sx2, sy2, ang, intercept, seg_len))

        segments.sort(key=lambda seg: seg[6], reverse=True)
        clusters: list[dict] = []
        for seg in segments:
            _, _, _, _, ang, intercept, seg_len = seg
            matched = None
            for cl in clusters:
                if abs(ang - cl["ang"]) <= 4.5 and abs(intercept - cl["intercept"]) <= intercept_tol:
                    matched = cl
                    break
            if matched is None:
                clusters.append({"ang": ang, "intercept": intercept, "weight": seg_len, "segs": [seg]})
            else:
                w_old = matched["weight"]
                w_new = w_old + seg_len
                matched["ang"] = (matched["ang"] * w_old + ang * seg_len) / w_new
                matched["intercept"] = (matched["intercept"] * w_old + intercept * seg_len) / w_new
                matched["weight"] = w_new
                matched["segs"].append(seg)

        ys_all, xs_all = np.nonzero(mask)
        xs_f = xs_all.astype(np.float32)
        ys_f = ys_all.astype(np.float32)

        valid_candidates: list[dict] = []
        min_pts = max(35, int(round(100 * s)))
        for cl in clusters:
            segs = cl["segs"]
            min_s = min(min(sg[0], sg[2]) for sg in segs)
            max_s = max(max(sg[0], sg[2]) for sg in segs)
            cos0 = max(0.4, abs(math.cos(math.radians(cl["ang"]))))
            if ((max_s - min_s) / cos0) < min_span_s or xs_f.size < max(30, int(round(80 * s))):
                continue

            slope0 = math.tan(math.radians(cl["ang"]))
            pred_y = cl["intercept"] + (xs_f - ref_mid) * slope0
            band_half_y = max(3.0, 6.0 * s) / cos0
            margin_x = 20.0 * s
            band = (
                (np.abs(ys_f - pred_y) <= band_half_y)
                & (xs_f >= min_s - margin_x)
                & (xs_f <= max_s + margin_x)
            )
            bx = xs_f[band]
            by = ys_f[band]
            if bx.size < min_pts:
                continue

            pts = np.column_stack((bx, by)).reshape(-1, 1, 2)
            vx, vy, lx0, ly0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(-1)
            vx, vy, lx0, ly0 = float(vx), float(vy), float(lx0), float(ly0)
            if vx < 0.0:
                vx, vy = -vx, -vy
            angle_deg = math.degrees(math.atan2(vy * inv_sy, vx * inv_s))
            if abs(angle_deg) > self.max_angle_deg:
                continue

            slope = vy / max(1e-5, vx)
            uniq_cols = np.unique(bx.astype(np.int32))
            x_span = float(uniq_cols[-1] - uniq_cols[0] + 1) if uniq_cols.size >= 2 else 0.0
            cos_fit = max(0.4, abs(math.cos(math.radians(angle_deg))))
            true_span = x_span / cos_fit
            continuity = float(uniq_cols.size) / max(1.0, x_span)
            max_gap = float(np.max(np.diff(uniq_cols))) if uniq_cols.size >= 2 else x_span
            if (
                true_span < min_span_s
                or continuity < self.min_continuity
                or max_gap > max_gap_s
            ):
                continue

            cy = (ly0 + (ref_mid - lx0) * slope) * inv_sy + y0
            p1x = int(round(uniq_cols[0] * inv_s + x0))
            p2x = int(round(uniq_cols[-1] * inv_s + x0))
            p1y = int(round((ly0 + (uniq_cols[0] - lx0) * slope) * inv_sy + y0))
            p2y = int(round((ly0 + (uniq_cols[-1] - lx0) * slope) * inv_sy + y0))

            true_span_full = true_span * inv_s
            dup = False
            for prev in valid_candidates:
                if abs(cy - prev["cy"]) < 24.0:
                    if true_span_full * continuity > prev["span"] * prev["continuity"]:
                        prev.update({
                            "cy": cy, "ang": angle_deg, "span": true_span_full,
                            "continuity": continuity, "endpoints": ((p1x, p1y), (p2x, p2y)),
                        })
                    dup = True
                    break
            if not dup:
                valid_candidates.append({
                    "cy": cy,
                    "ang": angle_deg,
                    "span": true_span_full,
                    "continuity": continuity,
                    "endpoints": ((p1x, p1y), (p2x, p2y)),
                })

        if not valid_candidates:
            self.reset()
            return LineLevelResult(False, INVALID_LINE_ANGLE, 0.0, 0.0, 0.0, None)

        if self._smooth_y is not None and len(valid_candidates) > 1:
            tracked = [c for c in valid_candidates if abs(c["cy"] - self._smooth_y) <= 45.0]
            if tracked:
                valid_candidates = tracked

        # 优先选最上方（最靠近场地边线）且足够长的完整黑线
        best_score = max(c["span"] * c["continuity"] for c in valid_candidates)
        strong_candidates = [
            c for c in valid_candidates
            if (c["span"] * c["continuity"]) >= 0.75 * best_score
        ]
        chosen = min(strong_candidates, key=lambda c: c["cy"])
        raw_y = chosen["cy"]
        raw_ang = chosen["ang"]

        if self._smooth_y is None or abs(raw_y - self._smooth_y) > 45.0:
            self._smooth_y = raw_y
            self._smooth_ang = raw_ang
        else:
            a = self.ema_alpha
            self._smooth_y = a * raw_y + (1.0 - a) * self._smooth_y
            self._smooth_ang = a * raw_ang + (1.0 - a) * self._smooth_ang

        # 用平滑后的角度和中心重建整段左右端点显示
        (p1x, _), (p2x, _) = chosen["endpoints"]
        mid_x = w * 0.5
        tan_s = math.tan(math.radians(self._smooth_ang))
        y_left = int(round(self._smooth_y + (p1x - mid_x) * tan_s))
        y_right = int(round(self._smooth_y + (p2x - mid_x) * tan_s))
        dy_lr = float(y_right - y_left)

        return LineLevelResult(
            detected=True,
            angle_deg=float(self._smooth_ang),
            dy_lr_px=dy_lr,
            span_px=float(chosen["span"]),
            center_y_px=float(self._smooth_y),
            endpoints=((p1x, y_left), (p2x, y_right)),
        )


class RingTargetTracker:
    """从 YOLO 检测列表中择优选择 2 号圆标（红十字优先、蓝十字兜底）并做低延迟平滑。"""

    def __init__(self, ema_alpha: float = 0.65, jump_reset_px: float = 45.0):
        self.ema_alpha = float(ema_alpha)
        self.jump_reset_px = float(jump_reset_px)
        self._sx: float | None = None
        self._sy: float | None = None
        self._prev_valid: bool | None = None

    def reset(self) -> None:
        self._sx = None
        self._sy = None
        self._prev_valid = None

    def update(self, detections: list[dict], frame_w: int, frame_h: int) -> TrackedRingTarget:
        if not detections:
            self.reset()
            return TrackedRingTarget(False, False, frame_w / 2.0, frame_h / 2.0, 0.0)

        cx0 = frame_w / 2.0
        cy0 = frame_h / 2.0

        def rank_key(det: dict) -> tuple[int, float, float]:
            pt = det["center"] if det["center_valid"] else det["box_center"]
            dist = math.hypot(pt[0] - cx0, pt[1] - cy0)
            return (1 if det["center_valid"] else 0, float(det["confidence"]), -dist)

        best = max(detections, key=rank_key)
        valid = bool(best["center_valid"])
        raw_x, raw_y = best["center"] if valid else best["box_center"]
        raw_x, raw_y = float(raw_x), float(raw_y)

        if (
            self._sx is None
            or self._sy is None
            or self._prev_valid != valid
            or math.hypot(raw_x - self._sx, raw_y - self._sy) > self.jump_reset_px
        ):
            self._sx = raw_x
            self._sy = raw_y
        else:
            a = self.ema_alpha
            self._sx = a * raw_x + (1.0 - a) * self._sx
            self._sy = a * raw_y + (1.0 - a) * self._sy
        self._prev_valid = valid

        return TrackedRingTarget(True, valid, self._sx, self._sy, float(best["confidence"]))


class UnifiedSerialLink:
    """复用 F407 vision_uart.c 现有的 11 字节 CC 03 X Y ANG DD 帧收发链路。"""

    def __init__(
        self,
        device: str = DEFAULT_SERIAL_DEVICE,
        baudrate: int = DEFAULT_SERIAL_BAUD,
        reconnect_interval_s: float = 1.0,
    ):
        self.device = str(device)
        self.baudrate = int(baudrate)
        self.reconnect_interval_s = float(reconnect_interval_s)
        self._port: serial.Serial | None = None
        self._next_retry_s = 0.0
        self._rx_buf = bytearray()
        self.sent_frames = 0
        self.last_error = ""

    @property
    def connected(self) -> bool:
        return bool(self._port is not None and self._port.is_open)

    def _disconnect(self, reason: Exception | str) -> None:
        if self._port is not None:
            try:
                self._port.close()
            except (OSError, serial.SerialException):
                pass
        self._port = None
        self._rx_buf.clear()
        self._next_retry_s = time.monotonic() + self.reconnect_interval_s
        self.last_error = str(reason)

    def _ensure_connected(self) -> bool:
        if self.connected:
            return True
        now = time.monotonic()
        if now < self._next_retry_s:
            return False
        try:
            self._port = serial.Serial(
                port=self.device,
                baudrate=self.baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=0,
                write_timeout=0.05,
            )
            self.last_error = ""
            print(f"Serial connected: {self.device} @ {self.baudrate}", flush=True)
            return True
        except (OSError, serial.SerialException) as err:
            self._disconnect(err)
            return False

    def poll_commands(self) -> list[int]:
        if not self._ensure_connected():
            return []
        try:
            waiting = self._port.in_waiting
            if waiting > 0:
                self._rx_buf.extend(self._port.read(waiting))
        except (OSError, serial.SerialException) as err:
            self._disconnect(err)
            return []

        commands: list[int] = []
        while len(self._rx_buf) >= 3:
            if self._rx_buf[0] != 0xAA:
                del self._rx_buf[0]
                continue
            if self._rx_buf[1] == 0x06:
                if len(self._rx_buf) < 18:
                    break
                if self._rx_buf[17] == 0xBB:
                    del self._rx_buf[:18]
                else:
                    del self._rx_buf[0]
                continue
            if self._rx_buf[2] == 0xBB:
                commands.append(int(self._rx_buf[1]))
                del self._rx_buf[:3]
            else:
                del self._rx_buf[0]
        return commands

    @staticmethod
    def encode_frame(ring: TrackedRingTarget, line: LineLevelResult) -> bytes:
        if not ring.detected:
            xi = 0
            yi = 0
        else:
            x_clamped = max(1, min(9999, int(round(ring.x_px))))
            xi = x_clamped if ring.center_valid else (x_clamped + BLUE_X_OFFSET)
            yi = max(1, min(65535, int(round(ring.y_px))))

        ang = float(line.angle_deg) if (line.detected and math.isfinite(line.angle_deg)) else INVALID_LINE_ANGLE
        return struct.pack("<BBHHfB", 0xCC, 0x03, xi, yi, ang, 0xDD)

    def send_state(self, ring: TrackedRingTarget, line: LineLevelResult) -> bool:
        if not self._ensure_connected():
            return False
        frame = self.encode_frame(ring, line)
        try:
            written = self._port.write(frame)
            if written != len(frame):
                self._disconnect("串口写入不完整")
                return False
            self.sent_frames += 1
            return True
        except (OSError, serial.SerialException) as err:
            self._disconnect(err)
            return False

    def close(self) -> None:
        if self._port is not None:
            try:
                self._port.close()
            except (OSError, serial.SerialException):
                pass
            self._port = None


def draw_overlay(
    frame: np.ndarray,
    detections: list[dict],
    ring: TrackedRingTarget,
    line: LineLevelResult,
    fps: float,
    serial_link: UnifiedSerialLink,
    report_mode: str,
    bh_thresh: int,
    deadzone_px: int = 8,
    level_deg: float = 0.8,
) -> np.ndarray:
    vis = frame.copy()
    rr.draw_detections(vis, detections)

    h, w = vis.shape[:2]
    cx, cy = w // 2, h // 2

    # 1. 绘制黑线及其左右两端点水平对比线
    if line.detected and line.endpoints is not None:
        (x1, y1), (x2, y2) = line.endpoints
        is_level = abs(line.angle_deg) <= level_deg
        line_col = (0, 255, 120) if is_level else (0, 200, 255)
        y_mid = int(round(line.center_y_px))
        # 灰色水平参考线，直观看左右两端是否在同一个水平高度
        cv2.line(vis, (x1, y_mid), (x2, y_mid), (140, 140, 140), 1, cv2.LINE_AA)
        cv2.line(vis, (x1, y1), (x2, y2), line_col, 2, cv2.LINE_AA)
        cv2.circle(vis, (x1, y1), 6, (255, 255, 0), cv2.FILLED)
        cv2.circle(vis, (x2, y2), 6, (255, 255, 0), cv2.FILLED)
        cv2.putText(vis, f"L:{y1}", (max(4, x1), max(84, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(vis, f"R:{y2}", (min(w - 64, x2 - 48), max(84, y2 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 0), 1, cv2.LINE_AA)

    # 2. 绘制屏幕中心准星与死区框
    cv2.line(vis, (cx - 28, cy), (cx + 28, cy), (0, 235, 80), 2, cv2.LINE_AA)
    cv2.line(vis, (cx, cy - 28), (cx, cy + 28), (0, 235, 80), 2, cv2.LINE_AA)
    cv2.rectangle(
        vis,
        (cx - deadzone_px, cy - deadzone_px),
        (cx + deadzone_px, cy + deadzone_px),
        (0, 235, 80),
        1,
        cv2.LINE_AA,
    )

    # 3. 绘制画面中心到 2 号圆心的偏差箭头
    if ring.detected:
        tx, ty = round(ring.x_px), round(ring.y_px)
        dx = cx - ring.x_px
        dy = cy - ring.y_px
        arr_col = (40, 220, 255) if ring.center_valid else (255, 160, 40)
        cv2.arrowedLine(vis, (cx, cy), (tx, ty), arr_col, 2, cv2.LINE_AA, tipLength=0.18)
        in_zone = ring.center_valid and abs(dx) <= deadzone_px and abs(dy) <= deadzone_px
        tag = "LOCKED(RED)" if in_zone else ("RED" if ring.center_valid else "BLUE")
        ring_txt = f"RING2[{tag}] ({ring.x_px:.0f},{ring.y_px:.0f}) err=({dx:+.0f},{dy:+.0f})px"
        ring_col = (0, 255, 120) if in_zone else ((80, 255, 255) if ring.center_valid else (255, 180, 60))
    else:
        ring_txt = "RING2: NONE"
        ring_col = (90, 120, 255)

    if line.detected:
        lvl_tag = "LEVEL OK" if abs(line.angle_deg) <= level_deg else "TURN"
        line_txt = f"LINE[{lvl_tag}] ang={line.angle_deg:+.2f}deg dY_LR={line.dy_lr_px:+.0f}px"
        line_col = (0, 255, 120) if abs(line.angle_deg) <= level_deg else (0, 210, 255)
    else:
        line_txt = "LINE: NONE"
        line_col = (90, 120, 255)

    uart_txt = f"UART:OK Sent:{serial_link.sent_frames}" if serial_link.connected else f"UART:ERR"
    hud3 = f"TX:{report_mode}  FPS:{fps:.1f}  BH:{bh_thresh}  {uart_txt}  [+/-:BH T:tx P:log Q:quit]"

    cv2.rectangle(vis, (0, 0), (w, 86), (18, 18, 18), cv2.FILLED)
    cv2.putText(vis, line_txt, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.66, line_col, 2, cv2.LINE_AA)
    cv2.putText(vis, ring_txt, (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.66, ring_col, 2, cv2.LINE_AA)
    cv2.putText(vis, hud3, (14, 77), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (215, 215, 215), 1, cv2.LINE_AA)
    return vis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().with_name(rr.FAST_MODEL),
        help="RKNN 模型路径，默认同目录下的 ring_yolo11n_fast.rknn",
    )
    parser.add_argument("--device", default=None, help="摄像头 V4L2 设备路径（默认自动检测 USB 摄像头）")
    parser.add_argument("--serial-device", default=DEFAULT_SERIAL_DEVICE, help="串口设备（默认 /dev/ttyS9）")
    parser.add_argument("--serial-baud", type=int, default=DEFAULT_SERIAL_BAUD, help="波特率（默认 115200）")
    parser.add_argument("--conf", type=rr.probability, default=rr.DEFAULT_CONFIDENCE, help="YOLO 置信度阈值（默认 0.5）")
    parser.add_argument("--iou", type=rr.probability, default=0.45, help="YOLO NMS IoU 阈值（默认 0.45）")
    parser.add_argument("--bh-thresh", type=int, default=24, help="黑线方向黑帽阈值（默认 24）")
    parser.add_argument("--tx-hz", type=float, default=20.0, help="串口发送频率 Hz（默认 20）")
    parser.add_argument("--wait-cmd", action="store_true", help="启动后等待 F407 发 0x14 再发送（默认直接连续发送）")
    parser.add_argument("--headless", action="store_true", help="无窗口后台运行")
    parser.add_argument("--print-coords", action="store_true", help="在终端持续打印黑线水平度与圆环坐标")
    parser.add_argument("--exit-on-idle", action="store_true", help="收到 0x01 待机命令时退出并释放摄像头与串口")
    args = parser.parse_args()
    args.input_size = rr.FAST_INPUT_SIZE if args.model.name == rr.FAST_MODEL else rr.SQUARE_INPUT_SIZE
    return args


def main() -> int:
    args = parse_args()
    if not args.headless and not os.environ.get("DISPLAY"):
        print("未检测到 DISPLAY，自动切换为 --headless 模式。", flush=True)
        args.headless = True

    if not args.model.is_file():
        print(f"找不到 RKNN 模型：{args.model}", file=sys.stderr)
        return 1

    from rknnlite.api import RKNNLite

    runtime = RKNNLite(verbose=False)
    serial_link = UnifiedSerialLink(args.serial_device, args.serial_baud)
    line_detector = HorizontalLineLevelDetector(bh_thresh=args.bh_thresh)
    ring_tracker = RingTargetTracker()
    line_pool = ThreadPoolExecutor(max_workers=1)
    capture = None
    window_opened = False

    try:
        if runtime.load_rknn(str(args.model)) != 0:
            raise RuntimeError(f"加载 RKNN 模型失败：{args.model}")
        if runtime.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2) != 0:
            raise RuntimeError("初始化 RK3588 NPU 运行时失败")

        device = args.device or rr.select_camera()
        capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not capture.isOpened():
            raise RuntimeError(f"无法打开摄像头：{device}")
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not args.headless:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_NAME, 960, 540)
            window_opened = True

        report_mode = "WAITING" if args.wait_cmd else "CONTINUOUS"
        pending_once = False
        print_coords = bool(args.print_coords or args.exit_on_idle)
        tx_period = 1.0 / max(1.0, float(args.tx_hz))

        last_t = time.monotonic()
        fps_smooth = 0.0
        last_tx_t = 0.0
        last_print_t = 0.0

        print(
            f"Unified LineLevel+Ring2 started | model={args.model.name} cam={device} "
            f"serial={args.serial_device}@{args.serial_baud} mode={report_mode}",
            flush=True,
        )

        while True:
            now = time.monotonic()
            for cmd in serial_link.poll_commands():
                if cmd == 0x01:
                    report_mode = "WAITING"
                    pending_once = False
                    if args.exit_on_idle:
                        return 0
                elif cmd in (0x03, 0x04):
                    if args.wait_cmd:
                        report_mode = "WAITING"
                        pending_once = False
                    line_detector.reset()
                    ring_tracker.reset()
                elif cmd == 0x14:
                    report_mode = "CONTINUOUS"
                    pending_once = False
                elif cmd == 0x15:
                    report_mode = "ON_REQUEST"
                    pending_once = True

            ok, frame = capture.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue

            line_fut = line_pool.submit(line_detector.detect, frame)
            detections = rr.recognize(runtime, frame, args.conf, args.iou, args.input_size)
            line_res = line_fut.result()
            h, w = frame.shape[:2]
            ring_res = ring_tracker.update(detections, w, h)

            dt = max(1e-4, now - last_t)
            last_t = now
            fps_smooth = (1.0 / dt) if fps_smooth <= 0.0 else (fps_smooth * 0.85 + 0.15 / dt)

            # 只要检测到黑线或 2 号圆环之一就上报（两者都未检测到则停发触发 F407 停轮保护）
            has_any = line_res.detected or ring_res.detected
            should_send = False
            if has_any:
                if report_mode == "CONTINUOUS" and (now - last_tx_t) >= tx_period:
                    should_send = True
                elif report_mode == "ON_REQUEST" and pending_once:
                    should_send = True

            if should_send:
                if serial_link.send_state(ring_res, line_res):
                    last_tx_t = now
                    if report_mode == "ON_REQUEST":
                        pending_once = False

            if print_coords and (now - last_print_t) >= 0.25:
                last_print_t = now
                l_str = f"LINE={line_res.angle_deg:+.2f}deg(dY_LR={line_res.dy_lr_px:+.0f})" if line_res.detected else "LINE=NONE"
                if ring_res.detected:
                    kind = "RED" if ring_res.center_valid else "BLUE"
                    r_str = (
                        f"RING[{kind}]=({ring_res.x_px:.1f},{ring_res.y_px:.1f}) "
                        f"err=({w / 2.0 - ring_res.x_px:+.1f},{h / 2.0 - ring_res.y_px:+.1f})"
                    )
                else:
                    r_str = "RING=NONE"
                print(f"{l_str} | {r_str} | {report_mode} sent={serial_link.sent_frames}", flush=True)

            if not args.headless:
                vis = draw_overlay(
                    frame, detections, ring_res, line_res, fps_smooth,
                    serial_link, report_mode, line_detector.bh_thresh,
                )
                cv2.imshow(WINDOW_NAME, vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                elif key in (ord("t"), ord("T")):
                    report_mode = "WAITING" if report_mode == "CONTINUOUS" else "CONTINUOUS"
                    pending_once = False
                elif key in (ord("p"), ord("P")):
                    print_coords = not print_coords
                elif key in (ord("+"), ord("=")):
                    line_detector.bh_thresh = max(6, line_detector.bh_thresh - 2)
                elif key in (ord("-"), ord("_")):
                    line_detector.bh_thresh = min(90, line_detector.bh_thresh + 2)
                try:
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
    except KeyboardInterrupt:
        return 130
    finally:
        line_pool.shutdown(wait=False)
        if capture is not None:
            capture.release()
        if window_opened:
            cv2.destroyAllWindows()
        serial_link.close()
        runtime.release()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
