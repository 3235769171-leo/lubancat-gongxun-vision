#!/usr/bin/env python3
"""USB 摄像头二维码 / 条形码扫描器（Linux / V4L2）。"""

from __future__ import annotations

import argparse
import base64
import csv
from dataclasses import dataclass
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import struct
import sys
import textwrap
import time


ROOT = Path(__file__).resolve().parent
WINDOW = "USB Scanner - Q / Esc to quit"
VIDIOC_QUERYCAP = 0x80685600
V4L2_CAP_DEVICE_CAPS = 0x80000000
V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_VIDEO_CAPTURE_MPLANE = 0x00001000
V4L2_CAP_STREAMING = 0x04000000
SERIAL_HEADER = b"\xAA\x55"
SERIAL_TAIL = b"\x55\xAA"


@dataclass(frozen=True)
class Camera:
    path: str
    name: str
    usb: bool
    capture: bool
    error: str = ""


def list_cameras() -> list[Camera]:
    """查询设备能力；不打开视频流，也不把元数据节点当作摄像头。"""
    cameras = []
    nodes = sorted(Path("/sys/class/video4linux").glob("video*"),
                   key=lambda item: int(item.name[5:]))
    for node in nodes:
        path = f"/dev/{node.name}"
        name = node.name
        usb = any(part.startswith("usb") for part in node.resolve().parts)
        try:
            name = (node / "name").read_text().strip()
            with open(path, "rb", buffering=0) as device:
                buffer = bytearray(104)
                fcntl.ioctl(device.fileno(), VIDIOC_QUERYCAP, buffer, True)
            driver, card, bus, _, caps, device_caps, *_ = struct.unpack(
                "=16s32s32sIII3I", buffer
            )
            usb = usb or driver.rstrip(b"\0") == b"uvcvideo" or bus.startswith(b"usb")
            name = card.split(b"\0", 1)[0].decode("utf-8", errors="replace")
            effective_caps = device_caps if caps & V4L2_CAP_DEVICE_CAPS else caps
            capture = bool(effective_caps & (V4L2_CAP_VIDEO_CAPTURE |
                                            V4L2_CAP_VIDEO_CAPTURE_MPLANE))
            capture = capture and bool(effective_caps & V4L2_CAP_STREAMING)
            cameras.append(Camera(path, name, usb, capture))
        except OSError as exc:
            cameras.append(Camera(path, name, usb, False, str(exc)))
    return cameras


MAIN_VISION_CAMERA_BY_ID = (
    "/dev/v4l/by-id/usb-HBVCAM_Camera_USB_Camera_HB2025090001-video-index0"
)


def _is_main_vision_camera(camera: Camera, main_by_id: str = MAIN_VISION_CAMERA_BY_ID) -> bool:
    if "HBVCAM" in camera.name.upper():
        return True
    if main_by_id and os.path.exists(main_by_id):
        try:
            return os.path.realpath(camera.path) == os.path.realpath(main_by_id)
        except OSError:
            return False
    return False


def select_camera(requested: str, cameras: list[Camera]) -> str:
    if requested != "auto":
        if requested.isdecimal():
            return f"/dev/video{int(requested)}"
        if not requested.startswith("/dev/"):
            raise ValueError("--camera 请使用 auto、设备编号或 /dev/ 下的摄像头路径。")
        return requested
    usable = [
        camera for camera in cameras
        if camera.usb and camera.capture and not camera.error
    ]
    if len(usable) >= 2:
        secondary = [cam for cam in usable if not _is_main_vision_camera(cam)]
        if secondary:
            return secondary[0].path
    if usable:
        return usable[0].path
    raise RuntimeError(
        "未找到可用的 USB 摄像头。请插入 USB 摄像头后运行 ./start.sh --list-cameras；"
        "也可用 --camera /dev/videoN 指定设备。若显示权限不足，请检查 video 用户组。"
    )


def decode_text(raw: bytes) -> str:
    for encoding in ("utf-8", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="backslashreplace")


@dataclass(frozen=True)
class Code:
    kind: str
    raw: bytes
    points: tuple[tuple[int, int], ...]


class Decoder:
    def __init__(self):
        try:
            import cv2
            from pyzbar.pyzbar import decode
        except (ImportError, OSError) as exc:
            raise RuntimeError(f"扫码依赖不可用：{exc}。请先运行 ./install.sh。") from exc
        self.cv2 = cv2
        self.decode = decode

    def scan(self, frame) -> list[Code]:
        gray = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        return [Code(symbol.type, symbol.data,
                     tuple((point.x, point.y) for point in symbol.polygon))
                for symbol in self.decode(gray)]


class Reporter:
    """终端输出 JSON 行，CSV 每次写入后立即刷新；按码内容和类型去重。"""

    def __init__(self, output: Path, cooldown: float, source: str, serial_port=None, serial_format="text"):
        self.serial_port = serial_port
        self.serial_format = serial_format
        self.cooldown = cooldown
        self.source = source
        self.recent: dict[tuple[str, bytes], float] = {}
        self.count = 0
        output.parent.mkdir(parents=True, exist_ok=True)
        has_content = output.exists() and output.stat().st_size > 0
        self.file = output.open("a", encoding="utf-8-sig", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=["timestamp", "type", "data", "source"])
        if not has_content:
            self.writer.writeheader()
            self.file.flush()

    def report(self, codes: list[Code], now: float | None = None) -> int:
        now = time.monotonic() if now is None else now
        self.recent = {key: stamp for key, stamp in self.recent.items()
                       if now - stamp < self.cooldown}
        added = 0
        for code in codes:
            key = (code.kind, code.raw)
            if self.cooldown > 0 and key in self.recent:
                continue
            record = {"timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                      "type": code.kind, "data": decode_text(code.raw), "source": self.source}
            if self.serial_port is not None:
                if self.serial_format == "json":
                    payload = json.dumps(record, ensure_ascii=False).encode("utf-8")
                else:
                    payload = record["data"].encode("utf-8")
                # 内容统一编码为 UTF-8，帧尾 55 AA 不会出现在有效 UTF-8 中。
                frame = SERIAL_HEADER + payload + SERIAL_TAIL
                written = self.serial_port.write(frame)
                if written != len(frame):
                    raise RuntimeError("串口数据未完整写入，请检查连接。")
            self.writer.writerow(record)
            self.file.flush()
            print(json.dumps(record, ensure_ascii=False), flush=True)
            if self.cooldown > 0:
                self.recent[key] = now
            self.count += 1
            added += 1
        return added

    def close(self):
        self.file.close()


def annotate(cv2, frame, codes: list[Code], count: int):
    for code in codes:
        if code.points:
            for start, end in zip(code.points, code.points[1:] + code.points[:1]):
                cv2.line(frame, start, end, (0, 255, 0), 2)
            x, y = code.points[0]
            cv2.putText(frame, code.kind, (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(frame, f"Scans: {count} | Q / Esc: quit", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)


class Preview:
    """在视频下方显示最近一次解析内容；码离开画面后仍保留结果。"""

    def __init__(self, cv2):
        self.cv2 = cv2
        self.latest: list[Code] = []
        self.scanned_at = ""
        self.qt_text = hasattr(cv2, "addText") and any(
            "GUI:" in line and "QT" in line for line in cv2.getBuildInformation().splitlines()
        )

    def text(self, image, content, position, size, color=(240, 245, 250)):
        if self.qt_text:
            self.cv2.addText(image, content, position, "WenQuanYi Zen Hei",
                             size, (*color, 0))
        else:
            # 非 Qt 构建仍可显示 ASCII 结果；中文用转义形式保留信息。
            content = content.encode("ascii", errors="backslashreplace").decode("ascii")
            self.cv2.putText(image, content, position, self.cv2.FONT_HERSHEY_SIMPLEX,
                             size / 28, color, 1, self.cv2.LINE_AA)

    def render(self, frame, codes: list[Code], count: int):
        if codes:
            self.latest = list(codes)
            self.scanned_at = time.strftime("%H:%M:%S")
        cv2 = self.cv2
        annotate(cv2, frame, codes, count)
        height, width = frame.shape[:2]
        scale = max(0.6, width / 1280)
        panel_height = int(200 * scale)
        canvas = cv2.copyMakeBorder(frame, 0, panel_height, 0, 0,
                                    cv2.BORDER_CONSTANT, value=(28, 24, 20))
        left = int(24 * scale)
        if not self.latest:
            self.text(canvas, "等待识别", (left, height + int(38 * scale)),
                      int(18 * scale), (140, 210, 250))
            self.text(canvas, "请将二维码或条形码完整放入画面", (left, height + int(105 * scale)),
                      int(26 * scale))
            return canvas
        payloads = [decode_text(code.raw) for code in self.latest]
        payload = payloads[0] if len(payloads) == 1 else "\n".join(
            f"{index}. {text}" for index, text in enumerate(payloads, 1)
        )
        # 固定字数上限为中文留足宽度，控制字符不进入绘图接口。
        clean = "".join(character if character == "\n" or character.isprintable() else " "
                        for character in payload)
        max_chars = max(8, int((width - 2 * left) / (36 * scale)))
        lines = []
        for paragraph in clean.rstrip("\n").split("\n"):
            lines.extend(textwrap.wrap(paragraph, width=max_chars,
                                       replace_whitespace=False) or [""])
        truncated = len(lines) > 3
        lines = lines[:3]
        if truncated:
            lines[-1] = lines[-1][:-1] + "…"
        types = ", ".join(dict.fromkeys(code.kind for code in self.latest))
        header = f"最近识别  {self.scanned_at}  {types}"
        if truncated:
            header += "  完整内容已保存至 CSV"
        self.text(canvas, header, (left, height + int(36 * scale)),
                  int(17 * scale), (140, 210, 250))
        font_size = int((34 if len(lines) == 1 else 24) * scale)
        for index, line in enumerate(lines):
            self.text(canvas, line if clean else "（空内容）",
                      (left, height + int((94 + index * 42) * scale)), font_size)
        return canvas


class PreviewPublisher:
    """按桌面窗口的请求发布图像；不打开第二路摄像头或图形窗口。"""

    def __init__(self, cv2, directory: Path):
        self.cv2 = cv2
        self.directory = directory
        self.latest: list[Code] = []
        self.scanned_at = ""
        self.last_published = float("-inf")
        self.last_error = None

    def publish(self, frame, codes: list[Code], count: int):
        if codes:
            self.latest = list(codes)
            self.scanned_at = time.strftime("%H:%M:%S")
        now = time.monotonic()
        if now - self.last_published < 1 / 30:
            return
        try:
            age = time.time() - (self.directory / "preview.request").stat().st_mtime
        except OSError:
            return
        if not 0 <= age < 5:
            return
        self.last_published = now
        try:
            ok, encoded = self.cv2.imencode(
                ".jpg", frame, [self.cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                raise ValueError("预览图像编码失败")

            def encode_codes(items):
                return [{"kind": code.kind, "raw": base64.b64encode(code.raw).decode("ascii"),
                         "points": code.points} for code in items]

            snapshot = {
                "jpeg": base64.b64encode(encoded.tobytes()).decode("ascii"),
                "codes": encode_codes(codes), "latest_codes": encode_codes(self.latest),
                "scanned_at": self.scanned_at, "count": count,
            }
            temporary = self.directory / ".preview.json.tmp"
            temporary.write_text(json.dumps(snapshot, separators=(",", ":")), encoding="utf-8")
            temporary.replace(self.directory / "preview.json")
            self.last_error = None
        except (OSError, ValueError, self.cv2.error) as exc:
            message = str(exc)
            if message != self.last_error:
                print(f"预览图像暂不可用：{message}", file=sys.stderr)
                self.last_error = message


def scan_image(args, decoder: Decoder) -> int:
    image = decoder.cv2.imread(str(args.image))
    if image is None:
        raise RuntimeError(f"无法读取图片：{args.image}")
    codes = decoder.scan(image)
    reporter = Reporter(args.output, args.cooldown, str(args.image), args.serial_port, args.serial_format)
    try:
        reporter.report(codes)
    finally:
        reporter.close()
    if not codes:
        print("图片中未识别到二维码或条形码。", file=sys.stderr)
        return 2
    return 0


def scan_camera(args, decoder: Decoder) -> int:
    cv2 = decoder.cv2
    source = select_camera(args.camera, list_cameras())
    if not os.access(source, os.R_OK | os.W_OK):
        raise RuntimeError(f"设备不存在或无读写权限：{source}。请运行 --list-cameras 检查。")
    preview = not args.no_preview and bool(os.environ.get("DISPLAY") or
                                           os.environ.get("WAYLAND_DISPLAY"))
    if not args.no_preview and not preview:
        print("未检测到图形桌面，已切换为无预览模式。", file=sys.stderr)
    # Qt 无法连接显示器时可能直接终止进程，SSH/服务环境请显式传 --no-preview。
    if preview and "GUI:                           NONE" in cv2.getBuildInformation():
        print("OpenCV 不含图形界面，已切换为无预览模式。", file=sys.stderr)
        preview = False
    capture = cv2.VideoCapture(source, cv2.CAP_V4L2)
    reporter = None
    try:
        if not capture.isOpened():
            raise RuntimeError(f"无法打开摄像头 {source}，请检查设备权限或是否被其他程序占用。")
        if args.fourcc != "auto":
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        capture.set(cv2.CAP_PROP_FPS, args.fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        reporter = Reporter(args.output, args.cooldown, source, args.serial_port, args.serial_format)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"摄像头：{source}，实际分辨率：{width}x{height}；Ctrl+C 停止。", file=sys.stderr)
        print(f"识别结果保存至：{args.output.resolve()}", file=sys.stderr)
        if preview:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            if args.fullscreen:
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        preview_renderer = Preview(cv2) if preview else None
        publisher = PreviewPublisher(cv2, args.preview_dir) if args.preview_dir else None
        started = time.monotonic()
        failures = 0
        while True:
            if args.timeout and time.monotonic() - started >= args.timeout:
                print("已达到运行时限。", file=sys.stderr)
                return 0 if reporter.count else 2
            ok, frame = capture.read()
            if not ok or frame is None:
                failures += 1
                if failures >= 20:
                    raise RuntimeError("连续读取摄像头失败，请检查 USB 连接、格式和分辨率。")
                time.sleep(0.05)
                continue
            failures = 0
            codes = decoder.scan(frame)
            added = reporter.report(codes)
            if publisher is not None:
                publisher.publish(frame, codes, reporter.count)
            if args.once and added:
                return 0
            if preview:
                cv2.imshow(WINDOW, preview_renderer.render(frame, codes, reporter.count))
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    return 0
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return 0
    finally:
        capture.release()
        if reporter is not None:
            reporter.close()
        if preview:
            cv2.destroyAllWindows()


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("必须为正整数")
    return number


def nonnegative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("必须为有限的非负数")
    return number


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-cameras", action="store_true", help="列出设备，不开启视频流")
    parser.add_argument("--camera", default="auto", help="auto（只选 USB）、编号或 /dev/ 设备路径")
    parser.add_argument("--width", type=positive_int, default=1280, help="请求宽度，默认 1280")
    parser.add_argument("--height", type=positive_int, default=720, help="请求高度，默认 720")
    parser.add_argument("--fps", type=positive_int, default=30, help="请求帧率，默认 30")
    parser.add_argument("--fourcc", choices=["auto", "MJPG", "YUYV"], default="auto", help="视频格式")
    parser.add_argument("--no-preview", action="store_true", help="无预览，适合 SSH / 远程终端")
    parser.add_argument("--fullscreen", action="store_true", help="在连接的显示器上全屏显示扫码画面")
    parser.add_argument("--preview-dir", type=Path, help="为桌面窗口发布预览的运行目录")
    parser.add_argument("--cooldown", type=nonnegative_float, default=2.0, help="同一码重复输出间隔，秒；0 为不去重")
    parser.add_argument("--output", type=Path, default=ROOT / "results.csv", help="追加写入的 CSV 文件")
    parser.add_argument("--once", action="store_true", help="首次识别成功后退出")
    parser.add_argument("--timeout", type=nonnegative_float, default=0, help="运行时限，秒；0 为不限时")
    parser.add_argument("--image", type=Path, help="识别本地图片，用于离线验证")
    parser.add_argument("--serial", help="STM32 串口路径，如 /dev/ttyUSB0；省略则不发送")
    parser.add_argument("--baud", type=positive_int, default=115200, help="串口波特率，默认 115200，8N1")
    parser.add_argument("--serial-format", choices=["text", "json"], default="text",
                        help="text：UTF-8 内容；json：完整记录 JSON；均以 AA 55 开头、55 AA 结尾")
    args = parser.parse_args(argv)
    args.serial_port = None
    try:
        if args.list_cameras:
            cameras = list_cameras()
            if not cameras:
                print("没有发现 /dev/video* 视频设备。")
            for camera in cameras:
                interface = "USB" if camera.usb else "非 USB"
                status = camera.error or ("可采集" if camera.capture else "非视频采集节点")
                print(f"{camera.path}\t{interface}\t{camera.name}\t{status}")
            return 0
        if args.serial:
            try:
                import serial
            except ImportError as exc:
                raise RuntimeError("串口依赖缺失，请运行 ./install.sh 安装 python3-serial。") from exc
            args.serial_port = serial.Serial(args.serial, baudrate=args.baud,
                                             timeout=1, write_timeout=1, exclusive=True)
            print(f"串口：{args.serial}，{args.baud} 8N1，无流控；"
                  f"发送格式：AA 55 + {args.serial_format} UTF-8 数据 + 55 AA；"
                  "写入成功不代表 STM32 已确认接收。", file=sys.stderr)
        decoder = Decoder()
        return scan_image(args, decoder) if args.image else scan_camera(args, decoder)
    except KeyboardInterrupt:
        print("\n扫码已停止。", file=sys.stderr)
        return 0
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        # OpenCV 的 cv2.error 不继承上述异常；保留有用信息，避免长堆栈淹没终端。
        print(f"扫码失败：{exc}", file=sys.stderr)
        return 1

    finally:
        if args.serial_port is not None:
            args.serial_port.close()


if __name__ == "__main__":
    raise SystemExit(main())
