#!/usr/bin/env python3
"""使用鲁班猫 NPU 识别摄像头画面或照片里的 2 号圆标。"""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from ring_center import refine_ring_center


SQUARE_INPUT_SIZE = (640, 640)
FAST_INPUT_SIZE = (512, 320)
FAST_MODEL = "ring_yolo11n_fast.rknn"
DEFAULT_CONFIDENCE = 0.5
CLASS_NAMES = ("ring_1", "ring_2", "ring_3")
TARGET_CLASS_ID = CLASS_NAMES.index("ring_2")
COLORS = ((67, 217, 86), (0, 175, 255), (255, 152, 70))
WINDOW = "Ring Recognition"


def letterbox(frame, input_size=SQUARE_INPUT_SIZE):
    height, width = frame.shape[:2]
    input_width, input_height = input_size
    gain = min(input_height / height, input_width / width)
    resized_width = max(1, round(width * gain))
    resized_height = max(1, round(height * gain))
    if (resized_width, resized_height) != (width, height):
        frame = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    horizontal_pad = (input_width - resized_width) / 2
    vertical_pad = (input_height - resized_height) / 2
    left = round(horizontal_pad - 0.1)
    right = round(horizontal_pad + 0.1)
    top = round(vertical_pad - 0.1)
    bottom = round(vertical_pad + 0.1)
    padded = cv2.copyMakeBorder(frame, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    return rgb[np.newaxis, ...], gain, (left, top)


def decode(output, frame_shape, gain, pad, confidence_threshold, iou_threshold, input_size=SQUARE_INPUT_SIZE):
    width, height = input_size
    anchors = sum((width // stride) * (height // stride) for stride in (8, 16, 32))
    expected_shape = (1, 4 + len(CLASS_NAMES), anchors)
    output = np.asarray(output, dtype=np.float32)
    if output.shape != expected_shape:
        raise RuntimeError(f"模型输出尺寸为 {output.shape}，预期为 {expected_shape}。请检查 RKNN 模型文件。")

    predictions = output[0].T
    scores = predictions[:, 4:]
    classes = scores.argmax(axis=1)
    confidence = scores.max(axis=1)
    valid = (classes == TARGET_CLASS_ID) & (confidence > confidence_threshold)
    valid &= np.isfinite(predictions).all(axis=1)
    valid &= (predictions[:, 2] > 0) & (predictions[:, 3] > 0)
    classes, confidence = classes[valid], confidence[valid]
    boxes = predictions[valid, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2  # NMSBoxes takes top-left x/y and width/height.

    kept = []
    for class_id in range(len(CLASS_NAMES)):
        candidates = np.flatnonzero(classes == class_id)
        if candidates.size:
            selected = cv2.dnn.NMSBoxes(
                boxes[candidates].tolist(), confidence[candidates].tolist(), confidence_threshold, iou_threshold
            )
            kept.extend(candidates[np.asarray(selected, dtype=np.intp).reshape(-1)])
    kept.sort(key=confidence.__getitem__, reverse=True)

    boxes[:, 2:] += boxes[:, :2]
    left, top = pad
    height, width = frame_shape[:2]
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / gain, 0, width)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / gain, 0, height)
    detections = []
    for index in kept:
        x1, y1, x2, y2 = boxes[index].tolist()
        if x2 > x1 and y2 > y1:
            class_id = int(classes[index])
            detections.append({
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "confidence": round(float(confidence[index]), 5),
                "box": [round(value, 2) for value in (x1, y1, x2, y2)],
            })
    return detections


def recognize(runtime, frame, confidence, iou, input_size=SQUARE_INPUT_SIZE):
    tensor, gain, pad = letterbox(frame, input_size)
    outputs = runtime.inference(inputs=[tensor], data_format=["nhwc"])
    if outputs is None or len(outputs) != 1:
        raise RuntimeError("RKNN 推理失败。请确认模型与板载 NPU 运行时匹配。")
    detections = decode(outputs[0], frame.shape, gain, pad, confidence, iou, input_size)
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        center = refine_ring_center(frame, detection["box"])
        detection["box_center"] = [round((x1 + x2) / 2, 2), round((y1 + y2) / 2, 2)]
        detection["center"] = [round(float(value), 2) for value in center] if center is not None else None
        detection["center_valid"] = center is not None
    return detections


def draw_detections(frame, detections):
    height, width = frame.shape[:2]
    for detection in detections:
        x1, y1, x2, y2 = (round(value) for value in detection["box"])
        color = COLORS[detection["class_id"]] if detection["center_valid"] else (160, 160, 160)
        cv2.rectangle(frame, (x1, y1), (min(x2, width - 1), min(y2, height - 1)), color, 2)
        blue = tuple(round(value) for value in detection["box_center"])
        cv2.drawMarker(frame, blue, (255, 95, 30), cv2.MARKER_CROSS, 26, 2, cv2.LINE_AA)
        if detection["center_valid"]:
            red = tuple(round(value) for value in detection["center"])
            cv2.drawMarker(frame, red, (25, 36, 255), cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
        name = detection["class_name"] if detection["center_valid"] else f"{detection['class_name']}?"
        label = f"{name} {detection['confidence']:.0%}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (label_width, label_height), baseline = cv2.getTextSize(label, font, 0.6, 1)
        label_x = max(0, min(x1, width - label_width - 6))
        label_y = max(label_height + 3, y1 - baseline - 4)
        cv2.rectangle(frame, (label_x, label_y - label_height - 3),
                      (label_x + label_width + 6, label_y + baseline + 2), color, cv2.FILLED)
        cv2.putText(frame, label, (label_x + 3, label_y), font, 0.6, (10, 10, 10), 1, cv2.LINE_AA)


def select_camera():
    cameras = sorted(path for path in Path("/dev/v4l/by-id").glob("usb-*-video-index0") if path.exists())
    if len(cameras) == 1:
        return str(cameras[0])
    onboard = Path("/dev/video-camera0")
    if onboard.exists():
        return str(onboard)
    if cameras:
        choices = "、".join(map(str, cameras))
        raise RuntimeError(f"找到多个 USB 摄像头。请用 --device 指定其中一个设备：{choices}")
    raise RuntimeError("未找到摄像头。请检查 USB 摄像头或排线，或用 --device 指定设备路径。")


def print_json(result):
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


def run_image(runtime, args):
    frame = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"无法读取图片 {args.image}。请检查路径和图片格式。")
    start = perf_counter()
    detections = recognize(runtime, frame, args.conf, args.iou, args.input_size)
    inference_ms = round((perf_counter() - start) * 1000, 2)
    if args.output:
        draw_detections(frame, detections)
        if not cv2.imwrite(str(args.output), frame):
            raise RuntimeError(f"无法写入标注图片 {args.output}。请检查路径和权限。")
    print_json({"image": str(args.image), "width": frame.shape[1], "height": frame.shape[0],
                "inference_ms": inference_ms, "detections": detections})


def run_camera(runtime, args):
    device = args.device or select_camera()
    capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
    window_opened = False
    try:
        if not capture.isOpened():
            raise RuntimeError(f"无法打开摄像头 {device}。请检查设备路径，关闭正在使用该摄像头的程序后重试。")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if args.dry_run is None:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            window_opened = True
            cv2.resizeWindow(WINDOW, 960, 540)

        frames = 0
        frames_with_detections = 0
        frames_with_valid_center = 0
        inference_seconds = 0.0
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"无法从摄像头 {device} 读取画面。请确认设备支持 V4L2 视频采集。")
            start = perf_counter()
            detections = recognize(runtime, frame, args.conf, args.iou, args.input_size)
            if args.dry_run is not None:
                frames += 1
                frames_with_detections += bool(detections)
                frames_with_valid_center += any(detection["center_valid"] for detection in detections)
                inference_seconds += perf_counter() - start
                if frames == args.dry_run:
                    print_json({"device": device, "frames": frames, "width": frame.shape[1], "height": frame.shape[0],
                                "mean_inference_ms": round(inference_seconds * 1000 / frames, 2),
                                "frames_with_detections": frames_with_detections,
                                "frames_with_valid_center": frames_with_valid_center, "detections": detections})
                    break
                continue

            draw_detections(frame, detections)
            cv2.imshow(WINDOW, frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                break
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                # Some OpenCV GUI backends remove closed windows immediately.
                break
    finally:
        capture.release()
        if window_opened:
            cv2.destroyAllWindows()


def probability(value):
    number = float(value)
    if not 0 < number < 1:
        raise argparse.ArgumentTypeError("请输入 0 和 1 之间的小数。")
    return number


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("帧数至少为 1。")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().with_name(FAST_MODEL),
                        help="RKNN 模型路径，默认使用同目录下的 512x320 轻量模型")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--image", type=Path, help="识别单张图片并输出 JSON")
    modes.add_argument("--dry-run", type=positive_integer, metavar="帧数", help="识别指定数量的摄像头帧并输出 JSON")
    parser.add_argument("--output", type=Path, help="保存单张图片的标注结果，与 --image 一起使用")
    parser.add_argument("--device", metavar="路径", help="覆盖自动选择的 V4L2 摄像头设备")
    parser.add_argument("--conf", type=probability, default=DEFAULT_CONFIDENCE, help="置信度阈值，默认 0.5")
    parser.add_argument("--iou", type=probability, default=0.45, help="同类别重叠框的 IoU 阈值，默认 0.45")
    args = parser.parse_args()
    if args.output is not None and args.image is None:
        parser.error("--output 需要和 --image 一起使用。")
    if args.device is not None and args.image is not None:
        parser.error("--device 仅用于摄像头模式。")
    args.input_size = FAST_INPUT_SIZE if args.model.name == FAST_MODEL else SQUARE_INPUT_SIZE
    return args


def main():
    args = parse_args()
    runtime = None
    try:
        if args.image is None and args.dry_run is None and not os.environ.get("DISPLAY"):
            raise RuntimeError("未找到 X11 桌面会话。请从桌面启动，或使用 --dry-run 验证摄像头。")
        if not args.model.is_file():
            raise RuntimeError(f"找不到模型 {args.model}。请将 RKNN 文件放在脚本旁，或用 --model 指定路径。")
        try:
            from rknnlite.api import RKNNLite
        except ImportError as error:
            raise RuntimeError("无法加载 RKNN Toolkit Lite2。请检查鲁班猫 Python 环境中的 rknn-toolkit-lite2。") from error

        runtime = RKNNLite(verbose=False)
        result = runtime.load_rknn(str(args.model))
        if result != 0:
            raise RuntimeError(f"加载模型 {args.model} 失败，RKNN 状态码 {result}。")
        result = runtime.init_runtime()
        if result != 0:
            raise RuntimeError(f"初始化板载 NPU 失败，RKNN 状态码 {result}。请检查驱动和运行库版本。")
        if args.image is not None:
            run_image(runtime, args)
        else:
            run_camera(runtime, args)
        return 0
    except (RuntimeError, OSError, cv2.error) as error:
        print(f"识别失败。{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        if runtime is not None:
            runtime.release()


if __name__ == "__main__":
    raise SystemExit(main())
