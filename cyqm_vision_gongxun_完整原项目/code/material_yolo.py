"""物料顶面 YOLO11n RKNN 检测器（512x320，RK3588 NPU）。

直接使用 YOLO 紧贴平顶面的预测框中心 ((x1+x2)/2, (y1+y2)/2) 作为物料中心，
跳过耗时的 CPU 圆拟合与 HSV 颜色分割；串口颜色编号严格映射到现有六色协议。
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import NamedTuple

import cv2
import numpy as np

from material_pickup_detector import MaterialRegion


DEFAULT_MATERIAL_YOLO_MODEL = (
    Path(__file__).resolve().parent / "models" / "material_yolo11n_512x320.rknn"
)
INPUT_SIZE = (512, 320)  # (width, height)
YOLO_CLASS_NAMES = ("red", "yellow", "blue", "black", "green")
# YOLO data.yaml 类别顺序 (0..4) -> 串口/COLOR_NAMES 编号 (1..6)。
# 注意：协议中 1=red, 2=yellow, 3=blue, 4=green, 5=black, 6=light_blue。
YOLO_TO_SERIAL_COLOR_ID = {
    0: 1,  # red
    1: 2,  # yellow
    2: 3,  # blue
    3: 5,  # black
    4: 4,  # green
}
DRAW_COLORS_BGR = {
    0: (0, 0, 255),
    1: (0, 230, 255),
    2: (255, 130, 0),
    3: (220, 220, 220),
    4: (60, 220, 60),
}
DEFAULT_CONFIDENCE = 0.35
DEFAULT_IOU = 0.45


class MaterialYoloError(RuntimeError):
    """物料 YOLO 模型加载、运行时或输出尺寸异常。"""


class MaterialYoloDetection(NamedTuple):
    class_id: int
    color_id: int
    name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    center_x_px: float
    center_y_px: float
    radius_px: float


def letterbox_bgr(
    frame: np.ndarray,
    input_size: tuple[int, int] = INPUT_SIZE,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """按比例缩放到 input_size (W, H) 并填充灰边，返回 NHWC uint8 RGB 张量。"""
    height, width = frame.shape[:2]
    input_width, input_height = input_size
    gain = min(input_height / height, input_width / width)
    resized_width = max(1, round(width * gain))
    resized_height = max(1, round(height * gain))
    if (resized_width, resized_height) != (width, height):
        frame = cv2.resize(
            frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
        )
    horizontal_pad = (input_width - resized_width) / 2.0
    vertical_pad = (input_height - resized_height) / 2.0
    left = round(horizontal_pad - 0.1)
    right = round(horizontal_pad + 0.1)
    top = round(vertical_pad - 0.1)
    bottom = round(vertical_pad + 0.1)
    padded = cv2.copyMakeBorder(
        frame, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    return rgb[np.newaxis, ...], gain, (left, top)


def decode_material_outputs(
    output,
    frame_shape: tuple[int, ...],
    gain: float,
    pad: tuple[int, int],
    confidence_threshold: float = DEFAULT_CONFIDENCE,
    iou_threshold: float = DEFAULT_IOU,
    input_size: tuple[int, int] = INPUT_SIZE,
) -> list[MaterialYoloDetection]:
    """解码 YOLO11n 输出 (1, 4+4, 3360)，执行按类别 NMS 并映射回原图坐标。"""
    input_width, input_height = input_size
    anchors = sum(
        (input_width // stride) * (input_height // stride)
        for stride in (8, 16, 32)
    )
    expected_shape = (1, 4 + len(YOLO_CLASS_NAMES), anchors)
    arr = np.asarray(output, dtype=np.float32)
    if arr.shape != expected_shape:
        raise MaterialYoloError(
            f"物料 YOLO 输出尺寸为 {arr.shape}，预期为 {expected_shape}"
        )

    predictions = arr[0].T
    scores = predictions[:, 4:]
    classes = scores.argmax(axis=1)
    confidences = scores.max(axis=1)
    valid = (
        (confidences >= confidence_threshold)
        & np.isfinite(predictions).all(axis=1)
        & (predictions[:, 2] > 0)
        & (predictions[:, 3] > 0)
    )
    if not np.any(valid):
        return []

    classes = classes[valid]
    confidences = confidences[valid]
    boxes = predictions[valid, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2.0  # cx,cy,w,h -> x,y,w,h for NMSBoxes

    kept: list[int] = []
    for class_id in range(len(YOLO_CLASS_NAMES)):
        candidates = np.flatnonzero(classes == class_id)
        if candidates.size:
            selected = cv2.dnn.NMSBoxes(
                boxes[candidates].tolist(),
                confidences[candidates].tolist(),
                confidence_threshold,
                iou_threshold,
            )
            if len(selected) > 0:
                kept.extend(
                    candidates[np.asarray(selected, dtype=np.intp).reshape(-1)].tolist()
                )
    kept.sort(key=lambda i: float(confidences[i]), reverse=True)

    boxes[:, 2:] += boxes[:, :2]
    left, top = pad
    height, width = frame_shape[:2]
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / gain, 0.0, float(width))
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / gain, 0.0, float(height))

    detections: list[MaterialYoloDetection] = []
    for idx in kept:
        x1, y1, x2, y2 = (float(v) for v in boxes[idx].tolist())
        if x2 <= x1 or y2 <= y1:
            continue
        class_id = int(classes[idx])
        bw, bh = x2 - x1, y2 - y1
        detections.append(
            MaterialYoloDetection(
                class_id=class_id,
                color_id=YOLO_TO_SERIAL_COLOR_ID[class_id],
                name=YOLO_CLASS_NAMES[class_id],
                confidence=float(confidences[idx]),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                center_x_px=(x1 + x2) / 2.0,
                center_y_px=(y1 + y2) / 2.0,
                radius_px=(bw + bh) / 4.0,
            )
        )
    return detections


def pick_closest_detection(
    detections: list[MaterialYoloDetection],
    ref_x: float,
    ref_y: float,
) -> MaterialYoloDetection | None:
    """选择框中心距离参考点最近的物料。"""
    if not detections:
        return None
    return min(
        detections,
        key=lambda d: (d.center_x_px - ref_x) ** 2 + (d.center_y_px - ref_y) ** 2,
    )


def detections_in_box(
    detections: list[MaterialYoloDetection],
    box: dict,
) -> list[MaterialYoloDetection]:
    """筛选框中心落在指定矩形区域内的检测结果。"""
    x0 = float(box["x"])
    y0 = float(box["y"])
    x1 = x0 + float(box["width"])
    y1 = y0 + float(box["height"])
    return [
        d for d in detections
        if x0 <= d.center_x_px <= x1 and y0 <= d.center_y_px <= y1
    ]


def detections_to_material_regions(
    detections: list[MaterialYoloDetection],
    down_region: dict | None = None,
) -> tuple[MaterialRegion, ...]:
    """将 YOLO 检测结果转换为 MaterialPickupDetector 可消费的 MaterialRegion。"""
    selected = (
        detections_in_box(detections, down_region)
        if down_region is not None
        else detections
    )
    regions: list[MaterialRegion] = []
    for d in selected:
        ix1, iy1 = int(round(d.x1)), int(round(d.y1))
        ix2, iy2 = int(round(d.x2)), int(round(d.y2))
        bw, bh = max(1, ix2 - ix1), max(1, iy2 - iy1)
        contour = np.array(
            [[[ix1, iy1]], [[ix1 + bw, iy1]], [[ix1 + bw, iy1 + bh]], [[ix1, iy1 + bh]]],
            dtype=np.int32,
        )
        regions.append(
            MaterialRegion(
                color_id=d.color_id,
                name=d.name,
                center_x_px=d.center_x_px,
                center_y_px=d.center_y_px,
                area_px=float(bw * bh),
                confidence=d.confidence,
                bounding_box=(ix1, iy1, bw, bh),
                contour=contour,
            )
        )
    return tuple(regions)


def draw_material_yolo_detections(
    frame: np.ndarray,
    detections: list[MaterialYoloDetection],
    highlight: MaterialYoloDetection | None = None,
) -> np.ndarray:
    """在画面上绘制 YOLO 物料顶面框、类别置信度与框中心十字。"""
    height, width = frame.shape[:2]
    for d in detections:
        is_target = highlight is d
        color = DRAW_COLORS_BGR.get(d.class_id, (0, 255, 0))
        x1, y1 = int(round(d.x1)), int(round(d.y1))
        x2, y2 = int(round(d.x2)), int(round(d.y2))
        cx, cy = int(round(d.center_x_px)), int(round(d.center_y_px))
        cv2.rectangle(frame, (x1, y1), (min(x2, width - 1), min(y2, height - 1)), color, 3 if is_target else 2)
        cv2.drawMarker(
            frame, (cx, cy),
            (0, 255, 0) if is_target else color,
            cv2.MARKER_CROSS, 18 if is_target else 12, 2, cv2.LINE_AA,
        )
        label = f"YOLO {d.name} {d.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        tx = max(2, min(x1, width - tw - 8))
        ty = y1 - 8 if y1 - th - 10 >= 2 else min(height - 6, y2 + th + 10)
        cv2.rectangle(frame, (tx, ty - th - 4), (tx + tw + 6, ty + 4), (0, 0, 0), -1)
        cv2.putText(frame, label, (tx + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return frame


class MaterialYoloDetector:
    """封装 RK3588 NPU 上的物料顶面 YOLO11n RKNN 推理。"""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MATERIAL_YOLO_MODEL,
        confidence_threshold: float = DEFAULT_CONFIDENCE,
        iou_threshold: float = DEFAULT_IOU,
        input_size: tuple[int, int] = INPUT_SIZE,
    ):
        self.model_path = Path(model_path)
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.input_size = tuple(input_size)
        if not self.model_path.exists():
            raise MaterialYoloError(f"未找到物料 YOLO RKNN 模型：{self.model_path}")
        if not 0.0 < self.confidence_threshold < 1.0:
            raise MaterialYoloError(f"置信度阈值必须在 (0, 1) 内：{self.confidence_threshold}")
        if not 0.0 < self.iou_threshold < 1.0:
            raise MaterialYoloError(f"NMS IoU 阈值必须在 (0, 1) 内：{self.iou_threshold}")
        try:
            from rknnlite.api import RKNNLite
        except ImportError as error:
            raise MaterialYoloError(
                "当前 Python 环境缺少 rknnlite，请使用 "
                "/home/cat/ring_tools/recognition/.venv/bin/python 运行。"
            ) from error

        runtime = RKNNLite(verbose=False)
        ret = runtime.load_rknn(str(self.model_path))
        if ret != 0:
            runtime.release()
            raise MaterialYoloError(f"加载物料 YOLO RKNN 失败（错误码 {ret}）：{self.model_path}")
        ret = runtime.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
        if ret != 0:
            runtime.release()
            raise MaterialYoloError(f"初始化 RK3588 NPU 运行时失败（错误码 {ret}）")
        self._runtime = runtime

    def detect(self, frame: np.ndarray) -> tuple[list[MaterialYoloDetection], float]:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise MaterialYoloError("物料 YOLO 检测要求 BGR 三通道图像")
        if self._runtime is None:
            raise MaterialYoloError("物料 YOLO 检测器已释放")
        started_s = time.perf_counter()
        tensor, gain, pad = letterbox_bgr(frame, self.input_size)
        outputs = self._runtime.inference(inputs=[tensor], data_format=["nhwc"])
        if outputs is None or len(outputs) != 1:
            raise MaterialYoloError("RKNN 推理失败，请确认模型与板载 NPU 运行时匹配")
        detections = decode_material_outputs(
            outputs[0],
            frame.shape,
            gain,
            pad,
            self.confidence_threshold,
            self.iou_threshold,
            self.input_size,
        )
        elapsed_ms = (time.perf_counter() - started_s) * 1000.0
        return detections, elapsed_ms

    def close(self) -> None:
        if self._runtime is not None:
            try:
                self._runtime.release()
            finally:
                self._runtime = None
