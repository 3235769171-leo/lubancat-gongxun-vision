#!/usr/bin/env python3
"""固定高位视角下的转盘物料颜色、位置和低速状态检测。

本模块只处理已经完成畸变矫正的 BGR 图像。低位转盘圆心不能在摄像头
抬起后继续使用，因此高位视角单独保存一个物料活动区和左、右、下三个
抓取区。检测器在活动区内识别全部物料，再用三个抓取区确定协议位置。

吸收改进要点：
1. HSV + CIE LAB 双空间门控与重叠像素消歧，抑制黑色吞暗蓝/亮底色、蓝与浅蓝串色。
2. 跨颜色空间 NMS 去重，保证同一物理物块不会产生重叠双框。
3. One-Euro 自适应低通滤波 + 跨帧时间窗测速，消除静止轮廓抖动导致的假运动/不收敛。
4. 短时速度外推入框门控（Lookahead Gate），确认物块在机械臂动作窗口内不会滑出抓取区。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import itertools
import json
import math
import os
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np

from 颜色标定 import (
    DEFAULT_BLACK_MAX_LAB_CHROMA,
    DEFAULT_BLACK_MAX_LAB_L,
    DEFAULT_CHROMATIC_MIN_LAB_CHROMA,
    make_all_color_masks,
    validate_color_config,
)


SLOT_NAMES = ("left", "right", "down")
COLOR_NAMES = {
    0: "empty",
    1: "red",
    2: "yellow",
    3: "blue",
    4: "green",
    5: "black",
    6: "light_blue",
}

DEFAULT_DEDUP_CENTER_DISTANCE_PX = 45.0
DEFAULT_DEDUP_IOU_THRESHOLD = 0.35
DEFAULT_ONE_EURO_MIN_CUTOFF_HZ = 1.2
DEFAULT_ONE_EURO_BETA = 0.035
DEFAULT_ONE_EURO_D_CUTOFF_HZ = 1.0
DEFAULT_VELOCITY_SPAN_S = 0.10
DEFAULT_GRAB_LOOKAHEAD_S = 0.08


class MaterialPickupError(ValueError):
    """高位物料配置或输入图像不满足检测要求。"""


@dataclass(frozen=True)
class MaterialRegion:
    """一件通过颜色和形状过滤的物料。"""

    color_id: int
    name: str
    center_x_px: float
    center_y_px: float
    area_px: float
    confidence: float
    bounding_box: tuple[int, int, int, int]
    contour: object


@dataclass(frozen=True)
class MaterialPickupDetection:
    """一帧高位物料检测结果。

    ``ready`` 表示当前帧已经积累足够的低速和位置稳定证据，可以发送
    ``slot_colors``。``detected`` 只表示活动区内找到了 1～3 件物料，
    不代表它们都已经进入三个抓取区。
    """

    detected: bool
    ready: bool
    calibrated: bool
    state: str
    material_count: int
    slot_colors: tuple[int, int, int]
    max_speed_px_s: float
    motion_confirmed: bool
    moving_frames: int
    required_moving_frames: int
    low_speed_frames: int
    required_low_speed_frames: int
    processing_ms: float
    detail: str
    regions: tuple[MaterialRegion, ...] = ()
    debug_thumbnail: object = None

    @property
    def stable(self) -> bool:
        """与现有检测结果保持一致的稳定状态别名。"""

        return self.ready


class _OneEuroFilter1D:
    """连续时间自适应低通滤波：静止强抑抖，运动自动提频减滞后。"""

    def __init__(
        self,
        min_cutoff_hz: float = DEFAULT_ONE_EURO_MIN_CUTOFF_HZ,
        beta: float = DEFAULT_ONE_EURO_BETA,
        d_cutoff_hz: float = DEFAULT_ONE_EURO_D_CUTOFF_HZ,
    ):
        self.min_cutoff_hz = float(min_cutoff_hz)
        self.beta = float(beta)
        self.d_cutoff_hz = float(d_cutoff_hz)
        self._ready = False
        self._x = 0.0
        self._raw_x = 0.0
        self._dx = 0.0

    @staticmethod
    def _alpha(dt: float, cutoff_hz: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(0.01, cutoff_hz))
        return 1.0 / (1.0 + tau / max(1e-4, dt))

    def reset(self) -> None:
        self._ready = False
        self._x = 0.0
        self._raw_x = 0.0
        self._dx = 0.0

    def update(self, value: float, dt: float) -> float:
        value = float(value)
        if not self._ready or dt <= 0.0:
            self._x = value
            self._raw_x = value
            self._dx = 0.0
            self._ready = True
            return value
        raw_deriv = (value - self._raw_x) / dt
        alpha_d = self._alpha(dt, self.d_cutoff_hz)
        self._dx += alpha_d * (raw_deriv - self._dx)
        cutoff = self.min_cutoff_hz + self.beta * abs(self._dx)
        alpha_x = self._alpha(dt, cutoff)
        self._x += alpha_x * (value - self._x)
        self._raw_x = value
        return self._x


class _TrackedMaterial:
    """单件物料的滤波轨迹与跨帧测速历史。"""

    def __init__(
        self,
        color_id: int,
        x_px: float,
        y_px: float,
        timestamp_s: float,
        *,
        min_cutoff_hz: float,
        beta: float,
        d_cutoff_hz: float,
    ):
        self.color_id = int(color_id)
        self.filter_x = _OneEuroFilter1D(min_cutoff_hz, beta, d_cutoff_hz)
        self.filter_y = _OneEuroFilter1D(min_cutoff_hz, beta, d_cutoff_hz)
        fx = self.filter_x.update(x_px, 0.0)
        fy = self.filter_y.update(y_px, 0.0)
        self.raw_x = float(x_px)
        self.raw_y = float(y_px)
        self.filtered_x = fx
        self.filtered_y = fy
        self.vx_px_s = 0.0
        self.vy_px_s = 0.0
        self.history: deque[tuple[float, float, float]] = deque(maxlen=16)
        self.history.append((float(timestamp_s), fx, fy))

    def update(
        self, x_px: float, y_px: float, timestamp_s: float, velocity_span_s: float
    ) -> float:
        last_t = self.history[-1][0]
        dt = max(1e-4, float(timestamp_s - last_t))
        fx = self.filter_x.update(x_px, dt)
        fy = self.filter_y.update(y_px, dt)
        self.raw_x = float(x_px)
        self.raw_y = float(y_px)
        self.filtered_x = fx
        self.filtered_y = fy

        # 选取达到 velocity_span_s 的最近历史锚点；刚起步不足窗口时用最早样本。
        anchor_t, anchor_x, anchor_y = self.history[0]
        for hist_t, hist_x, hist_y in reversed(self.history):
            if timestamp_s - hist_t >= velocity_span_s:
                anchor_t, anchor_x, anchor_y = hist_t, hist_x, hist_y
                break
        span_dt = max(1e-4, float(timestamp_s - anchor_t))
        self.vx_px_s = (fx - anchor_x) / span_dt
        self.vy_px_s = (fy - anchor_y) / span_dt
        self.history.append((float(timestamp_s), fx, fy))
        return math.hypot(self.vx_px_s, self.vy_px_s)


def build_default_material_pickup_config() -> dict:
    """构造未标定的安全默认配置。

    未标定配置可以被主程序加载，但检测器绝不会给出 ``ready=True``。
    独立标定工具写入四个区域后会把 ``calibrated`` 改为 ``True``。
    """

    return {
        "format_version": 1,
        "image_width": 1280,
        "image_height": 720,
        "calibrated": False,
        "regions": {
            "workspace": None,
            "left": None,
            "right": None,
            "down": None,
        },
        "detection": {
            "processing_scale": 0.5,
            "open_kernel_px": 5,
            "close_kernel_px": 11,
            "minimum_area_px": 450.0,
            "maximum_area_px": 26000.0,
            "minimum_dimension_px": 18.0,
            "maximum_dimension_px": 210.0,
            "maximum_aspect_ratio": 2.35,
            "minimum_solidity": 0.55,
            "minimum_extent": 0.28,
            "maximum_material_count": 3,
            "slot_interior_margin_px": 5.0,
            "maximum_match_distance_px": 80.0,
            "dedup_center_distance_px": DEFAULT_DEDUP_CENTER_DISTANCE_PX,
            "dedup_iou_threshold": DEFAULT_DEDUP_IOU_THRESHOLD,
            "lab_guard_enabled": True,
            "black_max_lab_l": DEFAULT_BLACK_MAX_LAB_L,
            "black_max_lab_chroma": DEFAULT_BLACK_MAX_LAB_CHROMA,
            "chromatic_min_lab_chroma": DEFAULT_CHROMATIC_MIN_LAB_CHROMA,
        },
        "motion": {
            "moving_speed_px_s": 38.0,
            "required_moving_frames": 2,
            "near_stop_speed_px_s": 22.0,
            "required_low_speed_frames": 3,
            "minimum_frame_interval_s": 0.015,
            "maximum_frame_interval_s": 0.30,
            "velocity_span_s": DEFAULT_VELOCITY_SPAN_S,
            "grab_lookahead_s": DEFAULT_GRAB_LOOKAHEAD_S,
            "one_euro_min_cutoff_hz": DEFAULT_ONE_EURO_MIN_CUTOFF_HZ,
            "one_euro_beta": DEFAULT_ONE_EURO_BETA,
            "one_euro_d_cutoff_hz": DEFAULT_ONE_EURO_D_CUTOFF_HZ,
        },
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise MaterialPickupError(message)


def _normalise_rectangle(value, name: str, width: int, height: int) -> dict:
    try:
        rectangle = {
            "x": int(value["x"]),
            "y": int(value["y"]),
            "width": int(value["width"]),
            "height": int(value["height"]),
        }
    except (KeyError, TypeError, ValueError) as error:
        raise MaterialPickupError(f"{name}区域格式无效") from error
    _require(rectangle["width"] > 0 and rectangle["height"] > 0,
             f"{name}区域宽高必须大于0")
    _require(rectangle["x"] >= 0 and rectangle["y"] >= 0,
             f"{name}区域不能超出图像左上边界")
    _require(
        rectangle["x"] + rectangle["width"] <= width
        and rectangle["y"] + rectangle["height"] <= height,
        f"{name}区域超出{width}x{height}图像边界",
    )
    return rectangle


def _contains(outer: dict, inner: dict) -> bool:
    return bool(
        inner["x"] >= outer["x"]
        and inner["y"] >= outer["y"]
        and inner["x"] + inner["width"]
        <= outer["x"] + outer["width"]
        and inner["y"] + inner["height"]
        <= outer["y"] + outer["height"]
    )


def _overlap(first: dict, second: dict) -> bool:
    return bool(
        max(first["x"], second["x"])
        < min(first["x"] + first["width"],
              second["x"] + second["width"])
        and max(first["y"], second["y"])
        < min(first["y"] + first["height"],
              second["y"] + second["height"])
    )


def _bbox_iou(
    first: tuple[int, int, int, int], second: tuple[int, int, int, int]
) -> float:
    x1, y1, w1, h1 = first
    x2, y2, w2, h2 = second
    inter_w = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
    inter_h = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter_area = float(inter_w * inter_h)
    union_area = float(w1 * h1 + w2 * h2) - inter_area
    return inter_area / max(1.0, union_area)


def validate_material_pickup_config(document: dict) -> dict:
    """严格校验高位区域、形态参数和低速参数（兼容旧版与扩展可选字段）。"""

    try:
        _require(isinstance(document, dict), "物料配置根节点必须是对象")
        _require(int(document["format_version"]) == 1,
                 "不支持的物料配置版本")
        width = int(document["image_width"])
        height = int(document["image_height"])
        _require((width, height) == (1280, 720),
                 "物料配置分辨率必须为1280x720")
        calibrated = document["calibrated"]
        _require(isinstance(calibrated, bool), "calibrated必须为布尔值")
        regions = document["regions"]
        _require(isinstance(regions, dict), "regions必须是对象")
        expected = {"workspace", *SLOT_NAMES}
        _require(set(regions) == expected, "必须配置活动区和左/右/下三区")

        rectangles = {}
        if calibrated:
            for name in ("workspace", *SLOT_NAMES):
                rectangles[name] = _normalise_rectangle(
                    regions[name], name, width, height
                )
            workspace = rectangles["workspace"]
            for slot_name in SLOT_NAMES:
                _require(_contains(workspace, rectangles[slot_name]),
                         f"{slot_name}抓取区必须完全位于活动区内")
            for first, second in itertools.combinations(SLOT_NAMES, 2):
                _require(not _overlap(rectangles[first], rectangles[second]),
                         f"{first}与{second}抓取区不能重叠")
        else:
            _require(all(regions[name] is None
                         for name in ("workspace", *SLOT_NAMES)),
                     "未标定配置的四个区域必须为null")

        detection = document["detection"]
        scale = float(detection["processing_scale"])
        _require(0.25 <= scale <= 1.0, "processing_scale必须在0.25～1.0")
        for key in ("open_kernel_px", "close_kernel_px"):
            value = int(detection[key])
            _require(value >= 1 and value % 2 == 1,
                     f"{key}必须是正奇数")
        minimum_area = float(detection["minimum_area_px"])
        maximum_area = float(detection["maximum_area_px"])
        _require(0.0 < minimum_area < maximum_area, "物料面积范围无效")
        minimum_dimension = float(detection["minimum_dimension_px"])
        maximum_dimension = float(detection["maximum_dimension_px"])
        _require(0.0 < minimum_dimension < maximum_dimension,
                 "物料尺寸范围无效")
        _require(float(detection["maximum_aspect_ratio"]) >= 1.0,
                 "maximum_aspect_ratio不能小于1")
        _require(0.0 < float(detection["minimum_solidity"]) <= 1.0,
                 "minimum_solidity必须在0～1")
        _require(0.0 < float(detection["minimum_extent"]) <= 1.0,
                 "minimum_extent必须在0～1")
        _require(int(detection["maximum_material_count"]) == 3,
                 "当前协议最多支持3件物料")
        margin = float(detection["slot_interior_margin_px"])
        _require(margin >= 0.0, "抓取区内部边距不能为负数")
        _require(float(detection["maximum_match_distance_px"]) > 0.0,
                 "跨帧匹配距离必须大于0")
        dedup_dist = float(detection.get(
            "dedup_center_distance_px", DEFAULT_DEDUP_CENTER_DISTANCE_PX
        ))
        _require(dedup_dist >= 0.0, "去重中心间距不能为负数")
        dedup_iou = float(detection.get(
            "dedup_iou_threshold", DEFAULT_DEDUP_IOU_THRESHOLD
        ))
        _require(0.0 < dedup_iou <= 1.0, "去重IoU阈值必须在(0, 1]")
        if "lab_guard_enabled" in detection:
            _require(isinstance(detection["lab_guard_enabled"], bool),
                     "lab_guard_enabled必须为布尔值")
        _require(1 <= int(detection.get("black_max_lab_l", DEFAULT_BLACK_MAX_LAB_L)) <= 255,
                 "black_max_lab_l必须在1～255")
        _require(0 <= int(detection.get("black_max_lab_chroma", DEFAULT_BLACK_MAX_LAB_CHROMA)) <= 127,
                 "black_max_lab_chroma必须在0～127")
        _require(0 <= int(detection.get("chromatic_min_lab_chroma", DEFAULT_CHROMATIC_MIN_LAB_CHROMA)) <= 127,
                 "chromatic_min_lab_chroma必须在0～127")

        if calibrated:
            for slot_name in SLOT_NAMES:
                rectangle = rectangles[slot_name]
                _require(
                    margin * 2 < min(rectangle["width"], rectangle["height"]),
                    f"{slot_name}抓取区小于两倍内部边距",
                )

        motion = document["motion"]
        moving_speed = float(motion["moving_speed_px_s"])
        near_stop_speed = float(motion["near_stop_speed_px_s"])
        _require(moving_speed > near_stop_speed,
                 "转动确认速度必须大于接近停稳速度")
        _require(int(motion["required_moving_frames"]) >= 1,
                 "转动确认帧数必须大于0")
        _require(near_stop_speed > 0.0,
                 "低速阈值必须大于0")
        _require(int(motion["required_low_speed_frames"]) >= 1,
                 "低速确认帧数必须大于0")
        minimum_interval = float(motion["minimum_frame_interval_s"])
        maximum_interval = float(motion["maximum_frame_interval_s"])
        _require(0.0 < minimum_interval < maximum_interval,
                 "有效帧间隔范围无效")
        _require(float(motion.get("velocity_span_s", DEFAULT_VELOCITY_SPAN_S)) >= 0.0,
                 "velocity_span_s不能为负数")
        _require(float(motion.get("grab_lookahead_s", DEFAULT_GRAB_LOOKAHEAD_S)) >= 0.0,
                 "grab_lookahead_s不能为负数")
        _require(float(motion.get("one_euro_min_cutoff_hz", DEFAULT_ONE_EURO_MIN_CUTOFF_HZ)) > 0.0,
                 "one_euro_min_cutoff_hz必须大于0")
        _require(float(motion.get("one_euro_beta", DEFAULT_ONE_EURO_BETA)) >= 0.0,
                 "one_euro_beta不能为负数")
        _require(float(motion.get("one_euro_d_cutoff_hz", DEFAULT_ONE_EURO_D_CUTOFF_HZ)) > 0.0,
                 "one_euro_d_cutoff_hz必须大于0")
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, MaterialPickupError):
            raise
        raise MaterialPickupError("物料配置字段格式无效") from error
    return document


def load_material_pickup_config(path: Path | str) -> dict:
    """读取并校验高位物料 JSON 配置。"""

    resolved = Path(path).expanduser().resolve()
    try:
        document = json.loads(resolved.read_text(encoding="utf-8"))
    except OSError as error:
        raise MaterialPickupError(
            f"无法读取物料配置：{resolved}: {error}"
        ) from error
    except json.JSONDecodeError as error:
        raise MaterialPickupError(f"物料配置不是有效JSON：{resolved}") from error
    return validate_material_pickup_config(document)


def save_material_pickup_config(path: Path | str, document: dict) -> None:
    """在同目录原子保存配置，避免中断时留下半个 JSON。"""

    validate_material_pickup_config(document)
    resolved = Path(path).expanduser().resolve()
    _require(resolved.parent.is_dir(), f"配置目录不存在：{resolved.parent}")
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=resolved.parent,
            prefix=f".{resolved.name}.", suffix=".tmp", delete=False,
        ) as temporary:
            temporary_name = temporary.name
            json.dump(document, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.chmod(temporary_name, 0o644)
        os.replace(temporary_name, resolved)
    except OSError as error:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink(missing_ok=True)
            except OSError:
                pass
        raise MaterialPickupError(f"无法保存物料配置：{resolved}: {error}") from error


def _point_in_rectangle(
    x_value: float, y_value: float, rectangle: dict, margin: float = 0.0
) -> bool:
    return bool(
        rectangle["x"] + margin <= x_value
        < rectangle["x"] + rectangle["width"] - margin
        and rectangle["y"] + margin <= y_value
        < rectangle["y"] + rectangle["height"] - margin
    )


class MaterialPickupDetector:
    """检测 1～3 件物料，并在接近停稳时输出三个位置颜色。"""

    def __init__(self, config: dict, color_config: dict):
        self.config = validate_material_pickup_config(config)
        self.color_config = validate_color_config(color_config)
        self.reset()

    def reset(self) -> None:
        """清除跨帧匹配和低速历史，不保留旧位置。"""

        self._previous_regions: tuple[MaterialRegion, ...] = ()
        self._tracks: tuple[_TrackedMaterial, ...] = ()
        self._previous_timestamp_s: float | None = None
        self._previous_slots: tuple[int, int, int] | None = None
        self._motion_confirmed = False
        self._moving_frames = 0
        self._low_speed_frames = 0

    def _empty_result(
        self, started_s: float, state: str, detail: str,
        *, calibrated: bool = True, regions=(), slots=(0, 0, 0),
        speed=0.0, debug_thumbnail=None,
    ) -> MaterialPickupDetection:
        return MaterialPickupDetection(
            detected=bool(regions), ready=False, calibrated=calibrated,
            state=state, material_count=len(regions),
            slot_colors=tuple(slots), max_speed_px_s=float(speed),
            motion_confirmed=self._motion_confirmed,
            moving_frames=self._moving_frames,
            required_moving_frames=int(
                self.config["motion"]["required_moving_frames"]
            ),
            low_speed_frames=self._low_speed_frames,
            required_low_speed_frames=int(
                self.config["motion"]["required_low_speed_frames"]
            ),
            processing_ms=(time.perf_counter() - started_s) * 1000.0,
            detail=detail, regions=tuple(regions),
            debug_thumbnail=debug_thumbnail,
        )

    @staticmethod
    def _scaled_kernel(full_size: int, scale: float) -> int:
        value = max(1, int(round(full_size * scale)))
        return value if value % 2 else value + 1

    def _in_any_slot(self, x_px: float, y_px: float) -> bool:
        regions_cfg = self.config["regions"]
        return any(
            _point_in_rectangle(x_px, y_px, regions_cfg[name], 0.0)
            for name in SLOT_NAMES
        )

    def _deduplicate_candidates(
        self, candidates: list[MaterialRegion]
    ) -> tuple[MaterialRegion, ...]:
        """跨颜色空间去重（NMS），并滤除大物块旁边的边缘微弱碎斑。"""

        if len(candidates) <= 1:
            return tuple(candidates)
        detection = self.config["detection"]
        min_dist = float(detection.get(
            "dedup_center_distance_px", DEFAULT_DEDUP_CENTER_DISTANCE_PX
        ))
        iou_limit = float(detection.get(
            "dedup_iou_threshold", DEFAULT_DEDUP_IOU_THRESHOLD
        ))
        ranked = sorted(
            candidates,
            key=lambda item: (
                self._in_any_slot(item.center_x_px, item.center_y_px),
                item.area_px * (0.4 + 0.6 * item.confidence),
            ),
            reverse=True,
        )
        kept: list[MaterialRegion] = []
        for candidate in ranked:
            duplicate = False
            for existing in kept:
                dist = math.hypot(
                    candidate.center_x_px - existing.center_x_px,
                    candidate.center_y_px - existing.center_y_px,
                )
                if (
                    (min_dist > 0.0 and dist < min_dist)
                    or _bbox_iou(candidate.bounding_box, existing.bounding_box) > iou_limit
                ):
                    duplicate = True
                    break
            if not duplicate:
                kept.append(candidate)

        max_count = int(detection["maximum_material_count"])
        if len(kept) > max_count:
            # 若存在3个明显主物块，仅剔除位于抓取区外且面积远小于主物块的边缘噪点；
            # 若真有4个正常尺寸物块在场上，仍保留以触发 AMBIGUOUS 安全告警。
            areas = sorted((item.area_px for item in kept), reverse=True)
            anchor_area = areas[max_count - 1]
            kept = [
                item for item in kept
                if self._in_any_slot(item.center_x_px, item.center_y_px)
                or item.area_px >= 0.30 * anchor_area
            ]

        return tuple(sorted(
            kept,
            key=lambda item: (item.color_id, item.center_x_px, item.center_y_px),
        ))

    def _find_regions(self, frame: np.ndarray) -> tuple[MaterialRegion, ...]:
        detection = self.config["detection"]
        workspace = self.config["regions"]["workspace"]
        x0, y0 = workspace["x"], workspace["y"]
        width, height = workspace["width"], workspace["height"]
        cropped = frame[y0:y0 + height, x0:x0 + width]
        scale = float(detection["processing_scale"])
        if scale < 1.0:
            working = cv2.resize(
                cropped, None, fx=scale, fy=scale,
                interpolation=cv2.INTER_AREA,
            )
        else:
            working = cropped
        lab_guard = bool(detection.get("lab_guard_enabled", True))
        masks = make_all_color_masks(
            working,
            self.color_config,
            validate=False,
            lab_guard=lab_guard,
            exclusive=True,
            black_max_lab_l=int(detection.get(
                "black_max_lab_l", DEFAULT_BLACK_MAX_LAB_L
            )),
            black_max_lab_chroma=int(detection.get(
                "black_max_lab_chroma", DEFAULT_BLACK_MAX_LAB_CHROMA
            )),
            chromatic_min_lab_chroma=int(detection.get(
                "chromatic_min_lab_chroma", DEFAULT_CHROMATIC_MIN_LAB_CHROMA
            )),
        )
        open_size = self._scaled_kernel(
            int(detection["open_kernel_px"]), scale
        )
        close_size = self._scaled_kernel(
            int(detection["close_kernel_px"]), scale
        )
        open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (open_size, open_size)
        )
        close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (close_size, close_size)
        )

        debug_colors = {
            1: (0, 0, 255),
            2: (0, 255, 255),
            3: (255, 0, 0),
            4: (0, 255, 0),
            5: (255, 255, 255),  # 黑色目标在右下角调试小图中用白色高亮显示
            6: (255, 255, 0),
        }
        debug_canvas = np.zeros((*working.shape[:2], 3), dtype=np.uint8)
        candidates: list[MaterialRegion] = []
        scale_area = scale * scale
        for color_id, raw_mask in masks.items():
            if not np.any(raw_mask):
                continue
            mask = cv2.morphologyEx(
                raw_mask, cv2.MORPH_OPEN, open_kernel
            )
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, close_kernel
            )
            if int(color_id) in debug_colors:
                debug_canvas[mask > 0] = debug_colors[int(color_id)]
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for contour in contours:
                working_area = float(cv2.contourArea(contour))
                area = working_area / scale_area
                if not (
                    float(detection["minimum_area_px"]) <= area
                    <= float(detection["maximum_area_px"])
                ):
                    continue
                bx, by, bw, bh = cv2.boundingRect(contour)
                full_width, full_height = bw / scale, bh / scale
                if (
                    min(full_width, full_height)
                    < float(detection["minimum_dimension_px"])
                    or max(full_width, full_height)
                    > float(detection["maximum_dimension_px"])
                ):
                    continue
                aspect = max(full_width, full_height) / max(
                    1.0, min(full_width, full_height)
                )
                if aspect > float(detection["maximum_aspect_ratio"]):
                    continue
                hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
                if hull_area <= 0.0:
                    continue
                solidity = working_area / hull_area
                extent = working_area / max(1.0, float(bw * bh))
                if (
                    solidity < float(detection["minimum_solidity"])
                    or extent < float(detection["minimum_extent"])
                ):
                    continue
                moments = cv2.moments(contour)
                if abs(moments["m00"]) < 1e-6:
                    continue
                local_x = float(moments["m10"] / moments["m00"]) / scale
                local_y = float(moments["m01"] / moments["m00"]) / scale
                center_x, center_y = local_x + x0, local_y + y0
                bbox_x = int(round(bx / scale + x0))
                bbox_y = int(round(by / scale + y0))
                bbox_w = int(round(full_width))
                bbox_h = int(round(full_height))
                if int(color_id) == 5 and not self._in_any_slot(center_x, center_y):
                    # 矩形活动区四角常拍到转盘外的深色车架/桌面；贴死活动区外边界的黑色块属于外部背景。
                    touches_border = (
                        bbox_x <= x0 + 3
                        or bbox_y <= y0 + 3
                        or bbox_x + bbox_w >= x0 + width - 3
                        or bbox_y + bbox_h >= y0 + height - 3
                    )
                    if touches_border:
                        continue
                full_contour = np.rint(
                    contour.astype(np.float32) / scale
                ).astype(np.int32)
                full_contour += np.asarray([[[x0, y0]]], dtype=np.int32)
                confidence = max(0.0, min(
                    1.0,
                    0.55 * solidity + 0.45 * min(1.0, extent / 0.75),
                ))
                candidates.append(MaterialRegion(
                    color_id=int(color_id), name=COLOR_NAMES[int(color_id)],
                    center_x_px=center_x, center_y_px=center_y,
                    area_px=area, confidence=confidence,
                    bounding_box=(bbox_x, bbox_y, bbox_w, bbox_h),
                    contour=full_contour,
                ))
        thumb_w = 210
        thumb_h = max(60, int(round(working.shape[0] * thumb_w / max(1, working.shape[1]))))
        self._last_debug_thumbnail = cv2.resize(
            debug_canvas, (thumb_w, thumb_h), interpolation=cv2.INTER_NEAREST
        )
        return self._deduplicate_candidates(candidates)

    def _assign_slots(
        self,
        regions: tuple[MaterialRegion, ...],
        velocities: tuple[tuple[float, float], ...] | None = None,
    ) -> tuple[tuple[int, int, int] | None, str]:
        margin = float(
            self.config["detection"]["slot_interior_margin_px"]
        )
        lookahead_s = float(
            self.config["motion"].get("grab_lookahead_s", DEFAULT_GRAB_LOOKAHEAD_S)
        )
        assignments: dict[str, MaterialRegion] = {}
        for index, region in enumerate(regions):
            matched = [
                name for name in SLOT_NAMES
                if _point_in_rectangle(
                    region.center_x_px, region.center_y_px,
                    self.config["regions"][name], margin,
                )
            ]
            if len(matched) != 1:
                if not matched:
                    return None, f"{region.name}尚未唯一进入抓取区"
                return None, f"{region.name}位于抓取区重叠边界"
            name = matched[0]
            if velocities is not None and lookahead_s > 0.0:
                vx, vy = velocities[index]
                pred_x = region.center_x_px + vx * lookahead_s
                pred_y = region.center_y_px + vy * lookahead_s
                if not _point_in_rectangle(
                    pred_x, pred_y, self.config["regions"][name], margin * 0.5
                ):
                    return None, f"{region.name}短时外推将滑出{name}抓取区"
            if name in assignments:
                return None, f"{name}抓取区内检测到多件物料"
            assignments[name] = region
        return tuple(
            assignments[name].color_id if name in assignments else 0
            for name in SLOT_NAMES
        ), "位置归属有效"

    def _build_tracks(
        self, regions: tuple[MaterialRegion, ...], timestamp_s: float
    ) -> tuple[_TrackedMaterial, ...]:
        motion = self.config["motion"]
        min_cutoff = float(motion.get(
            "one_euro_min_cutoff_hz", DEFAULT_ONE_EURO_MIN_CUTOFF_HZ
        ))
        beta = float(motion.get("one_euro_beta", DEFAULT_ONE_EURO_BETA))
        d_cutoff = float(motion.get(
            "one_euro_d_cutoff_hz", DEFAULT_ONE_EURO_D_CUTOFF_HZ
        ))
        return tuple(
            _TrackedMaterial(
                region.color_id,
                region.center_x_px,
                region.center_y_px,
                timestamp_s,
                min_cutoff_hz=min_cutoff,
                beta=beta,
                d_cutoff_hz=d_cutoff,
            )
            for region in regions
        )

    def _match_and_update_tracks(
        self, current: tuple[MaterialRegion, ...], timestamp_s: float
    ) -> tuple[float | None, tuple[tuple[float, float], ...] | None]:
        tracks = self._tracks
        if len(current) != len(tracks) or not current:
            return None, None
        maximum_distance = float(
            self.config["detection"]["maximum_match_distance_px"]
        )
        best_order: tuple[int, ...] | None = None
        best_total = math.inf
        # 最多只有三件物料，穷举 3! 种匹配比引入额外依赖更简单可靠。
        for order in itertools.permutations(range(len(current))):
            total = 0.0
            valid = True
            for track_index, new_index in enumerate(order):
                track = tracks[track_index]
                new = current[new_index]
                if track.color_id != new.color_id:
                    valid = False
                    break
                distance = math.hypot(
                    new.center_x_px - track.raw_x,
                    new.center_y_px - track.raw_y,
                )
                if distance > maximum_distance:
                    valid = False
                    break
                total += distance
            if valid and total < best_total:
                best_total = total
                best_order = order
        if best_order is None:
            return None, None

        velocity_span_s = float(
            self.config["motion"].get("velocity_span_s", DEFAULT_VELOCITY_SPAN_S)
        )
        reordered_tracks: list[_TrackedMaterial | None] = [None] * len(current)
        velocities: list[tuple[float, float]] = [(0.0, 0.0)] * len(current)
        speeds: list[float] = []
        for track_index, new_index in enumerate(best_order):
            track = tracks[track_index]
            region = current[new_index]
            speed = track.update(
                region.center_x_px, region.center_y_px, timestamp_s, velocity_span_s
            )
            speeds.append(speed)
            reordered_tracks[new_index] = track
            velocities[new_index] = (track.vx_px_s, track.vy_px_s)
        self._tracks = tuple(reordered_tracks)  # type: ignore[arg-type]
        return max(speeds, default=0.0), tuple(velocities)

    def _clear_tracking_baseline(self, timestamp_s):
        """漏检或物料过多时重建测速基线，但保留本周期已经转动的事实。"""
        self._previous_regions = ()
        self._tracks = ()
        self._previous_timestamp_s = timestamp_s
        self._previous_slots = None
        self._moving_frames = 0
        self._low_speed_frames = 0

    def _update_motion(self, regions, timestamp_s):
        """速度单位px/s。依次检查时间、匹配、转动、减速、外推入框和位置稳定。"""
        motion = self.config["motion"]
        raw_slots, raw_detail = self._assign_slots(regions)

        if self._previous_timestamp_s is None or not self._tracks:
            self._tracks = self._build_tracks(regions, timestamp_s)
            self._moving_frames = 0
            self._low_speed_frames = 0
            return 0.0, raw_slots, "WAITING_FOR_MOTION", "已建立跟踪基线，必须先观察到转盘转动"

        interval_s = timestamp_s - self._previous_timestamp_s
        baseline_state = "ACQUIRING" if self._motion_confirmed else "WAITING_FOR_MOTION"
        if not (float(motion["minimum_frame_interval_s"]) <= interval_s
                <= float(motion["maximum_frame_interval_s"])):
            self._tracks = self._build_tracks(regions, timestamp_s)
            self._moving_frames = 0
            self._low_speed_frames = 0
            return 0.0, raw_slots, baseline_state, f"帧间隔{interval_s:.3f}s无效，已重建跟踪基线"

        matched_speed, velocities = self._match_and_update_tracks(regions, timestamp_s)
        if matched_speed is None:
            self._tracks = self._build_tracks(regions, timestamp_s)
            self._moving_frames = 0
            self._low_speed_frames = 0
            return 0.0, raw_slots, baseline_state, "物料数量或颜色变化，重新建立测速基线"

        speed = float(matched_speed)
        moving_threshold = float(motion["moving_speed_px_s"])
        near_stop_threshold = float(motion["near_stop_speed_px_s"])
        if speed >= moving_threshold:
            self._moving_frames += 1
            self._low_speed_frames = 0
            required_moving = int(motion["required_moving_frames"])
            if self._moving_frames >= required_moving:
                self._motion_confirmed = True
                self._moving_frames = required_moving
                return speed, raw_slots, "MOVING", f"已确认转盘转动，速度{speed:.1f}px/s，等待减速"
            detail = f"转动证据{self._moving_frames}/{required_moving}，速度{speed:.1f}px/s"
            return speed, raw_slots, "CONFIRMING_MOTION", detail

        # 初始静止不能视为本次转动结束，必须先见过运动。
        if not self._motion_confirmed:
            self._moving_frames = 0
            self._low_speed_frames = 0
            detail = f"当前{speed:.1f}px/s；尚未观察到本周期转动，禁止上报"
            return speed, raw_slots, "WAITING_FOR_MOTION", detail
        if speed > near_stop_threshold:
            self._low_speed_frames = 0
            return speed, raw_slots, "SETTLING", f"转盘正在减速，当前{speed:.1f}px/s"

        # 同时核对当前未滤波质心与短时速度外推位置，确保动作期间不滑出抓取框。
        slots, assignment_detail = self._assign_slots(regions, velocities=velocities)
        if slots is None:
            self._low_speed_frames = 0
            return speed, None, "POSITIONING", assignment_detail
        if slots != self._previous_slots:
            self._low_speed_frames = 0
            return speed, slots, "POSITIONING", "抓取位置颜色刚发生变化，重新确认"

        self._low_speed_frames += 1
        detail = f"低速证据{self._low_speed_frames}/{int(motion['required_low_speed_frames'])}"
        return speed, slots, "NEAR_STOP", detail

    def detect(
        self, frame: np.ndarray, timestamp: float | None = None
    ) -> MaterialPickupDetection:
        """处理一张新鲜矫正帧并更新低速确认状态。"""

        started_s = time.perf_counter()
        if not bool(self.config["calibrated"]):
            self.reset()
            return self._empty_result(
                started_s, "UNCALIBRATED",
                "请先运行 物料抓取区域标定.py 完成高位四区域标定",
                calibrated=False,
            )
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise MaterialPickupError("物料识别要求BGR三通道图像")
        expected = (
            int(self.config["image_width"]),
            int(self.config["image_height"]),
        )
        if (frame.shape[1], frame.shape[0]) != expected:
            raise MaterialPickupError(
                f"物料配置适用于{expected[0]}x{expected[1]}，"
                f"当前画面为{frame.shape[1]}x{frame.shape[0]}"
            )
        timestamp_s = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(timestamp_s):
            raise MaterialPickupError("物料检测时间戳必须是有限数值")

        # 1. HSV+LAB 分色 → 开闭运算 → 轮廓筛选 → 跨颜色空间 NMS 去重。
        regions = self._find_regions(frame)
        maximum_count = int(
            self.config["detection"]["maximum_material_count"]
        )
        if not regions:
            # 一次短暂漏检会使测速基线失效，但已经在本周期确认过的转动
            # 事实仍然保留。摄像头物理断线会由主程序调用 reset()，届时
            # 才要求重新观察完整的“转动→低速”过程。
            self._clear_tracking_baseline(timestamp_s)
            return self._empty_result(
                started_s, "SEARCHING", "活动区内未找到可靠物料",
                debug_thumbnail=getattr(self, "_last_debug_thumbnail", None),
            )
        if len(regions) > maximum_count:
            self._clear_tracking_baseline(timestamp_s)
            return self._empty_result(
                started_s, "AMBIGUOUS",
                f"检测到{len(regions)}个候选，超过协议上限{maximum_count}",
                regions=regions,
                debug_thumbnail=getattr(self, "_last_debug_thumbnail", None),
            )

        # 2. One-Euro 滤波测速 + 短时外推入框校验；只有同一周期确认转动后才能 READY。
        speed, slots, state, detail = self._update_motion(regions, timestamp_s)
        motion = self.config["motion"]

        # 3. 保存本帧基线，组合检测结果；发送是否成功由主程序决定。
        self._previous_regions = regions
        self._previous_timestamp_s = timestamp_s
        self._previous_slots = slots
        required = int(motion["required_low_speed_frames"])
        ready = bool(
            self._motion_confirmed
            and slots is not None
            and self._low_speed_frames >= required
        )
        if ready:
            state = "READY"
            detail = "物料已接近停稳且三个位置归属稳定，可上报一次"
        return MaterialPickupDetection(
            detected=True, ready=ready, calibrated=True, state=state,
            material_count=len(regions),
            slot_colors=slots if slots is not None else (0, 0, 0),
            max_speed_px_s=float(speed),
            motion_confirmed=self._motion_confirmed,
            moving_frames=self._moving_frames,
            required_moving_frames=int(motion["required_moving_frames"]),
            low_speed_frames=self._low_speed_frames,
            required_low_speed_frames=required,
            processing_ms=(time.perf_counter() - started_s) * 1000.0,
            detail=detail, regions=regions,
            debug_thumbnail=getattr(self, "_last_debug_thumbnail", None),
        )


def draw_material_pickup_detection(
    frame: np.ndarray, result: MaterialPickupDetection, config: dict
) -> np.ndarray:
    """在预览中绘制四个区域、物料轮廓和低速状态。"""

    if bool(config.get("calibrated")):
        colors = {
            "workspace": (160, 160, 160),
            "left": (0, 220, 255),
            "right": (255, 180, 0),
            "down": (180, 0, 255),
        }
        for name in ("workspace", *SLOT_NAMES):
            rectangle = config["regions"][name]
            first = (rectangle["x"], rectangle["y"])
            second = (
                rectangle["x"] + rectangle["width"],
                rectangle["y"] + rectangle["height"],
            )
            cv2.rectangle(frame, first, second, colors[name], 2)
            cv2.putText(
                frame, name.upper(), (first[0] + 4, first[1] + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, colors[name], 2,
                cv2.LINE_AA,
            )
    for region in result.regions:
        cv2.drawContours(frame, [region.contour], -1, (0, 255, 0), 2)
        x_value, y_value, width, height = region.bounding_box
        cv2.rectangle(
            frame, (x_value, y_value),
            (x_value + width, y_value + height), (0, 255, 0), 1,
        )
        cv2.putText(
            frame, f"{region.color_id}:{region.name}",
            (x_value, max(18, y_value - 5)), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 255, 0), 2, cv2.LINE_AA,
        )
    status = (
        f"Material: {result.state}  Count={result.material_count}  "
        f"L/R/D={result.slot_colors}  Speed={result.max_speed_px_s:.1f}px/s  "
        f"Move={result.moving_frames}/{result.required_moving_frames}  "
        f"Low={result.low_speed_frames}/{result.required_low_speed_frames}"
    )
    cv2.rectangle(frame, (10, 62), (1060, 100), (0, 0, 0), -1)
    cv2.putText(
        frame, status, (20, 89), cv2.FONT_HERSHEY_SIMPLEX,
        0.63, (255, 255, 255), 2, cv2.LINE_AA,
    )
    thumb = getattr(result, "debug_thumbnail", None)
    if isinstance(thumb, np.ndarray) and thumb.ndim == 3:
        th, tw = thumb.shape[:2]
        fh, fw = frame.shape[:2]
        if th + 16 < fh and tw + 16 < fw:
            x0, y0 = fw - tw - 12, fh - th - 12
            frame[y0:y0 + th, x0:x0 + tw] = thumb
            cv2.rectangle(frame, (x0 - 1, y0 - 1), (x0 + tw, y0 + th), (255, 255, 255), 1)
            cv2.putText(
                frame, "6-Color Mask (Black=White)", (x0 + 4, y0 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA,
            )
    return frame
