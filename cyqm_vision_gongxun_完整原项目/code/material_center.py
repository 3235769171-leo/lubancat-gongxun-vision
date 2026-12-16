"""在整幅矫正图上找最靠近目标参考点的圆柱顶面。只提供画面坐标，不控制抓取。

斜视角下，立在转盘上的圆柱/圆台侧面会向相机光心 (W/2, H/2) 一侧延伸，
而顶面始终位于轮廓沿主轴朝外（远离光心）的一端，且其外侧半圆弧不受侧面遮挡。
因此先分割候选物料轮廓，仅用顶面外侧半圆弧做最小二乘圆拟合，再核对圆度、
内部实心度与背景对比度，避免把圆柱侧面或底座算入圆心。
"""
from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np


class MaterialCenter(NamedTuple):
    x_px: float
    y_px: float
    radius_px: float
    dx_px: float
    dy_px: float


_ANGLES = np.arange(96, dtype=np.float32) * (2 * np.pi / 96)
_RAYS = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))


def _fit_circle_ls(pts: np.ndarray) -> tuple[float, float, float] | None:
    if len(pts) < 12:
        return None
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    xm, ym = float(x.mean()), float(y.mean())
    u, v = x - xm, y - ym
    A = np.column_stack((2.0 * u, 2.0 * v, np.ones_like(u)))
    b = u * u + v * v
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx = float(sol[0] + xm)
    cy = float(sol[1] + ym)
    r2 = float(sol[2] + sol[0] ** 2 + sol[1] ** 2)
    if not np.isfinite(r2) or r2 <= 0.0:
        return None
    return cx, cy, float(np.sqrt(r2))


def _choose_top_direction(
    pts: np.ndarray,
    mx: float,
    my: float,
    cam_cx: float,
    cam_cy: float,
    val_img: np.ndarray,
    scale: float,
) -> tuple[float, float]:
    """沿轮廓主轴确定指向顶面的单位方向：偏心时朝向远离光心，近心时朝向更亮/更窄端。"""
    centered = pts - np.array([mx, my], dtype=np.float64)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    ux, uy = float(axis[0]), float(axis[1])
    norm = float(np.hypot(ux, uy))
    if norm < 1e-6:
        ux, uy = 1.0, 0.0
    else:
        ux, uy = ux / norm, uy / norm

    dx_cam, dy_cam = mx - cam_cx, my - cam_cy
    dist_cam = float(np.hypot(dx_cam, dy_cam))
    if dist_cam >= 35.0:
        if ux * dx_cam + uy * dy_cam < 0.0:
            ux, uy = -ux, -uy
        return ux, uy

    # 非常靠近光心但相机倾斜时，比较主轴两端：顶面通常更亮且（圆台）不宽于底座。
    s = centered[:, 0] * ux + centered[:, 1] * uy
    t = -centered[:, 0] * uy + centered[:, 1] * ux
    s_min, s_max = float(s.min()), float(s.max())
    span = s_max - s_min
    pos_pts = pts[s >= s_max - 0.30 * span]
    neg_pts = pts[s <= s_min + 0.30 * span]

    def _end_brightness(end_pts: np.ndarray) -> float:
        if len(end_pts) == 0:
            return 0.0
        px = int(round(float(end_pts[:, 0].mean()) * scale))
        py = int(round(float(end_pts[:, 1].mean()) * scale))
        vh, vw = val_img.shape[:2]
        x0, x1 = max(0, px - 6), min(vw, px + 7)
        y0, y1 = max(0, py - 6), min(vh, py + 7)
        patch = val_img[y0:y1, x0:x1]
        return float(patch.mean()) if patch.size else 0.0

    pos_w = float(t[s >= s_max - 0.35 * span].ptp()) if np.any(s >= s_max - 0.35 * span) else 1e9
    neg_w = float(t[s <= s_min + 0.35 * span].ptp()) if np.any(s <= s_min + 0.35 * span) else 1e9
    pos_b = _end_brightness(pos_pts)
    neg_b = _end_brightness(neg_pts)
    if (neg_b > pos_b + 8.0) or (abs(neg_b - pos_b) <= 8.0 and neg_w < pos_w * 0.92):
        ux, uy = -ux, -uy
    return ux, uy


def _fit_blob_top_circle(
    cnt: np.ndarray,
    frame: np.ndarray,
    mask_half: np.ndarray,
    val_half: np.ndarray,
    dark: bool,
    scale: float,
) -> tuple[float, float, float] | None:
    height, width = frame.shape[:2]
    cam_cx, cam_cy = width / 2.0, height / 2.0

    # 轮廓坐标从缩略图还原到原图分辨率
    pts = cnt.reshape(-1, 2).astype(np.float64) / scale
    if (pts[:, 0].min() <= 2.5 or pts[:, 0].max() >= width - 3.5 or
            pts[:, 1].min() <= 2.5 or pts[:, 1].max() >= height - 3.5):
        return None

    m = cv2.moments(cnt)
    if m["m00"] <= 0.0:
        return None
    mx = float(m["m10"] / m["m00"]) / scale
    my = float(m["m01"] / m["m00"]) / scale

    ux, uy = _choose_top_direction(pts, mx, my, cam_cx, cam_cy, val_half, scale)
    rel = pts - np.array([mx, my], dtype=np.float64)
    s = rel[:, 0] * ux + rel[:, 1] * uy
    t = -rel[:, 0] * uy + rel[:, 1] * ux
    s_max, s_min = float(s.max()), float(s.min())
    span = s_max - s_min
    perp = float(t.max() - t.min())
    if perp < 40.0 or perp > 310.0:
        return None

    oblique = span > 1.12 * perp
    if oblique:
        depth = max(32.0, min(0.55 * perp, 0.42 * span))
        cap = pts[s >= s_max - depth]
    else:
        cap = pts

    fit = _fit_circle_ls(cap)
    if fit is None:
        return None
    cx, cy, rad = fit

    # 迭代精修：斜视角下只使用顶面外侧半圆弧 (dot >= -0.05)，彻底排除圆柱侧面
    for _ in range(3):
        vx, vy = pts[:, 0] - cx, pts[:, 1] - cy
        d = np.hypot(vx, vy)
        if oblique:
            dot = (vx * ux + vy * uy) / np.maximum(d, 1e-6)
            sel = (dot >= -0.05) & (np.abs(d - rad) <= max(6.0, 0.14 * rad))
        else:
            sel = np.abs(d - rad) <= max(6.0, 0.12 * rad)
        if int(sel.sum()) < 20:
            break
        fit2 = _fit_circle_ls(pts[sel])
        if fit2 is None:
            break
        cx, cy, rad = fit2

    if not (35.0 <= rad <= 155.0):
        return None
    if min(cx, width - 1 - cx, cy, height - 1 - cy) < rad - 2.0:
        return None

    # 1. 圆度检查（过滤方形、杂乱边缘、空爪弧段）
    vx, vy = pts[:, 0] - cx, pts[:, 1] - cy
    d = np.hypot(vx, vy)
    if oblique:
        dot = (vx * ux + vy * uy) / np.maximum(d, 1e-6)
        arc_mask = (dot >= 0.0) & (np.abs(d - rad) <= max(10.0, 0.22 * rad))
        if int(arc_mask.sum()) < 18:
            return None
        angles = np.arctan2(vy[arc_mask], vx[arc_mask])
        # 检查外侧弧段覆盖角度足够宽（防止短直边被误拟合成圆）
        ang_rel = np.arctan2(
            -vx[arc_mask] * uy + vy[arc_mask] * ux,
            vx[arc_mask] * ux + vy[arc_mask] * uy,
        )
        if float(ang_rel.max() - ang_rel.min()) < np.deg2rad(105.0):
            return None
        errs = np.abs(d[arc_mask] - rad)
    else:
        errs = np.abs(d - rad)

    med_err = float(np.median(errs))
    p90_err = float(np.percentile(errs, 90))
    if med_err > max(2.8, 0.038 * rad) or p90_err > max(5.5, 0.085 * rad):
        return None

    # 2. 实心检查（排除空夹爪、转盘圆环或空心环）
    mh, mw = mask_half.shape[:2]
    rc_x, rc_y = int(round(cx * scale)), int(round(cy * scale))
    half_box = max(3, int(round(rad * scale * 0.50)))
    x0, x1 = max(0, rc_x - half_box), min(mw, rc_x + half_box + 1)
    y0, y1 = max(0, rc_y - half_box), min(mh, rc_y + half_box + 1)
    patch = mask_half[y0:y1, x0:x1]
    if patch.size == 0 or float(np.mean(patch > 0)) < 0.85:
        return None

    # 3. 外圈背景对比度检查（斜视角下只在顶面外侧弧段检查，避免侧面拉低通过率）
    ring = _RAYS[:, None, :] * np.array([0.86 * rad, 1.09 * rad], np.float32)[None, :, None]
    ring += (cx, cy)
    pixels = cv2.remap(
        frame, ring, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).astype(np.int16)
    levels = pixels.max(axis=2)
    if oblique:
        ray_keep = (_RAYS[:, 0] * ux + _RAYS[:, 1] * uy) >= -0.05
    else:
        ray_keep = np.ones(len(_RAYS), dtype=bool)
    if dark:
        if float(np.mean(levels[ray_keep, 1] > levels[ray_keep, 0] + 17)) < 0.60:
            return None
    else:
        color = levels - pixels.min(axis=2)
        if (float(np.mean(color[ray_keep, 0] >= 28)) < 0.88 or
                float(np.mean(color[ray_keep, 0] > color[ray_keep, 1] + 12)) < 0.58):
            return None

    return cx, cy, rad


def find_material_center(frame: np.ndarray, down: dict | None) -> MaterialCenter | None:
    """返回原分辨率顶面圆心及相对参考框中心的像素偏差。找不到时返回 None。"""
    if not down:
        return None
    ref_x = down["x"] + down["width"] / 2.0
    ref_y = down["y"] + down["height"] / 2.0
    scale = 0.5
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    b, g, r = cv2.split(small)
    value = cv2.max(cv2.max(b, g), r)
    chroma = cv2.subtract(value, cv2.min(cv2.min(b, g), r))

    k_open = np.ones((5, 5), np.uint8)
    k_close = np.ones((7, 7), np.uint8)
    min_area = 2800.0 * (scale * scale)
    max_area = 135000.0 * (scale * scale)

    candidates: list[tuple[float, float, float, float]] = []
    for dark, raw_mask in (
        (False, (chroma >= 32).astype(np.uint8) * 255),
        (True, ((value < 67) & (chroma < 32)).astype(np.uint8) * 255),
    ):
        mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            fit = _fit_blob_top_circle(cnt, frame, mask, value, dark, scale)
            if fit is None:
                continue
            cx, cy, rad = fit
            candidates.append((float(np.hypot(cx - ref_x, cy - ref_y)), cx, cy, rad))

    if not candidates:
        return None
    _, cx, cy, rad = min(candidates, key=lambda item: item[0])
    return MaterialCenter(cx, cy, rad, cx - ref_x, cy - ref_y)


def draw_camera_center(frame: np.ndarray) -> np.ndarray:
    """在画面正中心绘制品红固定准星与坐标标签，便于手动或闭环对准。"""
    height, width = frame.shape[:2]
    cx, cy = width // 2, height // 2
    magenta = (255, 0, 255)
    arm, gap = 26, 8
    for color, thickness in [((0, 0, 0), 4), (magenta, 2)]:
        cv2.line(frame, (cx - arm, cy), (cx - gap, cy), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (cx + gap, cy), (cx + arm, cy), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - arm), (cx, cy - gap), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (cx, cy + gap), (cx, cy + arm), color, thickness, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), gap, color, thickness, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 3, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 2, magenta, -1, cv2.LINE_AA)
    label = f"CAM ({cx}, {cy})"
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.58
    (tw, th), baseline = cv2.getTextSize(label, font, scale, 2)
    tx = min(cx + 14, max(6, width - tw - 14))
    ty = max(th + 10, cy - 14)
    cv2.rectangle(frame, (tx - 6, ty - th - 6), (tx + tw + 6, ty + baseline + 4), (15, 19, 26), -1)
    cv2.putText(frame, label, (tx, ty), font, scale, magenta, 2, cv2.LINE_AA)
    return frame


def draw_material_center(frame, top, down):
    """青色十字是顶面圆心，黄色菱形是下框中心，右和下为正。"""
    cyan, yellow = (255, 245, 0), (0, 215, 255)
    if down:
        origin = (round(down["x"] + down["width"] / 2),
                  round(down["y"] + down["height"] / 2))
        for color, thickness in [((0, 0, 0), 4), (yellow, 2)]:
            cv2.drawMarker(frame, origin, color, cv2.MARKER_DIAMOND, 18, thickness, cv2.LINE_AA)
    label = "TOP   --"
    if top is not None:
        center = (round(top.x_px), round(top.y_px))
        cam_dx = top.x_px - (frame.shape[1] // 2)
        cam_dy = top.y_px - (frame.shape[0] // 2)
        for color, weight in [((0, 0, 0), 4), (cyan, 2)]:
            cv2.circle(frame, center, round(top.radius_px), color, weight, cv2.LINE_AA)
            cv2.drawMarker(frame, center, color, cv2.MARKER_CROSS, 33, weight, cv2.LINE_AA)
        label = (f"TOP ({center[0]}, {center[1]})   "
                 f"vs CAM dX {round(cam_dx):+d} dY {round(cam_dy):+d}   "
                 f"vs DOWN dX {round(top.dx_px):+d} dY {round(top.dy_px):+d} px")
    y = frame.shape[0] - 20
    scale = 0.65
    width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0]
    cv2.rectangle(frame, (10, y - 28), (width + 36, y + 10), (15, 19, 26), -1)
    cv2.putText(frame, label, (22, y), cv2.FONT_HERSHEY_SIMPLEX, scale, cyan, 2, cv2.LINE_AA)
    return frame


def draw_material_align_overlay(frame: np.ndarray, top: MaterialCenter | None,
                                deadzone_px: int = 8,
                                line_res=None,
                                level_deg: float = 0.8) -> np.ndarray:
    """物料中心 + 赛场边线水平度对位画面叠加。"""
    height, width = frame.shape[:2]
    cx, cy = width // 2, height // 2
    cyan = (255, 245, 0)
    green = (0, 235, 80)
    cv2.rectangle(
        frame,
        (cx - deadzone_px, cy - deadzone_px),
        (cx + deadzone_px, cy + deadzone_px),
        green,
        1,
        cv2.LINE_AA,
    )
    if line_res is not None and getattr(line_res, "detected", False) and getattr(line_res, "endpoints", None) is not None:
        (lx1, ly1), (lx2, ly2) = line_res.endpoints
        is_lvl = abs(line_res.angle_deg) <= level_deg
        lcol = (0, 255, 120) if is_lvl else (0, 200, 255)
        cv2.line(frame, (lx1, ly1), (lx2, ly2), lcol, 2, cv2.LINE_AA)
        cv2.circle(frame, (lx1, ly1), 5, (255, 255, 0), cv2.FILLED)
        cv2.circle(frame, (lx2, ly2), 5, (255, 255, 0), cv2.FILLED)
        ltag = "LEVEL OK" if is_lvl else "TURN"
        ltxt = f"LINE[{ltag}] {line_res.angle_deg:+.2f}deg"
    else:
        ltxt = "LINE: NONE(IMU)"
    if top is not None:
        tx, ty = round(top.x_px), round(top.y_px)
        dx = cx - top.x_px
        dy = cy - top.y_px
        in_zone = abs(dx) <= deadzone_px and abs(dy) <= deadzone_px
        col = green if in_zone else cyan
        for c, w in [((0, 0, 0), 4), (col, 2)]:
            cv2.circle(frame, (tx, ty), round(top.radius_px), c, w, cv2.LINE_AA)
            cv2.drawMarker(frame, (tx, ty), c, cv2.MARKER_CROSS, 33, w, cv2.LINE_AA)
        cv2.arrowedLine(frame, (cx, cy), (tx, ty), col, 2, cv2.LINE_AA, tipLength=0.18)
        tag = "ALIGN LOCKED" if in_zone else "ALIGNING"
        label = f"{tag}  MAT ({tx}, {ty}) err=({round(dx):+d}, {round(dy):+d})px | {ltxt}"
    else:
        col = (0, 210, 255) if (line_res is not None and getattr(line_res, "detected", False)) else (90, 120, 255)
        label = f"MAT ALIGN: WAIT MATERIAL... | {ltxt}"
    y = frame.shape[0] - 20
    scale = 0.65
    tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0]
    cv2.rectangle(frame, (10, y - 28), (tw + 36, y + 10), (15, 19, 26), -1)
    cv2.putText(frame, label, (22, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2, cv2.LINE_AA)
    return frame
