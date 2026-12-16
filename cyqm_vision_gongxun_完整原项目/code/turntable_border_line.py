"""转盘（原料区 RAW）赛场外框黑线水平度检测器。

针对转盘工位特点专门设计：
1. 1/4 缩放快速提取高亮度低饱和度白色转盘连通域，结合滞回扩展与凸包膨胀（等效原图 ~32 px），
   彻底屏蔽白色圆盘及盘缘高差造成的深色圆弧阴影，同时通过形态学开运算剔除灰垫表面小网格反光点；
2. 在未遮挡地面区域执行水平向平滑 (9x3) + 垂直黑帽 (1x19) 提取 2~4 px 赛场细黑边线；
3. 支持被转盘从中段隔开的左右两侧共线黑线段自动聚类与 Huber 鲁棒直线拟合，
   仅在“未遮挡地面列”上评估连续度与最大断口，并校验黑线两侧局部灰度对比度，抑制木纹/网格伪影。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import cv2
import numpy as np


INVALID_LINE_ANGLE = 999.0


@dataclass
class TurntableLineResult:
    detected: bool
    angle_deg: float
    dy_lr_px: float
    span_px: float
    support_px: float
    center_y_px: float
    endpoints: tuple[tuple[int, int], tuple[int, int]] | None


class TurntableBorderLineDetector:
    """检测转盘两侧（或上方）赛场边界细黑线的水平倾角。"""

    def __init__(
        self,
        *,
        bh_thresh: int = 13,
        s_max: int = 105,
        max_angle_deg: float = 22.0,
        min_support_px: float = 120.0,
        min_visible_continuity: float = 0.58,
        max_unmasked_gap_px: int = 90,
        min_line_contrast: float = 6.5,
        min_both_flank_contrast: float = 2.5,
        ema_alpha: float = 0.60,
    ):
        self.bh_thresh = int(bh_thresh)
        self.s_max = int(s_max)
        self.max_angle_deg = float(max_angle_deg)
        self.min_support_px = float(min_support_px)
        self.min_visible_continuity = float(min_visible_continuity)
        self.max_unmasked_gap_px = int(max_unmasked_gap_px)
        self.min_line_contrast = float(min_line_contrast)
        self.min_both_flank_contrast = float(min_both_flank_contrast)
        self.ema_alpha = float(ema_alpha)

        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self._bh_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 13))
        self._bridge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
        self._q_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._q_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._q_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))

        self._smooth_y: float | None = None
        self._smooth_ang: float | None = None

    def reset(self) -> None:
        self._smooth_y = None
        self._smooth_ang = None

    def _build_turntable_mask(self, roi_bgr: np.ndarray) -> np.ndarray:
        rh, rw = roi_bgr.shape[:2]
        qw, qh = max(32, rw // 4), max(24, rh // 4)
        small = cv2.resize(roi_bgr, (qw, qh), interpolation=cv2.INTER_AREA)
        hsv_q = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        s_q = hsv_q[:, :, 1]
        v_q = hsv_q[:, :, 2]

        # 白色转盘连通域（灰垫 V≈95..122，白色转盘 V>=134 且低饱和度）
        seed = np.zeros((qh, qw), dtype=np.uint8)
        seed[(v_q >= 134) & (s_q <= 78)] = 255
        seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, self._q_open)
        seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, self._q_close)

        num_s, labels_s, stats_s, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
        hull_q = np.zeros((qh, qw), dtype=np.uint8)
        has_seed = False
        for lbl in range(1, num_s):
            area = stats_s[lbl, cv2.CC_STAT_AREA]
            top_y = stats_s[lbl, cv2.CC_STAT_TOP]
            h_c = stats_s[lbl, cv2.CC_STAT_HEIGHT]
            if area < 800 or (top_y + h_c) < int(qh * 0.50):
                continue
            has_seed = True
            ys, xs = np.nonzero(labels_s == lbl)
            pts = np.column_stack((xs, ys)).astype(np.int32)
            hull = cv2.convexHull(pts)
            cv2.fillConvexPoly(hull_q, hull, 255)
            # 用上弧边缘点拟合外接圆补齐转盘下部背光圆弧，绝不向灰垫泄漏
            top_cut = top_y + max(12, int(h_c * 0.65))
            arc_mask = np.zeros((qh, qw), dtype=np.uint8)
            arc_mask[labels_s == lbl] = 255
            contours, _ = cv2.findContours(arc_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if contours:
                c_pts = contours[0].reshape(-1, 2)
                upper_pts = c_pts[
                    (c_pts[:, 1] <= top_cut)
                    & (c_pts[:, 0] > 2)
                    & (c_pts[:, 0] < qw - 3)
                    & (c_pts[:, 1] < qh - 3)
                ]
                if len(upper_pts) >= 20:
                    x = upper_pts[:, 0].astype(np.float64)
                    y = upper_pts[:, 1].astype(np.float64)
                    xm, ym = float(x.mean()), float(y.mean())
                    u, v = x - xm, y - ym
                    A = np.column_stack((2.0 * u, 2.0 * v, np.ones_like(u)))
                    b = u * u + v * v
                    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
                    cx, cy = float(sol[0] + xm), float(sol[1] + ym)
                    r2 = float(sol[2] + sol[0] ** 2 + sol[1] ** 2)
                    if math.isfinite(r2) and (45.0 ** 2) <= r2 <= (160.0 ** 2) and cy >= top_y + 20:
                        cv2.circle(hull_q, (int(round(cx)), int(round(cy))), int(round(math.sqrt(r2))), 255, -1)

        if has_seed:
            hull_q = cv2.dilate(hull_q, self._q_dilate)
            return cv2.resize(hull_q, (rw, rh), interpolation=cv2.INTER_NEAREST)

        return np.zeros((rh, rw), dtype=np.uint8)

    def detect(self, frame_bgr: np.ndarray) -> TurntableLineResult:
        if frame_bgr is None or frame_bgr.ndim != 3:
            self.reset()
            return TurntableLineResult(False, INVALID_LINE_ANGLE, 0.0, 0.0, 0.0, 0.0, None)

        h, w = frame_bgr.shape[:2]
        x0, x1 = int(round(w * 0.02)), int(round(w * 0.98))
        y0, y1 = int(round(h * 0.08)), int(round(h * 0.94))
        roi_bgr = frame_bgr[y0:y1, x0:x1]
        rh, rw = roi_bgr.shape[:2]

        tt_mask = self._build_turntable_mask(roi_bgr)

        raw_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        gray_eq = self._clahe.apply(raw_gray)
        gray_eq = cv2.GaussianBlur(gray_eq, (3, 3), 0)
        blackhat = cv2.morphologyEx(gray_eq, cv2.MORPH_BLACKHAT, self._bh_kernel)

        sat = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
        mask = np.zeros_like(raw_gray)
        mask[(blackhat >= self.bh_thresh) & (sat <= self.s_max) & (tt_mask == 0)] = 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._bridge_kernel)

        raw_lines = cv2.HoughLinesP(
            mask,
            rho=1.0,
            theta=math.pi / 180.0,
            threshold=45,
            minLineLength=75,
            maxLineGap=16,
        )

        ref_mid = rw * 0.5
        segments: list[tuple[float, float, float, float, float, float, float]] = []
        if raw_lines is not None:
            for sx1, sy1, sx2, sy2 in raw_lines.reshape(-1, 4).astype(float):
                dx, dy = sx2 - sx1, sy2 - sy1
                seg_len = math.hypot(dx, dy)
                if seg_len < 55.0:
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

        segments.sort(key=lambda s: s[6], reverse=True)
        clusters: list[dict] = []
        for seg in segments:
            _, _, _, _, ang, intercept, seg_len = seg
            matched = None
            for cl in clusters:
                if abs(ang - cl["ang"]) <= 3.5 and abs(intercept - cl["intercept"]) <= 16.0:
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
        for cl in clusters:
            segs = cl["segs"]
            min_s = min(min(s[0], s[2]) for s in segs)
            max_s = max(max(s[0], s[2]) for s in segs)
            cos0 = max(0.4, abs(math.cos(math.radians(cl["ang"]))))
            if ((max_s - min_s) / cos0) < self.min_support_px or xs_f.size < 80:
                continue

            slope0 = math.tan(math.radians(cl["ang"]))
            pred_y = cl["intercept"] + (xs_f - ref_mid) * slope0
            band = (
                (np.abs(ys_f - pred_y) <= (5.5 / cos0))
                & (xs_f >= min_s - 20.0)
                & (xs_f <= max_s + 20.0)
            )
            bx, by = xs_f[band], ys_f[band]
            if bx.size < 80:
                continue

            pts = np.column_stack((bx, by)).reshape(-1, 1, 2)
            vx, vy, lx0, ly0 = (
                float(v) for v in cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(-1)
            )
            if vx < 0.0:
                vx, vy = -vx, -vy
            angle_deg = math.degrees(math.atan2(vy, vx))
            if abs(angle_deg) > self.max_angle_deg:
                continue

            slope = vy / max(1e-5, vx)
            cos_fit = max(0.4, abs(math.cos(math.radians(angle_deg))))
            uniq_cols = np.unique(bx.astype(np.int32))
            if uniq_cols.size < 80:
                continue
            support_px = float(uniq_cols.size) / cos_fit

            # 仅统计未落入转盘掩膜的可见地面列连续度与断口
            all_cols = np.arange(int(uniq_cols[0]), int(uniq_cols[-1]) + 1, dtype=np.int32)
            line_ys = np.clip(np.round(ly0 + (all_cols - lx0) * slope).astype(np.int32), 0, rh - 1)
            unmasked_cols = all_cols[tt_mask[line_ys, all_cols] == 0]
            if unmasked_cols.size < 80:
                continue
            vis_continuity = float(uniq_cols.size) / float(unmasked_cols.size)

            present = np.isin(unmasked_cols, uniq_cols)
            if np.all(present):
                max_gap = 0
            else:
                # 向量化计算最长连续缺失列数
                padded = np.concatenate(([True], present, [True]))
                edges = np.flatnonzero(padded[1:] != padded[:-1])
                gaps = edges[1::2] - edges[0::2]
                max_gap = int(gaps.max()) if gaps.size else 0

            if (
                support_px < self.min_support_px
                or vis_continuity < self.min_visible_continuity
                or max_gap > self.max_unmasked_gap_px
            ):
                continue

            # 校验原图灰度在黑线中心 vs 上下 ±7px 两侧的真实局部对比度：
            # 真细黑线必须【同时比上方和下方都暗】（剔除电缆阴影/转盘边缘/桌边单侧阶跃阴影！）
            sample_cols = uniq_cols[::2]
            sy_c = np.clip(np.round(ly0 + (sample_cols - lx0) * slope).astype(np.int32), 8, rh - 9)
            center_vals = np.minimum(
                raw_gray[sy_c, sample_cols],
                np.minimum(raw_gray[sy_c - 1, sample_cols], raw_gray[sy_c + 1, sample_cols]),
            ).astype(np.float32)
            above_vals = raw_gray[sy_c - 7, sample_cols].astype(np.float32)
            below_vals = raw_gray[sy_c + 7, sample_cols].astype(np.float32)
            diff_above = above_vals - center_vals
            diff_below = below_vals - center_vals
            flank_vals = 0.5 * (above_vals + below_vals)
            contrast = float(np.median(flank_vals - center_vals))
            both_contrast = float(np.median(np.minimum(diff_above, diff_below)))
            if contrast < self.min_line_contrast or both_contrast < self.min_both_flank_contrast:
                continue

            cy = ly0 + (ref_mid - lx0) * slope + y0
            p1x, p2x = int(uniq_cols[0] + x0), int(uniq_cols[-1] + x0)
            p1y = int(round(ly0 + (uniq_cols[0] - lx0) * slope + y0))
            p2y = int(round(ly0 + (uniq_cols[-1] - lx0) * slope + y0))
            span_px = float(max(1, p2x - p1x)) / cos_fit

            # 过滤仅出现在左侧线束/鲁班猫区域的短伪线段（真赛场边线必然延伸到右半幅）
            if p2x < int(round(w * 0.52)):
                continue

            dup = False
            bridge_bonus = 2.5 if span_px >= 650.0 else 1.0
            score = support_px * vis_continuity * min(2.0, contrast / 12.0) * bridge_bonus
            for prev in valid_candidates:
                if abs(cy - prev["cy"]) < 24.0:
                    if score > prev["score"]:
                        prev.update({
                            "cy": cy,
                            "ang": angle_deg,
                            "span": span_px,
                            "support": support_px,
                            "continuity": vis_continuity,
                            "endpoints": ((p1x, p1y), (p2x, p2y)),
                            "score": score,
                        })
                    dup = True
                    break
            if not dup:
                valid_candidates.append({
                    "cy": cy,
                    "ang": angle_deg,
                    "span": span_px,
                    "support": support_px,
                    "continuity": vis_continuity,
                    "endpoints": ((p1x, p1y), (p2x, p2y)),
                    "score": score,
                })

        if not valid_candidates:
            self.reset()
            return TurntableLineResult(False, INVALID_LINE_ANGLE, 0.0, 0.0, 0.0, 0.0, None)

        if self._smooth_y is not None and len(valid_candidates) > 1:
            tracked = [c for c in valid_candidates if abs(c["cy"] - self._smooth_y) <= 45.0]
            if tracked:
                valid_candidates = tracked

        chosen = max(valid_candidates, key=lambda c: c["score"])
        raw_y = float(chosen["cy"])
        raw_ang = float(chosen["ang"])

        if self._smooth_y is None or abs(raw_y - self._smooth_y) > 45.0:
            self._smooth_y = raw_y
            self._smooth_ang = raw_ang
        else:
            a = self.ema_alpha
            self._smooth_y = a * raw_y + (1.0 - a) * self._smooth_y
            self._smooth_ang = a * raw_ang + (1.0 - a) * self._smooth_ang

        (p1x, _), (p2x, _) = chosen["endpoints"]
        mid_x = w * 0.5
        tan_s = math.tan(math.radians(self._smooth_ang))
        y_left = int(round(self._smooth_y + (p1x - mid_x) * tan_s))
        y_right = int(round(self._smooth_y + (p2x - mid_x) * tan_s))
        dy_lr = float(y_right - y_left)

        return TurntableLineResult(
            detected=True,
            angle_deg=float(self._smooth_ang),
            dy_lr_px=dy_lr,
            span_px=float(chosen["span"]),
            support_px=float(chosen["support"]),
            center_y_px=float(self._smooth_y),
            endpoints=((p1x, y_left), (p2x, y_right)),
        )
