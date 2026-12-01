# -*- coding: utf-8 -*-
"""
使用预渲染的文泉驿正黑矢量笔划字库 (zh_glyphs.json) 在 RViz 中直接生成 3D 中文标注 (LINE_LIST)。
彻底解决 RViz2 默认 Ogre 字体不支持中文导致显示问号的问题。
"""
import json
import os
from typing import Dict, List
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker

_GLYPHS: Dict[str, Dict] = {}


def _load_glyphs() -> Dict[str, Dict]:
    global _GLYPHS
    if _GLYPHS:
        return _GLYPHS
    candidates = [
        "/ws/src/field_obstacle/config/zh_glyphs.json",
    ]
    try:
        from ament_index_python.packages import get_package_share_directory
        candidates.insert(0, os.path.join(get_package_share_directory("field_obstacle"), "config", "zh_glyphs.json"))
    except Exception:
        pass
    for p in candidates:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                _GLYPHS = json.load(f)
            break
    return _GLYPHS


def make_zh_text_marker(
    frame_id: str,
    stamp,
    ns: str,
    marker_id: int,
    text: str,
    x: float,
    y: float,
    z: float,
    color: ColorRGBA,
    char_height_m: float = 0.095,
    line_width: float = 0.006,
) -> Marker:
    """生成居中对齐的 3D 中文矢量文字 Marker (位于 XY 平面 z 高度)。"""
    glyphs = _load_glyphs()
    m = Marker()
    m.header.frame_id = frame_id
    m.header.stamp = stamp
    m.ns = ns
    m.id = marker_id
    m.action = Marker.ADD

    if not glyphs:
        m.type = Marker.TEXT_VIEW_FACING
        m.pose.position.x = float(x)
        m.pose.position.y = float(y)
        m.pose.position.z = float(z)
        m.pose.orientation.w = 1.0
        m.scale.z = float(char_height_m)
        m.color = color
        m.text = text
        return m

    total_adv = 0.0
    for ch in text:
        g = glyphs.get(ch)
        total_adv += g["adv"] if g else 0.6

    cursor_x = -0.5 * total_adv * char_height_m
    pts: List[Point] = []
    for ch in text:
        g = glyphs.get(ch)
        if not g:
            cursor_x += 0.6 * char_height_m
            continue
        for x0, y0, x1, y1 in g["segs"]:
            pts.append(Point(x=float(cursor_x + x0 * char_height_m), y=float(y0 * char_height_m), z=0.0))
            pts.append(Point(x=float(cursor_x + x1 * char_height_m), y=float(y1 * char_height_m), z=0.0))
        cursor_x += g["adv"] * char_height_m

    m.type = Marker.LINE_LIST
    m.pose.position.x = float(x)
    m.pose.position.y = float(y)
    m.pose.position.z = float(z)
    m.pose.orientation.w = 1.0
    m.scale.x = float(line_width)
    m.color = color
    m.points = pts
    return m
