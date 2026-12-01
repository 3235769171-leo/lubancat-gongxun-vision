# -*- coding: utf-8 -*-
"""各节点共用：读取 field.yaml。"""
import os
from typing import Dict, Tuple

import yaml


def load_config(node) -> Tuple[Dict, str]:
    default_path = ""
    try:
        from ament_index_python.packages import get_package_share_directory
        default_path = os.path.join(get_package_share_directory("field_obstacle"), "config", "field.yaml")
    except Exception:
        pass
    node.declare_parameter("config_file", default_path)
    path = node.get_parameter("config_file").value
    cfg: Dict = {}
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    else:
        node.get_logger().warn("没有找到配置文件 %s，使用内置默认值" % path)
    return cfg, path
