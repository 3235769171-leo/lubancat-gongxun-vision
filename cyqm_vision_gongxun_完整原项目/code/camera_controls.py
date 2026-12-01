#!/usr/bin/env python3
"""USB 摄像头 V4L2 曝光与白平衡锁定工具及公共加载模块。

主程序和各标定工具在打开摄像头后统一调用 ``apply_camera_controls()``，
确保标定与运行时使用完全一致的曝光、增益和白平衡参数，避免自动曝光或
自动白平衡导致 HSV 颜色漂移。

常用命令行示例：
    # 立即按配置文件锁定摄像头参数并打印回读结果
    python3 code/camera_controls.py

    # 查看摄像头当前 V4L2 参数
    python3 code/camera_controls.py --status

    # 补光灯到位后修改曝光/增益/白平衡并保存到配置
    python3 code/camera_controls.py --set exposure_time_absolute=300 gain=64 white_balance_temperature=5500 --save

    # 临时恢复自动曝光和自动白平衡（不改配置文件）
    python3 code/camera_controls.py --auto
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CAMERA_CONTROLS_CONFIG = SCRIPT_DIR / "config" / "camera_controls.json"
DEFAULT_CAMERA_DEVICE = (
    "/dev/v4l/by-id/usb-HBVCAM_Camera_USB_Camera_HB2025090001-video-index0"
)

# 必须先切换自动/手动模式开关，对应数值项（曝光时间、色温等）才会解除 inactive 状态。
MODE_CONTROL_ORDER = (
    "auto_exposure",
    "exposure_dynamic_framerate",
    "power_line_frequency",
    "white_balance_automatic",
    "backlight_compensation",
)

SUMMARY_KEYS = (
    "auto_exposure",
    "exposure_time_absolute",
    "gain",
    "white_balance_automatic",
    "white_balance_temperature",
    "power_line_frequency",
)


class CameraControlError(RuntimeError):
    """相机参数配置无效或 v4l2-ctl 执行失败。"""


def _resolve_device(device: str | int | Path) -> str:
    if isinstance(device, int):
        return f"/dev/video{device}"
    text = str(device)
    if text.isdigit():
        return f"/dev/video{text}"
    path = Path(text)
    if path.exists():
        try:
            return str(path.resolve())
        except OSError:
            return text
    return text


def validate_camera_controls_config(document: dict) -> dict:
    if not isinstance(document, dict):
        raise CameraControlError("相机参数配置根节点必须是对象")
    if int(document.get("format_version", 0)) != 1:
        raise CameraControlError("不支持的相机参数配置版本")
    enabled = document.get("enabled")
    if type(enabled) is not bool:
        raise CameraControlError("相机参数配置的 enabled 必须为 true 或 false")
    controls = document.get("controls")
    if not isinstance(controls, dict):
        raise CameraControlError("相机参数配置的 controls 必须是对象")
    normalised: dict[str, int] = {}
    for key, value in controls.items():
        if not isinstance(key, str) or not key.replace("_", "").isalnum():
            raise CameraControlError(f"无效的 V4L2 控制项名称：{key!r}")
        if type(value) is bool or not isinstance(value, int):
            raise CameraControlError(f"控制项 {key} 的值必须是整数")
        normalised[key] = value
    result = dict(document)
    result["controls"] = normalised
    return result


def load_camera_controls_config(
    path: Path | str = DEFAULT_CAMERA_CONTROLS_CONFIG,
) -> dict:
    resolved = Path(path).expanduser().resolve()
    try:
        document = json.loads(resolved.read_text(encoding="utf-8"))
    except OSError as error:
        raise CameraControlError(
            f"无法读取相机参数配置：{resolved}: {error}"
        ) from error
    except json.JSONDecodeError as error:
        raise CameraControlError(
            f"相机参数配置不是有效JSON：{resolved}"
        ) from error
    return validate_camera_controls_config(document)


def save_camera_controls_config(
    path: Path | str, document: dict
) -> None:
    validated = validate_camera_controls_config(document)
    resolved = Path(path).expanduser().resolve()
    if not resolved.parent.is_dir():
        raise CameraControlError(f"配置目录不存在：{resolved.parent}")
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=resolved.parent,
            prefix=f".{resolved.name}.", suffix=".tmp", delete=False,
            newline="\n",
        ) as temporary:
            temporary_name = temporary.name
            json.dump(validated, temporary, ensure_ascii=False, indent=2)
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
        raise CameraControlError(
            f"无法保存相机参数配置：{resolved}: {error}"
        ) from error


def _run_v4l2(device: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    v4l2_bin = shutil.which("v4l2-ctl")
    if not v4l2_bin:
        raise CameraControlError("系统未安装 v4l2-ctl（请安装 v4l-utils）")
    try:
        return subprocess.run(
            [v4l2_bin, "-d", device, *args],
            capture_output=True, text=True, timeout=3.0,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise CameraControlError(f"执行 v4l2-ctl 失败：{error}") from error


def _apply_batch(device: str, items: list[tuple[str, int]]) -> list[str]:
    if not items:
        return []
    joined = ",".join(f"{key}={value}" for key, value in items)
    result = _run_v4l2(device, ["-c", joined])
    if result.returncode == 0:
        return []
    # 批量设置失败时逐项应用，避免某个可选参数缺失影响曝光/白平衡锁定。
    failures: list[str] = []
    for key, value in items:
        single = _run_v4l2(device, ["-c", f"{key}={value}"])
        if single.returncode != 0:
            detail = single.stderr.strip() or single.stdout.strip() or f"rc={single.returncode}"
            failures.append(f"{key}={value} ({detail})")
    return failures


def read_camera_controls(
    device: str | int | Path, keys: tuple[str, ...] = SUMMARY_KEYS
) -> dict[str, str]:
    resolved = _resolve_device(device)
    result = _run_v4l2(resolved, ["-C", ",".join(keys)])
    parsed: dict[str, str] = {}
    for line in result.stdout.splitlines():
        if ":" not in line:
            continue
        name, value = line.split(":", 1)
        parsed[name.strip()] = value.strip()
    return parsed


def apply_camera_controls_dict(
    device: str | int | Path,
    controls: dict[str, int],
    *,
    strict: bool = False,
    verbose: bool = True,
) -> dict[str, str]:
    resolved = _resolve_device(device)
    stage1 = [
        (key, controls[key])
        for key in MODE_CONTROL_ORDER
        if key in controls
    ]
    stage2 = [
        (key, value)
        for key, value in controls.items()
        if key not in MODE_CONTROL_ORDER
        and not (key == "white_balance_temperature" and controls.get("white_balance_automatic") == 1)
        and not (key == "exposure_time_absolute" and controls.get("auto_exposure") == 3)
    ]
    failures = _apply_batch(resolved, stage1) + _apply_batch(resolved, stage2)
    readback = read_camera_controls(resolved)
    if failures:
        message = f"Camera controls warning ({resolved}): failed {', '.join(failures)}"
        if strict:
            raise CameraControlError(message)
        if verbose:
            print(message, flush=True)
    if verbose and readback:
        summary = ", ".join(
            f"{key}={readback[key]}" for key in SUMMARY_KEYS if key in readback
        )
        locked = (
            readback.get("auto_exposure", "").startswith("1")
            and readback.get("white_balance_automatic") == "0"
        )
        verb = "locked" if locked else "updated"
        print(f"Camera controls {verb} ({resolved}): {summary}", flush=True)
    return readback


def apply_camera_controls(
    device: str | int | Path,
    config_path: Path | str = DEFAULT_CAMERA_CONTROLS_CONFIG,
    *,
    strict: bool = False,
    verbose: bool = True,
) -> dict[str, str]:
    """按 JSON 配置锁定相机曝光、增益与白平衡。

    默认非严格模式（``strict=False``）：若配置文件不存在或个别控制项
    不支持，只打印告警而不中断视觉主程序。
    """
    path = Path(config_path)
    if not path.exists():
        if strict:
            raise CameraControlError(f"找不到相机参数配置：{path}")
        return {}
    try:
        config = load_camera_controls_config(path)
        if not config["enabled"]:
            if verbose:
                print(f"Camera controls lock disabled in {path}", flush=True)
            return {}
        return apply_camera_controls_dict(
            device, config["controls"], strict=strict, verbose=verbose
        )
    except CameraControlError as error:
        if strict:
            raise
        if verbose:
            print(f"Camera controls warning: {error}", flush=True)
        return {}


def _parse_assignments(pairs: list[str]) -> dict[str, int]:
    updates: dict[str, int] = {}
    for pair in pairs:
        if "=" not in pair:
            raise CameraControlError(f"参数格式应为 key=value，收到：{pair!r}")
        key, raw_value = pair.split("=", 1)
        key = key.strip()
        try:
            value = int(raw_value.strip())
        except ValueError as error:
            raise CameraControlError(
                f"参数 {key} 的值必须是整数，收到：{raw_value!r}"
            ) from error
        updates[key] = value
    return updates


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="锁定或查看 USB 摄像头曝光/白平衡参数")
    parser.add_argument("--device", default=DEFAULT_CAMERA_DEVICE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CAMERA_CONTROLS_CONFIG)
    parser.add_argument("--status", action="store_true", help="查看摄像头全部 V4L2 参数")
    parser.add_argument("--auto", action="store_true", help="恢复自动曝光和自动白平衡")
    parser.add_argument(
        "--set", nargs="+", metavar="KEY=VALUE",
        help="修改一个或多个参数（例如 exposure_time_absolute=300 gain=64）",
    )
    parser.add_argument(
        "--save", action="store_true",
        help="配合 --set 或 --auto 将改动保存到 camera_controls.json",
    )
    args = parser.parse_args(argv)
    resolved_dev = _resolve_device(args.device)

    try:
        if args.status:
            result = _run_v4l2(resolved_dev, ["--list-ctrls"])
            if result.returncode != 0:
                raise CameraControlError(result.stderr.strip() or "读取参数失败")
            print(result.stdout, end="")
            return 0

        if args.auto:
            auto_controls = {
                "auto_exposure": 3,
                "white_balance_automatic": 1,
                "power_line_frequency": 1,
            }
            apply_camera_controls_dict(
                resolved_dev, auto_controls, strict=True, verbose=True
            )
            if args.save and args.config.exists():
                doc = load_camera_controls_config(args.config)
                doc["enabled"] = False
                save_camera_controls_config(args.config, doc)
                print(f"已关闭配置锁定并保存：{args.config}")
            return 0

        if args.set:
            doc = load_camera_controls_config(args.config)
            updates = _parse_assignments(args.set)
            doc["controls"].update(updates)
            doc["enabled"] = True
            validate_camera_controls_config(doc)
            apply_camera_controls_dict(
                resolved_dev, doc["controls"], strict=True, verbose=True
            )
            if args.save:
                save_camera_controls_config(args.config, doc)
                print(f"已保存到：{args.config}")
            return 0

        apply_camera_controls(resolved_dev, args.config, strict=True, verbose=True)
        return 0
    except CameraControlError as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
