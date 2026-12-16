#!/usr/bin/env python3
"""登录后只监听 UART。收到 0x02(抓物料)、0x07(物料对位)或 0x03(标签二对位)时拉起对应视觉程序。"""

import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import main as vision
from route_wire import service_request
from turntable_serial import TurntableSerialCommand, TurntableSerialLink


RING_ALIGN_SCRIPT = Path("/home/cat/ring_tools/recognition/ring_align_serial.py")


def _resolve_wake_request(commands):
    """按接收顺序回放同批串口命令，避免 0x03/0x07 与 0x14 粘包导致漏触发。"""
    mode = None
    continuous = False
    for cmd in commands:
        if cmd == TurntableSerialCommand.ENTER_IDLE:
            mode = None
            continuous = False
        elif cmd == TurntableSerialCommand.ENTER_MATERIAL_PICKUP:
            mode = vision.Mode.MATERIAL_PICKUP
            continuous = False
        elif cmd == TurntableSerialCommand.ENTER_MATERIAL_ALIGN:
            mode = vision.Mode.MATERIAL_ALIGN
            continuous = False
        elif cmd == TurntableSerialCommand.ENTER_RING_STATION:
            mode = vision.Mode.RING_STATION
            continuous = False
        elif cmd == TurntableSerialCommand.ENABLE_CONTINUOUS and mode in (
            vision.Mode.MATERIAL_ALIGN,
            vision.Mode.RING_STATION,
        ):
            continuous = True
    return mode, continuous


def _run_ring_align(args):
    """拉起标签二(ring_2)与黑线水平对准程序，收到 0x01 后自动退出归还串口。"""
    cmd = [
        sys.executable, "-Bu", str(RING_ALIGN_SCRIPT),
        "--device", str(args.device),
        "--serial-device", str(args.serial_device),
        "--serial-baud", str(args.serial_baud),
        "--exit-on-idle",
        "--print-coords",
    ]
    print(f"Starting ring_align_serial: {cmd}", flush=True)
    subprocess.run(cmd, cwd=str(RING_ALIGN_SCRIPT.parent), check=False)


def listen(args):
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    link = TurntableSerialLink(args.serial_device, args.serial_baud)
    args.qr_device = "none"
    with (runtime / "cyqm-k1.lock").open("a") as instance, \
            (runtime / "cyqm-vision-desktop.lock").open("a") as desktop:
        try:
            fcntl.flock(instance, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        try:
            while True:
                time.sleep(0.025)
                try:
                    fcntl.flock(desktop, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    # 手动打开 01 或标定工具时，让出串口，关闭后再等待新指令。
                    link.close()
                    fcntl.flock(desktop, fcntl.LOCK_EX)
                try:
                    commands = link.poll_commands()
                    wake_mode, wake_cont = _resolve_wake_request(commands)
                    if wake_mode is None:
                        service_request(link)
                    else:
                        link.route_request = None
                    if wake_mode == vision.Mode.RING_STATION:
                        # 释放 /dev/ttyS9 交给 ring_align_serial.py 独立收发 0x03/0x01。
                        link.close()
                        try:
                            _run_ring_align(args)
                        except Exception:
                            traceback.print_exc()
                    elif wake_mode is not None:
                        # 复用已接收指令的串口，启动期间的取消帧/0x14 也能保留。
                        try:
                            vision.run(
                                args,
                                pickup_link=link,
                                initial_mode=wake_mode,
                                initial_continuous=wake_cont,
                            )
                            link.route_request = None
                        except Exception:
                            traceback.print_exc()
                            link.close()
                finally:
                    fcntl.flock(desktop, fcntl.LOCK_UN)
        finally:
            link.close()


if __name__ == "__main__":
    listen(vision.parse_args())
