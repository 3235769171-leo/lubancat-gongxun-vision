#!/usr/bin/env python3
"""工训视觉桌面入口：统一使用完整项目、固定USB节点和UART9。"""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent/'cyqm_vision_gongxun_完整原项目'
CAMERA = '/dev/v4l/by-id/usb-HBVCAM_Camera_USB_Camera_HB2025090001-video-index0'
TOOLS = {
    'main': ('工训视觉－完整主程序', 'main.py'),
    'color': ('工训视觉－颜色标定', '颜色标定.py'),
    'regions': ('工训视觉－抓取区域标定', '物料抓取区域标定.py'),
    'turntable': ('工训视觉－转盘参数设置', '转盘参数设置.py'),
    'stacked': ('工训视觉－叠放位直线标定', '叠放位直线标定.py'),
}
FILES = {
    'project': PROJECT,
    'config': PROJECT/'code/config',
    'readme': ROOT/'桌面图标使用说明.txt',
    'protocol': PROJECT/'code/串口通信协议.md',
}

def command(key):
    venv_py = '/home/cat/ring_tools/recognition/.venv/bin/python'
    py = venv_py if Path(venv_py).exists() else '/usr/bin/python3'
    args = [py, '-u', str(PROJECT/'code'/TOOLS[key][1]), '--device', CAMERA]
    if key == 'main':
        args += ['--serial-device', '/dev/ttyS9', '--serial-baud', '115200']
    return args

def pause(message):
    print(message, flush=True)
    if sys.stdin.isatty():
        try: input('按回车关闭此终端……')
        except (EOFError, KeyboardInterrupt): pass


def camera_busy_message():
    """只自动暂停已知扫码服务，不关闭用户的其他摄像头程序。"""
    if not Path(CAMERA).exists():
        return ''
    device = str(Path(CAMERA).resolve())
    holders = subprocess.run(['fuser', device], capture_output=True, text=True)
    owners = {int(value) for value in holders.stdout.split() if value.isdigit()}
    if not owners:
        return ''
    service = subprocess.run(
        ['systemctl', 'show', 'usb-qr-f407.service', '--property=MainPID', '--value'],
        capture_output=True, text=True,
    )
    scanner_pid = int(service.stdout.strip()) if service.stdout.strip().isdigit() else 0
    if scanner_pid and owners == {scanner_pid}:
        stopped = subprocess.run(
            ['sudo', '-n', 'systemctl', 'stop', 'usb-qr-f407.service'],
            capture_output=True, text=True,
        )
        if stopped.returncode:
            return 'USB扫码服务占用摄像头，自动暂停失败：\n' + stopped.stderr.strip()
        print('已暂停USB扫码服务，将摄像头交给当前视觉工具。', flush=True)
        if subprocess.run(['fuser', '-s', device]).returncode != 0:
            return ''
    return '摄像头正被其他程序占用。请在原摄像头窗口按Q退出后，再打开此工具。'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tool', choices=[*TOOLS,*FILES])
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.check:
        print(command(args.tool) if args.tool in TOOLS else str(FILES[args.tool]))
        return 0
    if args.tool in FILES:
        return subprocess.call(['gio','open',str(FILES[args.tool])])
    if not args.run:
        return subprocess.call(['gnome-terminal','--title',TOOLS[args.tool][0],
                                '--','/usr/bin/python3',str(Path(__file__).resolve()),args.tool,'--run'])
    runtime=Path(os.environ.get('XDG_RUNTIME_DIR',f'/run/user/{os.getuid()}'))
    lock_path=runtime/'cyqm-vision-desktop.lock'
    with lock_path.open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            pause('已有工训视觉工具运行。请切换到原窗口，按Q退出后再打开其他工具。')
            return 0
        busy_message = camera_busy_message()
        if busy_message:
            # 错误提示等待回车时不占用工具锁，允许关闭占用者后直接重试。
            fcntl.flock(lock, fcntl.LOCK_UN)
            pause(busy_message)
            return 0
        print(TOOLS[args.tool][0],flush=True)
        print('相机：'+CAMERA,flush=True)
        print('在摄像头窗口按 Q / Esc 退出。',flush=True)
        result=subprocess.call(command(args.tool),cwd=PROJECT)
        fcntl.flock(lock, fcntl.LOCK_UN)
        if result: pause(f'程序退出码：{result}。请查看上方错误信息。')
        return result

if __name__=='__main__':
    raise SystemExit(main())
