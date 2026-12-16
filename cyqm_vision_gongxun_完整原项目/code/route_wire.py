"""One K3 request -> one isolated opening -> a complete USART1 route, or reject."""
from binascii import crc_hqx
import json
from pathlib import Path
import struct
import subprocess
import time

START = Path("/home/cat/Documents/Codex/2026-11-21/hi/ros2_lidar_navigation/雷达启动/比赛锁图.sh")
DOCKS = ("二维码板", "原料区", "粗加工区", "暂存区", "原料区", "粗加工区", "暂存区", "返回启停区")


def fresh_plan(zone):
    started = time.time_ns()
    output = subprocess.run(["bash", str(START), str(zone)], check=True,
                            stdout=subprocess.PIPE, text=True, timeout=32)
    plan = json.loads(output.stdout.strip().splitlines()[-1])
    if not started <= plan["stamp_ns"] <= time.time_ns():
        raise ValueError("scan timestamp outside this request")
    return plan


def packet(zone, nonce, count=0, seq=0, dock=0, x=0, y=0):
    payload = struct.pack("<BBIBBBHH", 0x31, zone, nonce, count, seq, dock, x, y)
    return b"\xcc" + payload + struct.pack("<HB", crc_hqx(payload, 0xffff), 0xdd)


def encode_points(plan, zone, nonce):
    if (plan.get("locked") is not True or plan.get("reachable") is not True
            or plan.get("start_zone") != zone or not plan.get("stamp_ns")
            or len(plan.get("legs", [])) != 8):
        raise ValueError("unlocked, blocked, incomplete or wrong zone")
    home = (2250, 2250 if zone == 1 else 150)
    last = home
    points = []
    for i, leg in enumerate(plan["legs"]):
        if (leg["reachable"] is not True or leg["index"] != i or leg["target"] != DOCKS[i]
                or leg["mode"] not in ("CAL16", "detour")):
            raise ValueError("wrong station or order")
        path = [(round(x*1000), round(y*1000)) for x,y in leg["waypoints"]]
        if len(path) < 2 or path[0] != last:
            raise ValueError("discontinuous path")
        for j, (x,y) in enumerate(path[1:],1):
            if not (150 <= x <= 2250 and 150 <= y <= 2250) or (x,y) == last:
                raise ValueError("bad waypoint")
            points.append((i+1 if j == len(path)-1 else 0, x, y))
            last = x,y
    if last != home or len(points) > 96:
        raise ValueError("missing return or too many waypoints")
    return [packet(zone, nonce, len(points), i, *pt) for i,pt in enumerate(points)]


def service_request(link, planner=fresh_plan):
    if link.route_request is None:
        return
    zone, nonce = link.route_request
    link.last_route_request = link.route_request
    link.route_request = None
    try:
        plan = planner(zone)
        frames = encode_points(plan, zone, nonce)
        print(f"ROS Z{zone} {plan['stamp_ns']} {len(frames)} points", flush=True)
    except (OSError, subprocess.SubprocessError, IndexError, TypeError, KeyError,
            ValueError, OverflowError, struct.error) as exc:
        print(f"ROS Z{zone} rejected {exc}", flush=True)
        frames = [packet(zone, nonce)]
    if not link.send_route(frames):
        print("ROS route UART interrupted", flush=True)
