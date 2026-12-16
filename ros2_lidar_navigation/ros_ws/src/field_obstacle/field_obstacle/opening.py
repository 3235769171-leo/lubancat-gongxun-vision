"""One stationary D6 capture. Save actual ranges for projection and replay without hardware."""
import json
import math
from pathlib import Path


def frame_of(msg):
    return dict(ns=msg.header.stamp.sec*1000000000+msg.header.stamp.nanosec,
                start=msg.angle_min,step=msg.angle_increment,
                ranges=[round(r,5) if math.isfinite(r) and r>0 else 0.0 for r in msg.ranges])


def valid_frame(f):
    return (f['ns']>0 and math.isfinite(f['start']) and len(f['ranges'])>=100
            and 5.8 < abs(f['step'])*len(f['ranges']) < 6.8
            and any(math.isfinite(r) and .05<r<12.0 for r in f['ranges']))


def validate_record(record,zone,count):
    frames=record['frames']
    if (record['zone'] != zone or len(frames)!=count or not all(map(valid_frame,frames))
            or any(not 0<b['ns']-a['ns']<=500000000 for a,b in zip(frames,frames[1:]))):
        raise ValueError('扫描区、圈数或连续性不符合本次开局条件')


def capture(zone,existing=False):
    import signal
    import subprocess
    import time
    import rclpy
    import yaml
    from sensor_msgs.msg import LaserScan
    from ament_index_python.packages import get_package_share_directory, get_package_prefix
    from .mission import opening_pose
    cfg=yaml.safe_load((Path(get_package_share_directory('field_obstacle'))/'config/field.yaml').read_text())
    count=max(3,int(cfg.get('capture_frames',12)))
    pose=opening_pose(cfg,zone)
    frames=[]
    def receive(msg):
        f=frame_of(msg)
        if not valid_frame(f):
            frames.clear()
            return
        if frames:
            dt=f['ns']-frames[-1]['ns']
            if dt<=0:
                return
            if dt>500000000:
                frames.clear()
        frames.append(f)
    rclpy.init(args=[])
    node=rclpy.create_node('opening_recorder')
    node.create_subscription(LaserScan,'/scan',receive,10)
    exe=Path(get_package_prefix('cspc_lidar'))/'lib/cspc_lidar/cspc_lidar'
    driver=None if existing else subprocess.Popen([str(exe),'--ros-args','-p','port:=/dev/ttyUSB0','-p','frame_id:=laser_link'],
                            stdout=subprocess.DEVNULL,start_new_session=True)
    try:
        end=time.monotonic()+20
        while len(frames)<count and time.monotonic()<end and (driver is None or driver.poll() is None):
            rclpy.spin_once(node,timeout_sec=.2)
    finally:
        if driver is not None and driver.poll() is None:
            driver.send_signal(signal.SIGINT)
            try:
                driver.wait(3)
            except subprocess.TimeoutExpired:
                driver.terminate()
                driver.wait(3)
        node.destroy_node()
        rclpy.try_shutdown()
    record=dict(zone=zone,pose=pose,frames=frames,source='D6')
    validate_record(record,zone,count)
    dest=Path('/ws/openings')/('z%d-%d.json' % (zone,frames[-1]['ns']))
    with dest.open('x') as f:
        json.dump(record,f,allow_nan=False)
    return dest


if __name__=='__main__':
    import sys
    print(capture(int(sys.argv[1]),'--existing' in sys.argv),flush=True)
