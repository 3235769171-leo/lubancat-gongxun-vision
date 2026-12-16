"""Build a complete mission using the same D6 data and planner as RViz."""
from array import array
import json
import math
from pathlib import Path
import sys
import time

from .core import FieldObstacleCore
from .mission import MissionPlanner, opening_pose
from .opening import capture, validate_record


def _plan_from_obstacles(zone, cfg, obstacles, stamp_ns):
    core = FieldObstacleCore(cfg)
    segments, nodes = core.evaluate_network(obstacles)
    legs = MissionPlanner(cfg).plan_sequence(core, zone, segments, nodes)
    # Check clearance once more at the exact precision used by the MCU.
    ok = len(legs) == 8 and all(leg["reachable"] and core.path_clear(
        [(round(x * 1000) / 1000, round(y * 1000) / 1000) for x, y in leg["waypoints"]])
        for leg in legs)
    return dict(start_zone=zone, stamp_ns=stamp_ns, locked=True,
                reachable=ok, legs=legs, obstacles=obstacles)


def make_plan(record, zone, cfg):
    validate_record(record, zone, max(3, int(cfg.get("capture_frames", 12))))
    pose = opening_pose(cfg, zone)
    if record.get("source") != "D6" or tuple(record.get("pose", ())) != pose:
        raise ValueError("D6 pose does not match start zone calibration")
    x, y, angle = pose
    core = FieldObstacleCore(cfg)
    for frame in record["frames"]:
        points, _ = core.transform_and_filter(array("f", frame["ranges"]), frame["start"],
                                               frame["step"], x, y, math.radians(angle))
        cells = core.update_grid(points)
    obstacles = core.cluster_obstacles(cells, x, y)
    return _plan_from_obstacles(zone, cfg, obstacles, record["frames"][-1]["ns"])


def make_empty_plan(zone, cfg):
    """No-lidar empty-field optimal plan using the exact same MissionPlanner."""
    return _plan_from_obstacles(zone, cfg, [], time.time_ns())


def main():
    import yaml
    from ament_index_python.packages import get_package_share_directory
    no_lidar = "--no-lidar" in sys.argv[2:]
    if len(sys.argv) < 2 or sys.argv[1] not in ("1", "2") or (len(sys.argv) > 2 and not no_lidar):
        raise SystemExit("expected zone 1 or 2 [optional --no-lidar]")
    zone = int(sys.argv[1])
    cfg = yaml.safe_load((Path(get_package_share_directory("field_obstacle")) /
                          "config/field.yaml").read_text())
    if no_lidar:
        plan = make_empty_plan(zone, cfg)
        body = json.dumps(plan, ensure_ascii=False, allow_nan=False)
        out = Path("/ws/openings") / f"z{zone}_nolida_{plan['stamp_ns']}.plan.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(body + "\n")
        print(body, flush=True)
        return
    # Hardware entry accepts no filename. Old maps and simulation topics cannot arm a run.
    path = capture(zone)
    plan = make_plan(json.loads(path.read_text()), zone, cfg)
    body = json.dumps(plan, ensure_ascii=False, allow_nan=False)
    path.with_suffix(".plan.json").write_text(body + "\n")
    print(body, flush=True)


if __name__ == "__main__":
    main()
