import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share_dir = get_package_share_directory("field_obstacle")
    cfg = LaunchConfiguration("config_file")
    common = {"config_file": cfg}

    def node(executable, name, extra=None):
        params = dict(common)
        params.update(extra or {})
        return Node(package="field_obstacle", executable=executable, name=name,
                    output="screen", emulate_tty=True, parameters=[params])

    return LaunchDescription([
        DeclareLaunchArgument("config_file", default_value=os.path.join(share_dir, "config", "field.yaml")),
        DeclareLaunchArgument("start_zone", default_value="1"),
        node("fake_scan_node", "fake_scan", {"scan_topic": "/scan_sim"}),
        node("detector_node", "obstacle_detector", {"scan_topic": "/scan_sim"}),
        node("sim_base_node", "sim_base", {"start_zone": LaunchConfiguration("start_zone")}),
        node("path_tracker_node", "path_tracker"),
        node("mission_node", "mission_planner", {"auto_start": True, "start_zone": LaunchConfiguration("start_zone")}),
    ])
