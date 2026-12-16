import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share_dir = get_package_share_directory("field_obstacle")
    default_cfg = os.path.join(share_dir, "config", "field.yaml")

    cfg_arg = DeclareLaunchArgument(
        "config_file",
        default_value=default_cfg,
        description="Path to field.yaml config file",
    )
    zone = LaunchConfiguration("start_zone")

    detector_node = Node(
        package="field_obstacle",
        executable="detector_node",
        name="obstacle_detector",
        output="screen",
        emulate_tty=True,
        parameters=[{"config_file": LaunchConfiguration("config_file"),"start_zone":zone,
                     "capture_file": LaunchConfiguration("capture_file")}],
    )

    mission_node = Node(
        package="field_obstacle",
        executable="mission_node",
        name="mission_planner",
        output="screen",
        emulate_tty=True,
        parameters=[{
            "config_file": LaunchConfiguration("config_file"),
            "auto_start": False,
            "start_zone":zone,
        }],
    )

    return LaunchDescription([
        cfg_arg,
        DeclareLaunchArgument("start_zone", default_value="1"),
        DeclareLaunchArgument("capture_file", default_value="none"),
        detector_node,
        mission_node,
    ])
