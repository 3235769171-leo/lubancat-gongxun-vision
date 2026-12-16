import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, EqualsSubstitution
from launch.conditions import IfCondition
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share_dir = get_package_share_directory("field_obstacle")
    cfg = LaunchConfiguration("config_file")
    common = {"config_file": cfg}

    capture = LaunchConfiguration("capture_file")
    def node(executable, name, extra=None, **kwargs):
        params = dict(common)
        params.update(extra or {})
        return Node(package="field_obstacle", executable=executable, name=name,
                    remappings=[("/cmd_vel","/sim/cmd_vel")],
                    output="screen", emulate_tty=True, parameters=[params], **kwargs)

    return LaunchDescription([
        DeclareLaunchArgument("config_file", default_value=os.path.join(share_dir, "config", "field.yaml")),
        DeclareLaunchArgument("start_zone", default_value="1"),
        DeclareLaunchArgument("scene", default_value="config"),
        DeclareLaunchArgument("capture_file", default_value="none"),
        node("fake_scan_node", "fake_scan", {"scan_topic": "/scan_sim", "start_zone": LaunchConfiguration("start_zone"),
                                           "scene": ParameterValue(LaunchConfiguration("scene"), value_type=str)},
             condition=IfCondition(EqualsSubstitution(capture,"none"))),
        node("detector_node", "obstacle_detector", {"scan_topic": "/scan_sim", "start_zone": LaunchConfiguration("start_zone"),
                                                       "capture_file": ParameterValue(capture, value_type=str)}),
        node("sim_base_node", "sim_base", {"start_zone": LaunchConfiguration("start_zone")}),
        node("path_tracker_node", "path_tracker"),
        node("mission_node", "mission_planner", {"auto_start": True, "start_zone": LaunchConfiguration("start_zone")}),
    ])
