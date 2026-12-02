"""RESTAURANT robot stack: the same as task2_follow/online_slam_nav.launch.py (robot,
LiDAR, ESP32 wheels, D455, online SLAM, Nav2) but Nav2 uses
restaurant/config/nav2_restaurant_params.yaml (extra table_layer), and it also starts
restaurant/table_mapper.py (D455 tabletop + LiDAR legs -> no-go table areas).

The follow-me launch and its Nav2 settings are not changed; use them for Help Me Carry.

  cd "/home/hao/Desktop/help me carry/task2_with_nav/task2_with_nav" && source ros_env.sh
  ros2 launch ~/Desktop/restaurant/launch/restaurant_nav.launch.py \
      lidar_port:=/dev/serial/by-id/usb-Silicon_Labs_CP2102N_USB_to_UART_Bridge_Controller_56762bd8f2fced118c5dacfbf8a91825-if00-port0 \
      esp_port:=/dev/esp_wheels
"""
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

RESTAURANT = Path(__file__).resolve().parents[1]


def generate_launch_description():
    bringup_share = get_package_share_directory('my_robot_bringup')
    nav2_share = get_package_share_directory('nav2_bringup')
    slam_share = get_package_share_directory('slam_toolbox')
    realsense_share = get_package_share_directory('realsense2_camera')

    use_sim_time = LaunchConfiguration('use_sim_time')
    lidar_port = LaunchConfiguration('lidar_port')
    esp_port = LaunchConfiguration('esp_port')
    start_realsense = LaunchConfiguration('start_realsense')
    start_tables = LaunchConfiguration('start_tables')

    robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(bringup_share, 'launch', 'robot.launch.py')),
        launch_arguments={'use_sim_time': use_sim_time, 'serial_port': lidar_port}.items(),
    )

    esp_bridge = Node(
        package='my_esp_driver', executable='esp_bridge', name='esp_bridge', output='screen',
        parameters=[{'port': esp_port, 'baudrate': 115200}],
    )

    # Same camera settings as the follow-me launch (TF comes from the URDF).
    realsense = GroupAction(scoped=True, condition=IfCondition(start_realsense), actions=[IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(realsense_share, 'launch', 'rs_launch.py')),
        launch_arguments={
            'namespace': 'camera', 'camera_name': 'camera',
            'enable_color': 'true', 'enable_depth': 'true', 'align_depth.enable': 'true',
            'depth_module.depth_profile': '640x480x30', 'rgb_camera.color_profile': '640x480x30',
            'initial_reset': 'true', 'publish_tf': 'false',
        }.items(),
    )])

    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(slam_share, 'launch', 'online_async_launch.py')),
        launch_arguments={
            'use_sim_time': use_sim_time,
            'slam_params_file': os.path.join(get_package_share_directory('my_esp_driver'),
                                             'config', 'mapper_params_online_async.yaml'),
        }.items(),
    )

    navigation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav2_share, 'launch', 'navigation_launch.py')),
        launch_arguments={
            'use_sim_time': use_sim_time,
            'params_file': str(RESTAURANT / 'config' / 'nav2_restaurant_params.yaml'),
            'autostart': 'true',
        }.items(),
    )

    tables = ExecuteProcess(
        condition=IfCondition(start_tables),
        cmd=['python3', str(RESTAURANT / 'table_mapper.py')],
        output='screen', name='table_mapper',
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('lidar_port', default_value='/dev/ttyUSB0'),
        DeclareLaunchArgument('esp_port', default_value='/dev/esp_wheels'),
        DeclareLaunchArgument('start_realsense', default_value='true'),
        DeclareLaunchArgument('start_tables', default_value='true'),
        robot, esp_bridge, realsense, slam, navigation, tables,
    ])
