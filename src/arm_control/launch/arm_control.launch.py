import os
import sys

import launch
import launch.launch_description_sources
import launch_ros
from ament_index_python.packages import get_package_share_directory
from moveit_configs_utils import MoveItConfigsBuilder

def generate_launch_description():
    # launch planner
    use_sim_time = launch.substitutions.LaunchConfiguration('use_sim_time', default=True)
    
    # moveit
    moveit_config = MoveItConfigsBuilder("z1").to_moveit_configs()

    # start node
    # control mode: diffusion_policy, moveit
    launch_arm_control = launch_ros.actions.Node(
        package="arm_control",
        executable="arm_control_node",
        output="screen",
        #prefix=['xterm -e gdb -ex run --args'],
        parameters=[
            {'use_sim_time': use_sim_time, "control_mode": "moveit"},
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics
        ],
    )

    # publish static transformation
    pub_map_base_tf = launch_ros.actions.Node(
        package='tf2_ros',
        executable='static_transform_publisher', 
        arguments=["0", "0", "0", "0", "0", "0", "map", "base_link"], 
        output='screen'
    )
    pub_world_map_tf = launch_ros.actions.Node(
        package='tf2_ros',
        executable='static_transform_publisher', 
        arguments=["0", "0", "0", "0", "0", "0", "world", "map"], 
        output='screen'
    )

    package_dir = get_package_share_directory('arm_control')
    included_launch = launch.actions.IncludeLaunchDescription(
        launch.launch_description_sources.PythonLaunchDescriptionSource(
                package_dir + '/launch/image_proc.launch.py'))

    ld = launch.LaunchDescription([
        launch_arm_control,
        # pub_map_base_tf,
        # pub_world_map_tf,
        # included_launch
    ])
    return ld


if __name__ == '__main__':
    generate_launch_description()

