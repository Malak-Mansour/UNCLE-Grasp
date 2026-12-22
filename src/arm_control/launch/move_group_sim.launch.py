import os

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory
import yaml


from moveit_configs_utils.launch_utils import (
    add_debuggable_node,
    DeclareBooleanLaunchArg,
)

from moveit_configs_utils import MoveItConfigsBuilder

def load_yaml(package_name, file_path):
        package_path = get_package_share_directory(package_name)
        absolute_file_path = os.path.join(package_path, file_path)

        try:
            with open(absolute_file_path, 'r') as file:
                return yaml.safe_load(file)
        except EnvironmentError:  # parent of IOError, OSError *and* WindowsError where available
                return None
        
def generate_move_group_launch(moveit_config, launch_package_path=None):
    use_sim_time = LaunchConfiguration('use_sim_time', default=True)

    if launch_package_path == None:
        launch_package_path = moveit_config.package_path

    ld = LaunchDescription()
    ld.add_action(
        DeclareBooleanLaunchArg(
            "db",
            default_value=False,
            description="By default, we do not start a database (it can be large)",
        )
    )
    ld.add_action(
        DeclareBooleanLaunchArg(
            "debug",
            default_value=False,
            description="By default, we are not in debug mode",
        )
    )

    ld.add_action(DeclareBooleanLaunchArg("use_rviz", default_value=True))

    rsp_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        respawn=True,
        output="screen",
        parameters=[
            moveit_config.robot_description,
            {
                "publish_frequency": 60.0,
                "use_sim_time": use_sim_time
            },
        ],
    )
    ld.add_action(rsp_node)

    # Run Rviz and load the default config to see the state of the move_group node
    ld.add_action(
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                str(launch_package_path / "launch/moveit_rviz.launch.py")
            ),
            condition=IfCondition(LaunchConfiguration("use_rviz")),
        )
    )

    # If database loading was enabled, start mongodb as well
    ld.add_action(
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                str(launch_package_path / "launch/warehouse_db.launch.py")
            ),
            condition=IfCondition(LaunchConfiguration("db")),
        )
    )

    # Fake joint driver
    ld.add_action(
        Node(
            package="controller_manager",
            executable="ros2_control_node",
            parameters=[
                str(moveit_config.package_path / "config/ros2_controllers.yaml"),
                {"use_sim_time": use_sim_time}
            ],
            remappings=[
                ("/controller_manager/robot_description", "/robot_description"),
            ],
        )
    )

    controller_names = moveit_config.trajectory_execution.get(
        "moveit_simple_controller_manager", {}
    ).get("controller_names", [])
    controller_spawner_common_args = [
        "--controller-manager-timeout", "120",
        "--service-call-timeout", "120",
        "--switch-timeout", "120",
    ]
    for controller in controller_names:
        if (controller == "manipulator_gripper_controller"):
            ld.add_action(
                Node(
                    package="controller_manager",
                    executable="spawner",
                    arguments=[controller] + controller_spawner_common_args,
                    output="screen",
                )
            )
        else:
            ld.add_action(
                Node(
                    package="controller_manager",
                    executable="spawner",
                    arguments=[controller, "--inactive"] + controller_spawner_common_args,
                    output="screen",
                )
            )

    ld.add_action(
        DeclareBooleanLaunchArg("allow_trajectory_execution", default_value=True)
    )
    ld.add_action(
        DeclareBooleanLaunchArg("publish_monitored_planning_scene", default_value=True)
    )
    # load non-default MoveGroup capabilities (space separated)
    ld.add_action(
        DeclareLaunchArgument(
            "capabilities",
            default_value="",
        )
    )
    # inhibit these default MoveGroup capabilities (space separated)
    ld.add_action(DeclareLaunchArgument("disable_capabilities", default_value=""))

    # do not copy dynamics information from /joint_states to internal robot monitoring
    # default to false, because almost nothing in move_group relies on this information
    ld.add_action(DeclareBooleanLaunchArg("monitor_dynamics", default_value=False))

    should_publish = LaunchConfiguration("publish_monitored_planning_scene")

    move_group_configuration = {
        "publish_robot_description_semantic": True,
        "allow_trajectory_execution": LaunchConfiguration("allow_trajectory_execution"),
        # Note: Wrapping the following values is necessary so that the parameter value can be the empty string
        "capabilities": ParameterValue(
            LaunchConfiguration("capabilities"), value_type=str
        ),
        "disable_capabilities": ParameterValue(
            LaunchConfiguration("disable_capabilities"), value_type=str
        ),
        # Publish the planning scene of the physical robot so that rviz plugin can know actual robot
        "publish_planning_scene": should_publish,
        "publish_geometry_updates": should_publish,
        "publish_state_updates": should_publish,
        "publish_transforms_updates": should_publish,
        "monitor_dynamics": False,
    }

    octomap_config = {'octomap_frame': 'world', 
                    'octomap_resolution': 0.002,  # Decreased from 0.05 for higher resolution
                    'max_range': 3.0,  # Reduced from 5.0 for more accurate close-range mapping
                    'probability_hit': 0.8,  # Higher hit probability for more certain occupancy
                    'probability_miss': 0.2,  # Lower miss probability
                    'sensor_model/max_range': 2.5,  # Limit sensor range for better accuracy
                    'sensor_model/min_range': 0.2,  # Minimum sensing distance
                    'filter_speckles': True}  # Remove noise
    
    octomap_updater_config = load_yaml("z1_moveit_config" , 'config/sensors_kinect_pointcloud.yaml')
    
    
  
    move_group_params = [
        moveit_config.to_dict(),
        move_group_configuration,
        {"use_sim_time": use_sim_time},
        # octomap_config,
        # octomap_updater_config
        
    ]

    add_debuggable_node(
        ld,
        package="moveit_ros_move_group",
        executable="move_group",
        commands_file=str(moveit_config.package_path / "launch" / "gdb_settings.gdb"),
        output="screen",
        parameters=move_group_params,
        extra_debug_args=["--debug"],
        # Set the display variable, in case OpenGL code is used internally
        # additional_env={"DISPLAY": os.environ["DISPLAY"]},
    )

    # add trajectory service
    ld.add_action(
        Node(
            package="arm_control",
            executable="gripper_action_server",
            parameters=[
                {"use_sim_time": use_sim_time}
            ]
        )
    )
    ld.add_action(
        Node(
            package="arm_control",
            executable="manipulator_action_server",
            parameters=[
                {"use_sim_time": use_sim_time}
            ]
        )
    )
    ld.add_action(
        Node(
            package="arm_control",
            executable="manipulator_gripper_action_server",
            parameters=[
                {"use_sim_time": use_sim_time}
            ]
        )
    )
    return ld

def generate_launch_description():
    package_name = "z1_moveit_config"
    moveit_config = MoveItConfigsBuilder("z1_description", package_name=package_name).to_moveit_configs()
    return generate_move_group_launch(moveit_config)
