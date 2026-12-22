## To setup Z1 arm controller on Ubuntu: 
https://support.unitree.com/home/en/Z1_developer  

z1 manual: 
- https://static.generation-robots.com/media/user-manual-z1-unitree-robotics.pdf (see how we should connect power box to power supply and ethernet from pc to robot)
- https://www.docs.quadruped.de/projects/z1/html/dependency.html


### Connect the robot ethernet to ur ubuntu laptop 
choose z1 in ethernet (USB), let the wall internet be PCI
    IPV4>manual>192.168.123.111 and 255.255.255.0

To check that we can connect to the robot 
```
ping 192.168.123.110 
```


### setup env
work in deactivated conda 
```
conda deactivate 
cd /path/to/UNCLE-Grasp

git clone https://github.com/unitreerobotics/z1_controller 
git clone https://github.com/unitreerobotics/z1_sdk  
```


### Build z1 on every new PC: https://youtu.be/vKYSx7Cp7us?si=MtwItCLfsiN5rHFg
Build controller:
    cd z1_controller
    mkdir build && cd build
    cmake ..
    make
    ./z1_ctrl k
        2: joint space control mode
        press and hold Q: joint 1 will be +ve rotation
                       D:       3 will be reserved
        1: bring the robot arm into damping
        =: set current position as initial position

    Driver from z1 controller (while it runs, run the example from sdk):
        ./z1_ctrl

Build sdk:
    cd z1_sdk
    mkdir build && cd build
    cmake ..
    make

    Example from sdk:
        ./highcmd_basic

At the same time:
    Driver from z1 controller:
        ./z1_ctrl
    Example from sdk:
        ./highcmd_basic


## Sequence of commands for my repo:
    - Change sim flag to false in src/arm_control/src/arm_control_node.cpp  
    - Change topic names in main.py by uncommenting # real topic
    - Use the occlusion level classifier in main.py
    - Then colcon build

    bash run_z1.sh
    bash run_realsense.sh
    bash run_move_group.sh
    bash run_control.sh
    bash run_detection.sh
    ros2 topic pub --once /robot_ready std_msgs/msg/Empty "{}" 

    source install/setup.bash
    ros2 service call /strawberry_detection custom_srvs/srv/Detection3dArray "{}"




    ros2 topic pub -r 10 /robot_ready std_msgs/msg/Empty "{}"


ros2 run tf2_tools view_frames
ros2 run tf2_ros tf2_echo world camera_depth_optical_frame 
ros2 run tf2_ros tf2_echo world eye_in_hand_camera 


## Topic names
#### nothing:
/parameter_events
/rosout

#### only sim:
/clock
/contact_sensor
/contact_sensor_mover
/eye_in_hand/bbox3d
/eye_in_hand/camera_info
/eye_in_hand/depth
/eye_in_hand/pointcloud
/eye_in_hand/rgb
/eye_in_hand/segmentation
/joint_command
/joint_states
/parameter_events
/reset
/rosout
/semantic_labels
/shoulder_eye/bbox3d
/shoulder_eye/camera_info
/shoulder_eye/depth
/shoulder_eye/pointcloud
/shoulder_eye/rgb
/shoulder_eye/segmentation
/tf

#### only move_group:
/attached_collision_object
/clock
/collision_object
/display_contacts
/display_planned_path
/joint_command
/joint_states
/monitored_planning_scene
/motion_plan_request
/parameter_events
/planning_scene
/planning_scene_world
/recognized_object_array
/robot_description
/robot_description_semantic
/rosout
/rviz_moveit_motion_planning_display/robot_interaction_interactive_marker_topic/feedback
/rviz_moveit_motion_planning_display/robot_interaction_interactive_marker_topic/update
/tf
/tf_static
/trajectory_execution_event

#### only control:
/attached_collision_object
/clock
/contact_sensor
/contact_sensor_image
/contact_sensor_mover
/contact_sensor_mover_image
/diffusion_actions
/diffusion_joint_trajectories
/emergency_stop
/end_effector_path
/finish
/joint_command
/joint_states
/object_pose
/parameter_events
/planned_joint_traj
/ready
/reset
/robot_description
/robot_ready
/rosout
/task_cmd
/tf
/tf_static
/trajectory_execution_event

#### only detection:
/clock
/completed_cloud
/completed_cloud_cam
/grasp_axes
/grasp_poses
/input_cloud_world
/parameter_events
/partial_cloud
/partial_cloud_cam
/rosout
/shoulder_eye/depth
/shoulder_eye/pointcloud
/shoulder_eye/rgb
/tf
/tf_static

#### all sim pipeline:
/attached_collision_object
/clock
/collision_object
/completed_cloud
/completed_cloud_cam
/contact_sensor
/contact_sensor_image
/contact_sensor_mover
/contact_sensor_mover_image
/diffusion_actions
/diffusion_joint_trajectories
/display_contacts
/display_planned_path
/emergency_stop
/end_effector_path
/eye_in_hand/bbox3d
/eye_in_hand/camera_info
/eye_in_hand/depth
/eye_in_hand/pointcloud
/eye_in_hand/rgb
/eye_in_hand/segmentation
/finish
/grasp_axes
/grasp_poses
/input_cloud_world
/joint_command
/joint_states
/monitored_planning_scene
/motion_plan_request
/object_pose
/parameter_events
/partial_cloud
/partial_cloud_cam
/planned_joint_traj
/planning_scene
/planning_scene_world
/ready
/recognized_object_array
/reset
/robot_description
/robot_description_semantic
/robot_ready
/rosout
/rviz_moveit_motion_planning_display/robot_interaction_interactive_marker_topic/feedback
/rviz_moveit_motion_planning_display/robot_interaction_interactive_marker_topic/update
/semantic_labels
/shoulder_eye/bbox3d
/shoulder_eye/camera_info
/shoulder_eye/depth
/shoulder_eye/pointcloud
/shoulder_eye/rgb
/shoulder_eye/segmentation
/task_cmd
/tf
/tf_static
/trajectory_execution_event

#### z1_ctrl with move_group and control:
/attached_collision_object
/clock
/collision_object
/completed_cloud
/completed_cloud_cam
/contact_sensor
/contact_sensor_image
/contact_sensor_mover
/contact_sensor_mover_image
/diffusion_actions
/diffusion_joint_trajectories
/display_contacts
/display_planned_path
/emergency_stop
/end_effector_path
/finish
/grasp_axes
/grasp_poses
/input_cloud_world
/joint_command
/joint_states
/monitored_planning_scene
/motion_plan_request
/object_pose
/parameter_events
/partial_cloud
/partial_cloud_cam
/planned_joint_traj
/planning_scene
/planning_scene_world
/ready
/recognized_object_array
/reset
/robot_description
/robot_description_semantic
/robot_ready
/rosout
/rviz_moveit_motion_planning_display/robot_interaction_interactive_marker_topic/feedback
/rviz_moveit_motion_planning_display/robot_interaction_interactive_marker_topic/update
/shoulder_eye/depth
/shoulder_eye/pointcloud
/shoulder_eye/rgb
/task_cmd
/tf
/tf_static
/trajectory_execution_event




Given the camera calibration with the arm values are already found, align the poses with the robot using transformations between the  
    pose (originally wrt the camera)  
    To the gripper 
    Then the robot base 


