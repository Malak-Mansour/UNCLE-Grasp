cmake_minimum_required(VERSION 3.8)
project(arm_control)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O3)
endif()

set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
set(Boost_NO_BOOST_CMAKE ON)

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(PCL 1.7 REQUIRED)
find_package(TIFF REQUIRED)
find_package(rclcpp REQUIRED)
find_package(octomap REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(control_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(tf2_sensor_msgs REQUIRED)
find_package(OpenCV REQUIRED)
find_package(nav2_msgs QUIET)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(orocos_kdl_vendor REQUIRED)
find_package(custom_srvs REQUIRED)
find_package(yaml_cpp_vendor REQUIRED)
find_package(yaml-cpp REQUIRED)

find_package(LAPACK)

#################
# Setup targets #
#################

#include header files
include_directories(
  include
  ${EIGEN3_INCLUDE_DIR}
  ${PCL_INCLUDE_DIRS}
)

# add cpp files
add_executable(arm_control_node
  src/arm_control_node.cpp 
  src/arm_control/arm_control.cpp
  src/arm_control/utils.cpp
)

add_executable(ac_gom_executor_node
  src/ac_gom_executor_node.cpp
  src/arm_control/arm_control.cpp
  src/arm_control/utils.cpp
)

if(nav2_msgs_FOUND)
  target_compile_definitions(arm_control_node PRIVATE ARM_CONTROL_HAVE_NAV2_MSGS=1)
else()
  message(WARNING "nav2_msgs was not found. Diffusion policy action support will be disabled in arm_control.")
endif()

add_executable(manipulator_action_server
  src/manipulator_action_server.cpp
)

add_executable(gripper_action_server
  src/gripper_action_server.cpp
)

add_executable(manipulator_gripper_action_server
  src/manipulator_gripper_action_server.cpp
)



add_executable(bag_recorder
  src/bag_recorder.cpp
)

target_link_libraries (arm_control_node 
  ${PCL_LIBRARIES}
  ${LAPACK_LIBRARIES}
  ${TIFF_LIBRARIES}
  yaml-cpp
)

target_link_libraries (ac_gom_executor_node
  ${PCL_LIBRARIES}
  ${LAPACK_LIBRARIES}
  ${TIFF_LIBRARIES}
  yaml-cpp
)

set(arm_control_node_dependencies
  rclcpp
  rclcpp_action
  ament_index_cpp
  std_msgs
  sensor_msgs
  vision_msgs
  control_msgs
  nav_msgs
  geometry_msgs
  trajectory_msgs
  visualization_msgs
  cv_bridge
  pcl_conversions
  tf2
  tf2_ros
  tf2_geometry_msgs
  OpenCV
  moveit_ros_planning_interface
  orocos_kdl_vendor
  custom_srvs
)

if(nav2_msgs_FOUND)
  list(APPEND arm_control_node_dependencies nav2_msgs)
endif()

ament_target_dependencies(arm_control_node ${arm_control_node_dependencies})
ament_target_dependencies(ac_gom_executor_node ${arm_control_node_dependencies})

ament_target_dependencies(
  manipulator_action_server 
  rclcpp
  rclcpp_action
  rclcpp_components
  std_msgs 
  control_msgs
  sensor_msgs
  trajectory_msgs
)

ament_target_dependencies(
  gripper_action_server 
  rclcpp
  rclcpp_action
  rclcpp_components
  std_msgs 
  control_msgs
  sensor_msgs
  trajectory_msgs
)

ament_target_dependencies(
  manipulator_gripper_action_server 
  rclcpp
  rclcpp_action
  rclcpp_components
  std_msgs 
  control_msgs
  sensor_msgs
  trajectory_msgs
)

ament_target_dependencies(
  bag_recorder 
  rclcpp
  std_msgs 
  control_msgs
  sensor_msgs
  trajectory_msgs
  rosbag2_cpp
  vision_msgs
  tf2
  tf2_ros
  tf2_geometry_msgs
  tf2_sensor_msgs
)

############
# Install ##
############

# export information to downstream packages
ament_export_include_directories(include)

# install excutable
install(TARGETS arm_control_node DESTINATION lib/${PROJECT_NAME})
install(TARGETS ac_gom_executor_node DESTINATION lib/${PROJECT_NAME})
install(TARGETS manipulator_action_server DESTINATION lib/${PROJECT_NAME})
install(TARGETS gripper_action_server DESTINATION lib/${PROJECT_NAME})
install(TARGETS manipulator_gripper_action_server DESTINATION lib/${PROJECT_NAME})
install(TARGETS bag_recorder DESTINATION lib/${PROJECT_NAME})

# install header files
install(DIRECTORY include/ DESTINATION include/)

# Install launch files.
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME}/)

# Install config files.
install(DIRECTORY config DESTINATION share/${PROJECT_NAME}/)

############
# Test ##
############

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
