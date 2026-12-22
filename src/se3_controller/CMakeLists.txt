cmake_minimum_required(VERSION 3.8)
project(se3_controller)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 14)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O3)
endif()

set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(rosgraph_msgs REQUIRED)
find_package(control_msgs REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(tf2_ros REQUIRED)

#################
# Setup targets #
#################

#include header files
include_directories(
  include
  ${EIGEN3_INCLUDE_DIR}
  "${CMAKE_CURRENT_SOURCE_DIR}/../../z1_sdk/include"
)

# add cpp files
add_executable(controller_node
  src/controller_node.cpp 
  src/utils.cpp
  src/se3_controller.cpp
)

target_link_libraries (controller_node 
  "${CMAKE_CURRENT_SOURCE_DIR}/../../z1_sdk/lib/libZ1_SDK_x86_64.so"
)

ament_target_dependencies(
  controller_node 
  rclcpp 
  rclcpp_action
  rclcpp_components
  std_msgs 
  sensor_msgs
  trajectory_msgs
  rosgraph_msgs
  control_msgs
  tf2_ros
)

############
# Install ##
############

# export information to downstream packages
ament_export_include_directories(include)

# install excutable
install(TARGETS controller_node DESTINATION lib/${PROJECT_NAME})

# install header files
install(DIRECTORY include/ DESTINATION include/)

# Install launch files.
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME}/)

ament_package()