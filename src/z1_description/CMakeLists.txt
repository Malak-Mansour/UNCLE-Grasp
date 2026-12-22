cmake_minimum_required(VERSION 3.8)
project(z1_description)

set(CMAKE_CXX_STANDARD 14)

find_package(ament_cmake REQUIRED COMPONENTS
  urdf
  xacro
)

install(DIRECTORY launch DESTINATION share/${PROJECT_NAME}/)
install(DIRECTORY config DESTINATION share/${PROJECT_NAME}/)
install(DIRECTORY meshes DESTINATION share/${PROJECT_NAME}/)
install(DIRECTORY xacro DESTINATION share/${PROJECT_NAME}/)

ament_package()


