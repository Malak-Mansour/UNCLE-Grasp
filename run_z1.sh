gnome-terminal -- bash -c "cd z1_controller/build;./z1_ctrl"

export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:./z1_sdk/lib/
source ./install/local_setup.sh
ros2 run se3_controller controller_node --ros-args -p use_sim_time:=false