source install/local_setup.bash
ros2 run arm_control bag_recorder --ros-args -p use_sim_time:=true -p save_dir:=/media/chengsonghu/data/huchengsong/simulation_data_pointcloud_demo/bags
