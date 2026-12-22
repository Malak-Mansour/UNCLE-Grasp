source install/local_setup.bash
# ros2 launch realsense2_camera rs_launch.py depth_module.depth_profile:=640x480x30 rgb_camera.color_profile:=640x480x30 pointcloud.enable:=true enable_color:=true enable_depth:=true enable_sync:=true pointcloud.ordered_pc:=true enable_rgbd:=true align_depth.enable:=true initial_reset:=true 

ros2 launch realsense2_camera rs_launch.py \
    depth_module.profile:=640x480x30 \
    rgb_camera.profile:=640x480x30 \
    pointcloud.enable:=true \
    enable_color:=true \
    enable_depth:=true \
    enable_sync:=true \
    pointcloud.ordered_pc:=true \
    enable_rgbd:=true \
    align_depth.enable:=true \
    initial_reset:=true 