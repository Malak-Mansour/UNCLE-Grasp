import os
import sys

import launch
import launch_ros

def generate_launch_description():
    image_proc = launch_ros.actions.ComposableNodeContainer(
        name='container',
        namespace='',
        package='rclcpp_components',
        executable='component_container',
        composable_node_descriptions=[
            launch_ros.descriptions.ComposableNode(
                package='depth_image_proc',
                plugin='depth_image_proc::PointCloudXyzrgbNode',
                name='point_cloud_xyzrgb_node_shoulder',
                remappings=[('rgb/camera_info', '/shoulder_eye/camera_info'),
                            ('rgb/image_rect_color', '/shoulder_eye/rgb'),
                            ('depth_registered/image_rect', '/shoulder_eye/depth'),
                            ('points', '/shoulder_eye/rgb_pointcloud')],
                parameters=[{
                    'qos_overrides': {
                        'points': {
                            'publisher': {
                                'reliability': 'reliable'
                            }
                        }
                    },
                }]
            ),
            launch_ros.descriptions.ComposableNode(
                package='depth_image_proc',
                plugin='depth_image_proc::PointCloudXyzrgbNode',
                name='point_cloud_xyzrgb_node_eye_in_hand',
                remappings=[('rgb/camera_info', '/eye_in_hand/camera_info'),
                            ('rgb/image_rect_color', '/eye_in_hand/rgb'),
                            ('depth_registered/image_rect', '/eye_in_hand/depth'),
                            ('points', '/eye_in_hand/rgb_pointcloud')],
                parameters=[{
                    'qos_overrides': {
                        'points': {
                            'publisher': {
                                'reliability': 'reliable'
                            }
                        }
                    },
                }]
            ),
        ],
        output='screen',
    )
    
    ld = launch.LaunchDescription([
        image_proc
    ])
    return ld

if __name__ == '__main__':
    generate_launch_description()
