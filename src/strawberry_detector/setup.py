from setuptools import find_packages, setup

package_name = 'strawberry_detector'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name ,  ['resource/yolo_model.pt']),
        ('share/' + package_name ,  ['resource/sam2_hiera_small.pt']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ali',
    maintainer_email='ali@todo.todo',
    description='TODO: Package description',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [ 'strawberry_detector = script.main:main',
                             'ac_gom_dataset_generator = script.ac_gom_dataset_generator:main'
        ],
    },
)
