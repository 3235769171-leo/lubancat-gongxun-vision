from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'field_obstacle'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml') + glob('config/*.json')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='cat',
    maintainer_email='cat@lubancat.local',
    description='27工训赛激光雷达障碍物识别与路网规划包',
    license='MIT',
    entry_points={
        'console_scripts': [
            'detector_node = field_obstacle.detector_node:main',
            'probe = field_obstacle.probe:main',
            'fake_scan_node = field_obstacle.fake_scan_node:main',
            'sim_base_node = field_obstacle.sim_base_node:main',
            'path_tracker_node = field_obstacle.path_tracker_node:main',
            'mission_node = field_obstacle.mission_node:main',
        ],
    },
)
