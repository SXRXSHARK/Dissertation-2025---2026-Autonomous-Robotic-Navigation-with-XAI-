from setuptools import find_packages, setup

package_name = 'drone_inspection'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='saras',
    maintainer_email='el23ss@leeds.ac.uk',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
        'waypoint_mission_node = drone_inspection.waypoint_mission_node:main',
        'waypoint_follower_node = drone_inspection.waypoint_follower_node:main',
        'inspection_classifier_node = drone_inspection.inspection_classifier_node:main',
        ],
    },
)
