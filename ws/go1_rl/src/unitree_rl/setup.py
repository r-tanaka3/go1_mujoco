from setuptools import find_packages, setup

package_name = 'unitree_rl'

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
    maintainer='koyo',
    maintainer_email='koyo@todo.todo',
    description='TODO: Package description',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
                'rl_main_node = unitree_rl.rl_main_node:main',
                #'go1_rl = unitree_rl.go1_rl:main',
                'multi_history_node = unitree_rl.multi_history_node:main',
                'topic_check = unitree_rl.topic_check:main'
        ],
    },
)
