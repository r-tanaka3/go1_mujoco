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
    maintainer_email='engineer03@techshare.co.jp',
    description='TODO: Package description',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
                'rl_inference = unitree_rl.rl_inference:main',
                'topic_check = unitree_rl.topic_check:main'
        ],
    },
)
