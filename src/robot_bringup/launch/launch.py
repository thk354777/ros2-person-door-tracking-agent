import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction
from launch_ros.actions import Node


def generate_launch_description():

    # --- แก้ไขพิกัดพาธให้ชี้ไปที่ โฟลเดอร์ แทนชื่อไฟล์ .db3 เพื่อให้อ่าน metadata.yaml ---
    bag_file_path = os.path.expanduser('/home/aiebu29/ros2-person-door-tracking-agent/bag')

    # 1. เล่น bag file
    play_bag = ExecuteProcess(
        cmd=['ros2', 'bag', 'play', bag_file_path, '-l'],
        output='screen'
    )

    # 2. Service node (รอให้ bag เริ่มก่อน 2 วินาที)
    detection_node = TimerAction(
        period=2.0,
        actions=[
            Node(
                package='detection_service',
                executable='detection_node',
                name='detection_service_node',
                output='screen',
            )
        ]
    )

    # 3. Client node (รอให้ service พร้อมก่อน 4 วินาที)
    client_node = TimerAction(
        period=4.0,
        actions=[
            Node(
                package='robot_client',
                executable='client_node',
                name='robot_client_node',
                output='screen',
            )
        ]
    )

    return LaunchDescription([
        play_bag,
        detection_node,
        client_node,
    ])
