#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from ros2_unitree_legged_msgs.msg import LowState, LowCmd, IMU, MotorState
#from math import tanh
import time
import numpy as np
import math
# from unitree_sdk2py.utils.crc import CRC

import onnx
import onnxruntime

import matplotlib.pyplot as plt

from std_msgs.msg import String
from std_msgs.msg import Float32MultiArray
from geometry_msgs.msg import Twist


INFO_IMU = 1        # Set 1 to info IMU states
INFO_MOTOR = 1      # Set 1 to info motor states

GRAVITY_VEC_W = np.array([0, 0, -1])  # Gravity vector in world frame


import rclpy
from rclpy.node import Node

class MultiHistory(Node):
    def __init__(self):
        super().__init__("multi_history_node")

        self.multi_history_pub_count = 0
        self.multi_history_sub_count = 0

        #ROS2 settings

        # Subscriber
        self.obs_wp_topic = "obs_wp"
        self.obs_wp_suber = self.create_subscription(Float32MultiArray, self.obs_wp_topic, self.obs_wp_callback, 10)
        self.cmd_his_wp_topic = "cmd_his_wp"
        self.obs_wp_suber = self.create_subscription(Float32MultiArray, self.cmd_his_wp_topic, self.cmd_his_wp_callback, 10)
        self.action_his_wp_topic = "action_his_wp"
        self.obs_wp_suber = self.create_subscription(Float32MultiArray, self.action_his_wp_topic, self.action_his_wp_callback, 10)

        # Publisher
        self.lowcmd_topic = "low_cmd"
        self.lowcmd_puber = self.create_publisher(LowCmd, self.lowcmd_topic, 10)
        lowcmd_timer_period = 0.001 #300 Hz
        self.lowcmd_timer = self.create_timer(lowcmd_timer_period, self.lowcmd_publish)

        # Subscribers
        self.lowstate_topic = "low_state"
        self.lowstate_suber = self.create_subscription(LowState, self.lowstate_topic, self.lowstate_callback, 10)
        
        # Publisher
        self.lowstate_wp_topic = "low_state_wp" 
        self.lowstate_wp_puber = self.create_publisher(LowState, self.lowstate_wp_topic, 10)
        lowstate_wp_timer_period = 0.01 
        self.lowstate_wp_timer = self.create_timer(lowstate_wp_timer_period, self.lowstate_wp_publish)
       
        # Initially stop the second timer
        #self.history_timer.cancel()


        #history
        self.num_history = 15
        self.base_lin_vel_history = np.zeros((1, self.num_history*3))
        self.base_ang_vel_history = np.zeros((1, self.num_history*3))
        self.cmd_history = np.zeros((1, self.num_history*3))
        self.action_history = np.zeros((1, self.num_history*12))
        self.projected_gravity_history = np.zeros((1, self.num_history*3))
        self.joint_pos_abs_history = np.zeros((1, self.num_history*12))
        self.joint_vel_abs_history = np.zeros((1, self.num_history*12))
        self.joint_pos_rel_history = np.zeros((1, self.num_history*12))
        self.joint_vel_rel_history = np.zeros((1, self.num_history*12))

        #self.test = None

        self.load_model()

    def load_model(self):
        # load onnx model and start session
        #--walked! self._action_scale = 0.3, cmd_msg.motor_cmd[i].kp = 20.0, xvel = 0.3
        # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc0125004_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat.onnx"
        # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/adaptation_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc0125004_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat.onnx"
        #--does not follow command
        # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc1004_divide_command_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat.onnx"
        # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/adaptation_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc1004_divide_command_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat.onnx"
        #--
        # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc1004tenabs_divide_command_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat.onnx"
        # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/adaptation_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc1004tenabs_divide_command_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat.onnx"
        #--
        # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc1004tenabs_divide_command_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat_2.onnx"
        # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/adaptation_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc1004tenabs_divide_command_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat_2.onnx"
        #--
        # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc0125004_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat_2.onnx"
        # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/adaptation_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc0125004_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat_2.onnx"
        #--so so
        # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc0125004_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat_3.onnx"
        # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/adaptation_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc0125004_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat_3.onnx"
        #--
        policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc0125004_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat_4.onnx"
        adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc0125004_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat_4.onnx"
        #--
        # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/.onnx"
        # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/.onnx"

        #--policy
        policy_model = onnx.load(policy_model_path)
        onnx.checker.check_model(policy_model)
        print(onnx.helper.printable_graph(policy_model.graph))
        self.policy_sess = onnxruntime.InferenceSession(policy_model.SerializeToString())

        #--adaptation
        adaptation_model = onnx.load(adaptation_model_path)
        onnx.checker.check_model(adaptation_model)
        print(onnx.helper.printable_graph(adaptation_model.graph))
        self.adaptation_sess = onnxruntime.InferenceSession(adaptation_model.SerializeToString())

        #--policy
        print("----Policy----")
        # input data
        self.policy_input_name = self.policy_sess.get_inputs()[0].name
        print("Input name  :", self.policy_input_name) #obs
        policy_input_shape = self.policy_sess.get_inputs()[0].shape
        print("Input shape :", policy_input_shape) #[1, 235] -> [1, 48]
        policy_input_type = self.policy_sess.get_inputs()[0].type
        print("Input type  :", policy_input_type) #tensor(float)
        # output data
        self.policy_output_name = self.policy_sess.get_outputs()[0].name
        print("Output name  :", self.policy_output_name)  #actions
        policy_output_shape = self.policy_sess.get_outputs()[0].shape
        print("Output shape :", policy_output_shape) #[1, 12]
        policy_output_type = self.policy_sess.get_outputs()[0].type
        print("Output type  :", policy_output_type) #tensor(float)

        #--adaptation
        print("----Adaptation----")
        # input data
        self.adaptation_input_name = self.adaptation_sess.get_inputs()[0].name
        print("Input name  :", self.adaptation_input_name)
        adaptation_input_shape = self.adaptation_sess.get_inputs()[0].shape
        print("Input shape :", adaptation_input_shape)
        adaptation_input_type = self.adaptation_sess.get_inputs()[0].type
        print("Input type  :", adaptation_input_type)
        # output data
        self.adaptation_output_name = self.adaptation_sess.get_outputs()[0].name
        print("Output name  :", self.adaptation_output_name)  
        adaptation_output_shape = self.adaptation_sess.get_outputs()[0].shape
        print("Output shape :", adaptation_output_shape)
        adaptation_output_type = self.adaptation_sess.get_outputs()[0].type
        print("Output type  :", adaptation_output_type)


    # Subscribe cmd from rl_main_node, and store obs, cmd_his and action_his
    def obs_wp_callback(self, data):
        self.obs = data
        print("self.obs ", self.obs)
        breakpoint()

    def cmd_his_wp_callback(self, data):
        self.cmd_his = data
        print("self.cmd_his ", self.cmd_his)
    
    def action_his_wp_callback(self, data):
        self.action_his = data
        print("self.action_his ", self.action_his)
    
    # Publish self.cmd to node_ros2_udp
    def lowcmd_publish(self):
        #history
        self.cmd_history = self.cmd_his
        self.action_history = self.action_his
        latent = self.get_latent()

        #obs + latent, use self.obs from rl_main_node
        inputs = np.concatenate((self.obs, latent[0]), axis = -1)
        inputs = inputs.astype(np.float32)
        # print("inputs ", inputs.shape) #(1, 60)

        action = self.policy_sess.run([self.policy_output_name], {self.policy_input_name: inputs}) #orbit
        action = action[0].flatten() #<class 'numpy.ndarray'> #orbit

        #orbit 
        self.last_action = np.array(action) #record lonast action as a numpy array 
        self.last_action = self.last_action.reshape(12) #change the shape into (12,)

        #orbit
        target_joints_orbit = self.process_orbit_action(action) #<class 'numpy.ndarray'>
        #orbit -> ros2
        self.target_joints_ros2 = self.orbit_to_ros2(target_joints_orbit)

        cmd_msg = LowCmd()
        cmd_msg.head[0] = 0xFE
        cmd_msg.head[1] = 0xEF
        cmd_msg.level_flag = 0xFF

        for i in range(12):
            cmd_msg.motor_cmd[i].mode = 0x0A
            cmd_msg.motor_cmd[i].q = float(self.target_joints_ros2[i]) #float(self.stand_up_joint_pos[i])  # Target angular(rad)
            cmd_msg.motor_cmd[i].kp = 20.0  #25.0   #100.0   #25.0     # Position(rad) control kp gain
            cmd_msg.motor_cmd[i].dq = 0.0           # Target angular velocity(rad/s)
            cmd_msg.motor_cmd[i].kd = 0.5   #2.0   #0.5     # Position(rad) control kd gain
            cmd_msg.motor_cmd[i].tau = 0.0 
        self.lowcmd_puber.publish(cmd_msg)

    def get_latent(self):
        #--rapid
        obs_history = np.concatenate([
            self.joint_pos_abs_history,
            self.joint_vel_abs_history,
            self.projected_gravity_history,
            self.action_history,
            self.cmd_history,
            ], axis = -1)
        
        obs_history = obs_history.astype(np.float32)
        latent = self.adaptation_sess.run([self.adaptation_output_name], {self.adaptation_input_name: obs_history}) 

        return latent

    def process_orbit_action(self, orbit_action):
        # hip scale reduction
        move = orbit_action * self._action_scale
        for i in range(4):
            move[i] *= self._hip_thigh_scale_reduction
        target_pos = self.orbit_stand_up_joint_pos + move

        # move = orbit_action * self._action_scale
        # target_pos = self.orbit_stand_up_joint_pos + move
        #return target_pos
        return self.orbit_stand_up_joint_pos
    
    def orbit_to_ros2(self, obit):
        ros2 = [obit[1], obit[5], obit[9], 
                obit[0], obit[4], obit[8], 
                obit[3], obit[7], obit[11], 
                obit[2], obit[6], obit[10]]
        return ros2


    # Subscribe low state from ros2_udp, and store the low state in self.state to publish it to low_state_wp topic
    def lowstate_callback(self, data):
        self.state = data
        if INFO_IMU:
            # Info IMU states
            self.imu = data.imu
            self.ang_vel_x = self.imu.gyroscope[0]
            self.ang_vel_y = self.imu.gyroscope[1]
            self.ang_vel_z = self.imu.gyroscope[2]
            self.ang_vel_received = True
            #self.get_logger().info(f"ang_vel_x: {self.ang_vel_x}; ang_vel_y: {self.ang_vel_y}; ang_vel_z: {self.ang_vel_z}")

            self.q0 = self.imu.quaternion[0]
            self.q1 = self.imu.quaternion[1]
            self.q2 = self.imu.quaternion[2]
            self.q3 = self.imu.quaternion[3]
            imu_orientation = np.array([self.q0, self.q1, self.q2, self.q3])  # Example quaternion (identity quaternion)
            imu_orientation = imu_orientation.reshape(1, 4)
            projected_gravity = self.calculate_projected_gravity(imu_orientation)
            self.projected_gravity = projected_gravity.reshape(3,)
            self.projected_gravity_history = np.concatenate((self.projected_gravity_history[:, 3:], self.projected_gravity.reshape((-1, 3))), axis=-1)
            #self.get_logger().info(f"projected_gravity: {self.projected_gravity}")
            #self.get_logger().info(f"projected_gravity_history: {self.multi_history.projected_gravity_history}")
            #self.get_logger().info(f"projected_gravity_history: {self.multi_history.test}")
            #self.get_logger().info(f"q0: {self.q0}; q1: {self.q1}; q2: {self.q2}; q3: {self.q3}")

            self.ax = self.imu.accelerometer[0]
            self.ay = self.imu.accelerometer[1]
            self.az = self.imu.accelerometer[2]
            #self.get_logger().info(f"ax: {self.ax}; ay: {self.ay}; az: {self.az}")
            #self.process_imu_data()
            # self.baselin_count += 1
            # print("self.baselin_count ", self.baselin_count)
            #self.get_logger().info(f"lin_vel_x: {self.lin_vel_x}; lin_vel_y: {self.lin_vel_y}; lin_vel_z: {self.lin_vel_z}")
            #acceleration = [self.ax, self.ay, self.az]

            self.roll = self.imu.rpy[0]
            self.pitch = self.imu.rpy[1]
            self.yaw = self.imu.rpy[2]
            #self.get_logger().info(f"roll: {self.roll}; pitch: {self.pitch}; yaw: {self.yaw}")

        if INFO_MOTOR:
            motor = [None] * 12  # Initialize a list with 12 elements
            # Initialize empty lists to collect joint positions and velocities
            joint_pos_list = []
            joint_vel_list = []
            for i in range(12):
                motor[i] = data.motor_state[i]
                joint_pos = motor[i].q
                joint_vel = motor[i].dq
                # Append each joint position and velocity to the lists
                joint_pos_list.append(joint_pos)
                joint_vel_list.append(joint_vel)
            #ros2
            self.joint_pos_ros2 = np.array(joint_pos_list) #to stand up
            #ros2 (joint_pos_list, joint_vel_list) -> orbit (joint_pos_list_orbit, joint_vel_list_orbit)      
            joint_pos_list_orbit = self.ros2_to_orbit(joint_pos_list)
            joint_vel_list_orbit = self.ros2_to_orbit(joint_vel_list)
            # Convert the lists into numpy arrays
            self.joint_pos_array = np.array(joint_pos_list_orbit)
            self.joint_vel_array = np.array(joint_vel_list_orbit)
            # self.get_logger().info(f"joint_pos : {self.joint_pos_array}")
            # self.get_logger().info(f"joint_vel : {self.joint_vel_array}")
            #breakpoint()

            #absolute joint pos and vel
            self.joint_pos_abs_history = np.concatenate((self.joint_pos_abs_history[:, 12:], self.joint_pos_array.reshape((-1, 12))), axis=-1)
            self.joint_vel_abs_history = np.concatenate((self.joint_vel_abs_history[:, 12:], self.joint_vel_array.reshape((-1, 12))), axis=-1)

        self.obs = self.integrate_subs()
 
    def calculate_projected_gravity(self, imu_orientation):
        """
        Calculate the projected gravity vector in the robot's frame using the inverse quaternion rotation.
        
        Args:
            imu_orientation: The orientation quaternion in (w, x, y, z). Shape is (1, 4).
        
        Returns:
            The projected gravity vector in (x, y, z). Shape is (1, 3).
        """
        projected_gravity = self.quat_rotate_inverse(imu_orientation, GRAVITY_VEC_W.reshape(1, 3))
        return projected_gravity
    
    def quat_rotate_inverse(self, q, v):
        """
        Rotate a vector by the inverse of a quaternion.

        Args:
            q: The quaternion in (w, x, y, z). Shape is (1, 4).
            v: The vector in (x, y, z). Shape is (1, 3).

        Returns:
            The rotated vector in (x, y, z). Shape is (1, 3).
        """
        q_w = q[:, 0].reshape(-1, 1)  # Shape (1, 1)
        q_vec = q[:, 1:]  # Shape (1, 3)
        a = v * (2.0 * q_w**2 - 1.0)  # Shape (1, 3)
        b = np.cross(q_vec, v) * q_w * 2.0  # Shape (1, 3)
        c = q_vec * np.sum(q_vec * v, axis=1, keepdims=True) * 2.0  # Shape (1, 3)
        return a - b + c
    
    
        ros2 = [obit[1], obit[5], obit[9], 
                obit[0], obit[4], obit[8], 
                obit[3], obit[7], obit[11], 
                obit[2], obit[6], obit[10]]
        return ros2

    def ros2_to_orbit(self, ros2):
        orbit = [ros2[3], ros2[0], ros2[9], ros2[6],
                 ros2[4], ros2[1], ros2[10], ros2[7],
                 ros2[5], ros2[2], ros2[11], ros2[8]]
        return orbit

    def integrate_subs(self):
        #--rapid
        integrated_subs = np.concatenate([
        ])

        #convert rank one into rank two
        integrated_subs = integrated_subs.reshape(1, -1) 

        return integrated_subs

    # Publish self.state to rl_main_node
    def lowstate_wp_publish(self):
        self.lowstate_wp_puber.publish(self.state)

def main(args=None):
    rclpy.init(args=args)  # Initialize rclpy
    Multi_history_node = MultiHistory()  # Create an instance of the RlSubPub class
    rclpy.spin(Multi_history_node)                               # Keeps the node running, processing incoming messages
    rclpy.shutdown()


if __name__ == '__main__':
    main()