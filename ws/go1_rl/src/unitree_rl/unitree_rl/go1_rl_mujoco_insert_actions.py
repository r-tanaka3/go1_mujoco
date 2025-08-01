#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from unitree_go.msg import LowState, SportModeState, LowCmd, IMUState, MotorState
from math import tanh
import time
import numpy as np
import argparse
#from unitree_sdk2py.utils.crc import CRC

import onnx
import onnxruntime

import os
import pickle

import matplotlib.pyplot as plt

from std_msgs.msg import String
from std_msgs.msg import Float32MultiArray
from geometry_msgs.msg import Twist

# Add torch import for logging
import torch
from datetime import datetime

GRAVITY_VEC_W = np.array([0, 0, -1])  # Gravity vector in world frame

INFO_IMU = 1        # Set 1 to info IMU states
INFO_MOTOR = 1      # Set 1 to info motor states
INFO_VEL = 1
INFO_FOOT_STATE = 0 # Set 1 to info foot states (foot position and velocity in body frame)


TEACHER_STUDENT = 0
ESTIMATOR = 0
MULTIHISTORY = 0

KEY_BOARD = 0

# Add logging configuration
ENABLE_LOGGING = True  # Set to True to enable observation/action logging
LOG_INTERVAL = 1000    # Save log every 1000 steps


class RlSubPub(Node):
    def __init__(self, model_path):
        super().__init__("rl_main_node") #node name

        #load onnx model
        self.load_model(model_path)

        # Initialize velocity attributes
        self.lin_vel_x = 0.0
        self.lin_vel_y = 0.0
        self.lin_vel_z = 0.0
        self.ang_vel_x = 0.0
        self.ang_vel_y = 0.0
        self.ang_vel_z = 0.0
        self.joint_pos_ros2 = np.zeros(12)
        self.joint_pos_orbit = np.zeros(12)
        self.joint_vel_orbit = np.zeros(12)
        self.last_action = np.zeros(12)
        self.projected_gravity = np.zeros(3)
        self.height_scan = np.zeros(187)
        if KEY_BOARD:
            self.cmd_lin_x = 0.0
            self.cmd_lin_y = 0.0
            self.cmd_ang_z = 0.0
            self.velocity_commands = np.array([self.cmd_lin_x, self.cmd_lin_y, self.cmd_ang_z])
        else:
            self.velocity_commands = np.array([0.3, 0.0, 0.0])

        if TEACHER_STUDENT:
            #history
            self.num_history = 15
            self.lin_vel_history = np.zeros((1, self.num_history*3))
            self.ang_vel_history = np.zeros((1, self.num_history*3))
            self.command_history = np.zeros((1, self.num_history*3))
            self.action_history = np.zeros((1, self.num_history*12))
            self.projected_gravity_history = np.zeros((1, self.num_history*3))
            self.joint_pos_abs_history = np.zeros((1, self.num_history*12))
            self.joint_vel_abs_history = np.zeros((1, self.num_history*12))
            self.joint_pos_rel_history = np.zeros((1, self.num_history*12))
            self.joint_vel_rel_history = np.zeros((1, self.num_history*12))
        else:
            # Initialize dummy variables for non-teacher-student mode
            self.num_history = 0


        #ros2     
                                            #hip thigh calf
        self.stand_up_joint_pos = np.array([-0.1, 0.8, -1.5,  #FR
                                             0.1, 0.8, -1.5,  #FL
                                            -0.1, 1.0, -1.5,  #RR
                                             0.1, 1.0, -1.5]) #RL

        self.stand_down_joint_pos = np.array([-0.02, 1.3, -2.8, 
                                              -0.02, 1.3, -2.8, 
                                              -0.02, 1.3, -2.8, 
                                              -0.02, 1.3, -2.8 ])
    
        #self.dt = 2.0
        self.dt = 0.005 #0.005
        self.running_time = 0.0
        self.rate_count = 0
        self.posCmd = np.zeros(12)
        self.P_STIFF = 10.0   #80.0
        self.posStiffCmd = np.full(12, self.P_STIFF)
        self.init_pos = np.zeros(12)

        # For lowcmd
        #self.crc = CRC()

        # Initialize ros2 subs and pubs
        self.ros2_set()

        # Set adjustable parameters
        self.set_params()

        if MULTIHISTORY:
            self.cmd_history = np.zeros((1, self.num_history*3))
            self.action_history = np.zeros((1, self.num_history*12))
        
        # Initialize attributes that will be set in callbacks
        self.imu = None
        self.ang_vel = np.zeros(3)
        self.q0 = self.q1 = self.q2 = self.q3 = 0.0
        self.ax = self.ay = self.az = 0.0
        self.roll = self.pitch = self.yaw = 0.0
        self.lin_vel = np.zeros(3)
        self.foot_pos = np.zeros(12)
        self.foot_vel = np.zeros(12)
        self.target_joints_orbit = np.zeros(12)
        self.target_joints_ros2 = np.zeros(12)

        if MULTIHISTORY and TEACHER_STUDENT:
            self.cmd_history = np.zeros((1, self.num_history*3))
            self.action_history = np.zeros((1, self.num_history*12))
        
        self.standup_complete = False
        self.imu_received = False
        self.motor_received = False
        self.lin_vel_received = False

        # Initialize lowcmd
        self.init_cmd()

        # Add logging initialization
        if ENABLE_LOGGING:
            self.log_observations = []
            self.log_actions = []
            self.log_processed_actions = []
            self.log_counter = 0
            
            # Create logs directory structure
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            logs_base_dir = "logs"
            self.log_dir = os.path.join(logs_base_dir, f"go1_logs_{timestamp}")
            os.makedirs(self.log_dir, exist_ok=True)
            print(f"ログディレクトリを作成しました: {self.log_dir}")

        # Load recorded data
        data_path = "/home/mujoco/projects/ws/policies/recorded_data_2025-07-06_09-29-38.pkl"
        if not os.path.exists(data_path):
            print(f"[ERROR]: Data file not found at: {data_path}")
            return
        
        print(f"[INFO]: Loading recorded data from: {data_path}")
        with open(data_path, 'rb') as f:
            recorded_data = pickle.load(f)
        
        # Extract actions and validate
        self.recorded_actions = recorded_data['actions']
        
        print(f"[INFO]: Loaded {len(self.recorded_actions)} recorded actions")
        print(f"[INFO]: Action shape: {self.recorded_actions.shape}")

        self.action_index = 0

        # Start
        print("Press enter to start")
        input()
        self.standup()
        self.initialize_pose()

    def load_model(self, model_path):
        # load onnx model and start session
        if TEACHER_STUDENT:
            #--teacher-student
            if MULTIHISTORY:
                pass
            else:
                ###---IsaacLab---###

                #-Go1-#
                #--Go1 motor MLP
                policy_model_path = "/home/koji/go1_inference_ws/src/unitree_rl/src/unitree_rl/files/policy_teacher_student_mujoco.onnx"
                adaptation_model_path = "/home/koji/go1_inference_ws/src/unitree_rl/src/unitree_rl/files/adaptation_teacher_student_mujoco.onnx"
                
                #-Go2-#
                #--
                # policy_model_path = "/home/alienware/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_Go2_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc0125004_push_heading_false_rapid_hidden_adaptation48_kl74_hip_reduction05_flat.onnx"
                # adaptation_model_path = "/home/alienware/unitree_ros2/unitree_ws/src/unitree_rl/files/adaptation_Go2_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc0125004_push_heading_false_rapid_hidden_adaptation48_kl74_hip_reduction05_flat.onnx"
                #--
                # policy_model_path = "/home/alienware/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_Go2_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_base_lin_vel_base_ang_vel_same_frequency_rapid_pos_bestrew_fc10004_push_heading_false_rapid_hidden_adaptation48_kl74_hip_reduction05_flat.onnx"
                # adaptation_model_path = "/home/alienware/unitree_ros2/unitree_ws/src/unitree_rl/files/adaptation_Go2_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_base_lin_vel_base_ang_vel_same_frequency_rapid_pos_bestrew_fc10004_push_heading_false_rapid_hidden_adaptation48_kl74_hip_reduction05_flat.onnx"
                #--
                # policy_model_path = "/home/alienware/unitree_ros2/unitree_ws/src/unitree_rl/files/policy.onnx"
                # adaptation_model_path = "/home/alienware/unitree_ros2/unitree_ws/src/unitree_rl/files/adaptation.onnx"
               
        elif ESTIMATOR:
            policy_model_path = "/home/techshare/go1_ws/src/unitree_rl/src/unitree_rl/files/.onnx"
            estimator_model_path = "/home/techshare/go1_ws/src/unitree_rl/src/unitree_rl/files/.onnx"

        else:
            policy_model_path = model_path

        #--policy
        policy_model = onnx.load(policy_model_path)
        onnx.checker.check_model(policy_model)
        print(onnx.helper.printable_graph(policy_model.graph))
        self.policy_sess = onnxruntime.InferenceSession(policy_model.SerializeToString())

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

        if TEACHER_STUDENT:
            #--adaptation
            adaptation_model = onnx.load(adaptation_model_path)
            onnx.checker.check_model(adaptation_model)
            print(onnx.helper.printable_graph(adaptation_model.graph))
            self.adaptation_sess = onnxruntime.InferenceSession(adaptation_model.SerializeToString())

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
        elif ESTIMATOR:
            #--estimator
            estimator_model = onnx.load(estimator_model_path)
            onnx.checker.check_model(estimator_model)
            print(onnx.helper.printable_graph(estimator_model.graph))
            self.estimator_sess = onnxruntime.InferenceSession(estimator_model.SerializeToString())

            #--estimator
            print("----Estimator----")
            # input data
            self.estimator_input_name = self.estimator_sess.get_inputs()[0].name
            print("Input name  :", self.estimator_input_name)
            estimator_input_shape = self.estimator_sess.get_inputs()[0].shape
            print("Input shape :", estimator_input_shape)
            estimator_input_type = self.estimator_sess.get_inputs()[0].type
            print("Input type  :", estimator_input_type)
            # output data
            self.estimator_output_name = self.estimator_sess.get_outputs()[0].name
            print("Output name  :", self.estimator_output_name)  
            estimator_output_shape = self.estimator_sess.get_outputs()[0].shape
            print("Output shape :", estimator_output_shape)
            estimator_output_type = self.estimator_sess.get_outputs()[0].type
            print("Output type  :", estimator_output_type)

    def ros2_set(self):
        #ROS2 settings
        self.lowstate_topic = "/lowstate"
        self.sportstate_topic = "/sportmodestate"
        self.lowcmd_topic = "/lowcmd"
        if KEY_BOARD:
            self.cmd_topic = "cmd_vel"

        # Subscriber
        self.lowstate_suber = self.create_subscription(LowState, self.lowstate_topic, self.lowstate_callback, 10)
        self.sportstate_suber = self.create_subscription(SportModeState, self.sportstate_topic, self.sportstate_callback, 10)
        if KEY_BOARD:
            self.keyboard_suber = self.create_subscription(Twist, self.cmd_topic, self.keyboard_callback, 10)
        
        # Publisher
        self.lowcmd_puber = self.create_publisher(LowCmd, self.lowcmd_topic, 10)

        timer_period = 0.02

        self.timer_ = self.create_timer(timer_period, self.lowcmd_ts_publish)

    def set_params(self):
        self.mean_std_interval = 10000
        self.visualization_interval = 1000
        self.sensor_interval = 120
        self.output_interval = 40
        self.lowcmd_count = 0
        self.history_count = 0
        self.baselin_count = 0

        #orbit
        self.orbit_stand_up_joint_pos = self.ros2_to_orbit(self.stand_up_joint_pos)
        
        self._action_scale = 0.25
        self._hip_scale_reduction = 1.0
        self._thigh_scale_reduction = 0.5
        self._Fthigh_scale_reduction = 0.5
        self._hip_thigh_scale_reduction = 0.5


    def keyboard_callback(self, data):
        lin_x = data.linear.x
        lin_y = data.linear.y
        ang_z = data.angular.z
        # if lin_x == 0.5:
        #     lin_x = 0.4
        # if lin_y == 0.5:
        #     lin_y = 0.4
        self.cmd_lin_x = lin_x
        self.cmd_lin_y = lin_y
        self.cmd_ang_z = ang_z

    def lowstate_callback(self, data):
        if INFO_IMU:
            # Info IMU states
            self.imu = data.imu_state
            self.ang_vel_x = self.imu.gyroscope[0]
            self.ang_vel_y = self.imu.gyroscope[1]
            self.ang_vel_z = self.imu.gyroscope[2]
            self.ang_vel = np.array([self.ang_vel_x, self.ang_vel_y, self.ang_vel_z])
            #self.get_logger().info(f"ang_vel_x: {self.ang_vel_x}; ang_vel_y: {self.ang_vel_y}; ang_vel_z: {self.ang_vel_z}")
            if TEACHER_STUDENT:
                self.ang_vel_history = np.concatenate((self.ang_vel_history[:, 3:], self.ang_vel.reshape((-1, 3))), axis=-1)

            self.q0 = self.imu.quaternion[0]
            self.q1 = self.imu.quaternion[1]
            self.q2 = self.imu.quaternion[2]
            self.q3 = self.imu.quaternion[3]
            imu_orientation = np.array([self.q0, self.q1, self.q2, self.q3])  # Example quaternion (identity quaternion)
            imu_orientation = imu_orientation.reshape(1, 4)
            projected_gravity = self.calculate_projected_gravity(imu_orientation)
            self.projected_gravity = projected_gravity.reshape(3,)
            if MULTIHISTORY:
                pass
            elif TEACHER_STUDENT:
                self.projected_gravity_history = np.concatenate((self.projected_gravity_history[:, 3:], self.projected_gravity.reshape((-1, 3))), axis=-1)
            #self.get_logger().info(f"projected_gravity: {self.projected_gravity}")
            #self.get_logger().info(f"projected_gravity_history: {self.multi_history.projected_gravity_history}")
            #self.get_logger().info(f"projected_gravity_history: {self.multi_history.test}")
            #self.get_logger().info(f"q0: {self.q0}; q1: {self.q1}; q2: {self.q2}; q3: {self.q3}")

            self.ax = self.imu.accelerometer[0]
            self.ay = self.imu.accelerometer[1]
            self.az = self.imu.accelerometer[2]
            #self.get_logger().info(f"ax: {self.ax}; ay: {self.ay}; az: {self.az}")

            self.roll = self.imu.rpy[0]
            self.pitch = self.imu.rpy[1]
            self.yaw = self.imu.rpy[2]
            #self.get_logger().info(f"roll: {self.roll}; pitch: {self.pitch}; yaw: {self.yaw}")

            self.imu_received = True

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
            self.joint_pos_ros2 = np.array(joint_pos_list)
            #ros2 (joint_pos_list, joint_vel_list) -> orbit (joint_pos_list_orbit, joint_vel_list_orbit)      
            joint_pos_list_orbit = self.ros2_to_orbit(joint_pos_list)
            joint_vel_list_orbit = self.ros2_to_orbit(joint_vel_list)
            # Convert the lists into numpy arrays
            self.joint_pos_orbit = np.array(joint_pos_list_orbit) - np.array(self.orbit_stand_up_joint_pos)
            self.joint_vel_orbit = np.array(joint_vel_list_orbit)
            # self.get_logger().info(f"joint_pos : {self.joint_pos_orbit}")
            # self.get_logger().info(f"joint_vel : {self.joint_vel_orbit}")
            #breakpoint()

            if MULTIHISTORY:
                pass
            elif TEACHER_STUDENT:
                #absolute joint pos and vel
                self.joint_pos_abs_history = np.concatenate((self.joint_pos_abs_history[:, 12:], self.joint_pos_orbit.reshape((-1, 12))), axis=-1)
                self.joint_vel_abs_history = np.concatenate((self.joint_vel_abs_history[:, 12:], self.joint_vel_orbit.reshape((-1, 12))), axis=-1)
        
            # #relative joint pos and vel
            # joint_pos_rel = self.joint_pos_orbit - self.orbit_stand_up_joint_pos
            # joint_vel_rel = self.joint_vel_orbit
            # self.joint_pos_rel_history = np.concatenate((self.joint_pos_rel_history[:, 12:], joint_pos_rel.reshape((-1, 12))), axis=-1)
            # self.joint_vel_rel_history = np.concatenate((self.joint_vel_rel_history[:, 12:], joint_vel_rel.reshape((-1, 12))), axis=-1)

            self.motor_received = True
          
    def sportstate_callback(self, data):
        if INFO_VEL:
            # Info motion states
            self.lin_vel_x = data.velocity[0]
            self.lin_vel_y = data.velocity[1]
            self.lin_vel_z = data.velocity[2]
            self.lin_vel = np.array([self.lin_vel_x, self.lin_vel_y, self.lin_vel_z])
            self.yaw = data.yaw_speed
            #self.get_logger().info(f"lin_vel_x: {self.lin_vel_x}; lin_vel_y: {self.lin_vel_y}; lin_vel_z: {self.lin_vel_z}; yaw: {self.yaw}")
            if TEACHER_STUDENT:
                self.lin_vel_history = np.concatenate((self.lin_vel_history[:, 3:], self.lin_vel.reshape((-1, 3))), axis=-1)

            self.lin_vel_received = True

        if INFO_FOOT_STATE:
            # Info foot states (foot position and velocity in body frame)
            self.foot_pos = data.foot_position_body
            self.foot_vel = data.foot_speed_body
            self.get_logger().info(f"Foot position and velcity relative to body -- num: 0; x: {self.foot_pos[0]}; y: {self.foot_pos[1]}; z: {self.foot_pos[2]}, vx: {self.foot_vel[0]}; vy: {self.foot_vel[1]}; vz: {self.foot_vel[2]}")
            self.get_logger().info(f"Foot position and velcity relative to body -- num: 1; x: {self.foot_pos[3]}; y: {self.foot_pos[4]}; z: {self.foot_pos[5]}, vx: {self.foot_vel[3]}; vy: {self.foot_vel[4]}; vz: {self.foot_vel[5]}")
            self.get_logger().info(f"Foot position and velcity relative to body -- num: 2; x: {self.foot_pos[6]}; y: {self.foot_pos[7]}; z: {self.foot_pos[8]}, vx: {self.foot_vel[6]}; vy: {self.foot_vel[7]}; vz: {self.foot_vel[8]}")
            self.get_logger().info(f"Foot position and velcity relative to body -- num: 3; x: {self.foot_pos[9]}; y: {self.foot_pos[10]}; z: {self.foot_pos[11]}, vx: {self.foot_vel[9]}; vy: {self.foot_vel[10]}; vz: {self.foot_vel[11]}")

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


    def process_orbit_action(self, orbit_action):
        # hip scale reduction
        print("orbit_action ", orbit_action)
        move = orbit_action * self._action_scale
        print("move ", move)
        for i in range(4):
            move[i] *= self._hip_thigh_scale_reduction
        target_pos = self.orbit_stand_up_joint_pos + move
        print("target_pos ", target_pos)

        # move = orbit_action * self._action_scale
        # target_pos = self.orbit_stand_up_joint_pos + move
        return target_pos
        #return self.orbit_stand_up_joint_pos

    def ros2_to_orbit(self, ros2):
        orbit = [ros2[3], ros2[0], ros2[9], ros2[6],
                 ros2[4], ros2[1], ros2[10], ros2[7],
                 ros2[5], ros2[2], ros2[11], ros2[8]]
        return orbit
    
    def orbit_to_ros2(self, obit):
        ros2 = [obit[1], obit[5], obit[9], 
                obit[0], obit[4], obit[8], 
                obit[3], obit[7], obit[11], 
                obit[2], obit[6], obit[10]]
        return ros2

    def get_latent(self):
        if not TEACHER_STUDENT:
            # Return empty latent for non-teacher-student mode
            return [np.zeros((1, 0))]
            
        obs_history = np.concatenate([
            # self.lin_vel_history,  # lin_vel
            # self.ang_vel_history,  # ang_vel
            self.joint_pos_abs_history,  # joint_pos (flattened if necessary)
            self.joint_vel_abs_history,  # joint_vel (flattened if necessary)
            self.projected_gravity_history,
            self.action_history,  # last_actions (flattened if necessary)
            self.command_history,  # velocity commands (flattened if necessary)
            ], axis = -1)
        
        obs_history = obs_history.astype(np.float32)
        latent = self.adaptation_sess.run([self.adaptation_output_name], {self.adaptation_input_name: obs_history}) 

        return latent


    def lowcmd_ts_publish(self):
        if not (self.standup_complete and self.imu_received and self.motor_received and self.lin_vel_received):
            # If data has not been received from both topics, do nothing
            print("[ERROR]: Data has not been received from all topics yet. Waiting for data...")
            return
        
        # print("joint position after standup: ", self.joint_pos_ros2)
        
        self.lowcmd_count += 1

        cmd_msg = LowCmd()

        if KEY_BOARD:
            self.velocity_commands = np.array([self.cmd_lin_x, self.cmd_lin_y, self.cmd_ang_z])
            print("velocity commands ", self.velocity_commands)

        #observation
        obs = self.integrate_subs()

        if TEACHER_STUDENT:
            #history
            self.command_history = np.concatenate((self.command_history[:, 3:], self.velocity_commands.reshape((-1, 3))), axis=-1)
            self.action_history = np.concatenate((self.action_history[:, 12:], self.last_action.reshape((-1, 12))), axis=-1)
            latent = self.get_latent()

            #obs + obs_history
            inputs = np.concatenate((obs, latent[0]), axis = -1)
        else:
            # For non-teacher-student mode, just use observations
            inputs = obs
            
        inputs = inputs.astype(np.float32)
        # print("inputs ", inputs.shape) #(1, 60)

        action = self.policy_sess.run([self.policy_output_name], {self.policy_input_name: inputs}) #orbit
        action = action[0].flatten() #<class 'numpy.ndarray'> #orbit

                # Use recorded actions if available
        if self.action_index < len(self.recorded_actions):
            action = self.recorded_actions[self.action_index]
            self.action_index += 1
            print(f"Using recorded action {self.action_index}/{len(self.recorded_actions)}: {action}")
            action = action[0].flatten()

        #orbit 
        self.last_action = np.array(action) #record lonast action as a numpy array 
        self.last_action = self.last_action.reshape(12) #change the shape into (12,)

        #orbit
        self.target_joints_orbit = self.process_orbit_action(action) #<class 'numpy.ndarray'>

        #orbit -> ros2
        self.target_joints_ros2 = self.orbit_to_ros2(self.target_joints_orbit)
        # print("target joint position: ", self.target_joints_ros2)

        # Add logging for raw observation and action
        if ENABLE_LOGGING:
            # Log raw observation (inputs to the policy)
            self.log_observations.append(inputs.copy())
            # Log raw action (output from the policy)
            self.log_actions.append(action.copy())
            # Log processed action (target joint positions)
            self.log_processed_actions.append(self.target_joints_orbit.copy())
            self.log_counter += 1
            
            # Save logs periodically
            if self.log_counter % LOG_INTERVAL == 0:
                self.save_logs()
                print(f"ログを保存しました (ステップ: {self.log_counter})")

        for i in range(12):
            cmd_msg.motor_cmd[i].q = float(self.target_joints_ros2[i]) #float(self.stand_up_joint_pos[i])  # Target angular(rad)
            cmd_msg.motor_cmd[i].kp = 20.0  #25.0   #100.0   #25.0     # Position(rad) control kp gain
            cmd_msg.motor_cmd[i].dq = 0.0           # Target angular velocity(rad/s)
            cmd_msg.motor_cmd[i].kd = 0.5   #2.0   #0.5     # Position(rad) control kd gain
            cmd_msg.motor_cmd[i].tau = 0.0          # target torque (N.m)
        # cmd_msg.motor_cmd[0].tau = -0.65
        # cmd_msg.motor_cmd[3].tau = 0.65
        # cmd_msg.motor_cmd[6].tau = -0.65
        # cmd_msg.motor_cmd[9].tau = 0.65

        self.lowcmd_puber.publish(cmd_msg)
        #print("self.lowcmd_count ", self.lowcmd_count)
        #self.get_logger().info("Publishing the low level command")

        self.imu_received = False
        self.motor_received = False
        self.lin_vel_received = False
    
    def integrate_subs(self):
        if TEACHER_STUDENT:
            #--rapid
            integrated_subs = np.concatenate([
                # self.lin_vel,
                # self.ang_vel,
                self.joint_pos_orbit,  # joint_pos (flattened if necessary)
                self.joint_vel_orbit,  # joint_vel (flattened if necessary)
                self.projected_gravity,
                self.last_action,  # last_actions (flattened if necessary)
                self.velocity_commands,  # velocity commands (flattened if necessary)
            ])
        else:
            # For non-teacher-student mode, create a simpler observation
            integrated_subs = np.concatenate([
                self.projected_gravity,
                self.joint_pos_orbit,  # joint_pos (flattened if necessary)
                self.joint_vel_orbit,  # joint_vel (flattened if necessary)
                self.last_action,  # last_actions (flattened if necessary)
                self.velocity_commands,  # velocity commands (flattened if necessary)
            ])
            
        #convert rank one into rank two
        integrated_subs = integrated_subs.reshape(1, -1) 

        return integrated_subs
    
    def initialize_pose(self):
        cmd_msg = LowCmd()

        dt = 0.005
        runing_time = 0.0

        while True:
            runing_time += dt
            if (runing_time < 100.0):
                for i in range(12):
                    cmd_msg.motor_cmd[i].q = self.stand_up_joint_pos[i]
                    cmd_msg.motor_cmd[i].kp = 20.0
                    cmd_msg.motor_cmd[i].dq = 0.0
                    cmd_msg.motor_cmd[i].kd = 0.5
                    cmd_msg.motor_cmd[i].tau = 0.0

                self.lowcmd_puber.publish(cmd_msg)
            else:
                break
        self.standup_complete = True

    def standup(self):
        cmd_msg = LowCmd()
        
        dt = 0.005
        runing_time = 0.0

        while True:
            runing_time += dt
            if (runing_time < 100.0):
                # Stand up in first 3 second
                #print("stand up")
                # Total time for standing up or standing down is about 1.2s
                phase = np.tanh(runing_time / 80.0)
                for i in range(12):
                    cmd_msg.motor_cmd[i].q = phase * self.stand_up_joint_pos[i] + (
                        1 - phase) * self.stand_down_joint_pos[i]
                    cmd_msg.motor_cmd[i].kp = phase * 50.0 + (1 - phase) * 20.0
                    cmd_msg.motor_cmd[i].dq = 0.0
                    cmd_msg.motor_cmd[i].kd = phase * 3.5 + (1 - phase) * 0.5
                    cmd_msg.motor_cmd[i].tau = 0.0

                    #print("desired position when standing up ", cmd_msg.motor_cmd[i].q)
                    #cmd_msg.crc = self.crc.Crc(cmd_msg)

                #get_crc(cmd_msg)
                self.lowcmd_puber.publish(cmd_msg)  # Publish lowcmd message
                
            else:
                break

        # step_start = time.perf_counter()
        # self.running_time += self.dt
        # if (self.running_time < 3.0):
        #     # Stand up in first 3 second
        #     #print("stand up")
        #     # Total time for standing up or standing down is about 1.2s
        #     phase = np.tanh(self.running_time / 1.2)
        #     for i in range(12):
        #         self.cmd_msg.motor_cmd[i].mode = 0x0A
        #         self.cmd_msg.motor_cmd[i].q = phase * self.stand_up_joint_pos[i] + (
        #             1 - phase) * self.init_joint_pos[i]
        #         self.cmd_msg.motor_cmd[i].kp = phase * 50.0 + (1 - phase) * 20.0
        #         self.cmd_msg.motor_cmd[i].dq = 0.0
        #         self.cmd_msg.motor_cmd[i].kd = 3.5
        #         self.cmd_msg.motor_cmd[i].tau = 0.0
        #     # self.cmd_msg.motor_cmd[0].q += 0.120
        #     # self.cmd_msg.motor_cmd[6].q += 0.225
        #     self.cmd_msg.motor_cmd[0].tau = 0.65
        #     self.cmd_msg.motor_cmd[3].tau = -0.65
        #     self.cmd_msg.motor_cmd[6].tau = 0.65
        #     self.cmd_msg.motor_cmd[9].tau = -0.65
        # else:
        #     # Set the flag indicating standup is completed
        #     self.standup_complete = True
        
        # #cmd.crc = crc.Crc(cmd)
        # self.lowcmd_puber.publish(self.cmd_msg)
        # #self.get_logger().info("Publishing standup command")

        # time_until_next_step = self.dt - (time.perf_counter() - step_start)
        # if time_until_next_step > 0:
        #     time.sleep(time_until_next_step)
        
        # #self.baselin_count = 0
        

    def init_cmd(self):
        cmd_msg = LowCmd()
        # Initialize the motor_cmd list with 20 MotorCmd objects
        for i in range(20):
            cmd_msg.motor_cmd[i].mode = 0x01  # Set torque mode, 0x00 is passive mode
            cmd_msg.motor_cmd[i].q = 0.0
            cmd_msg.motor_cmd[i].kp = 0.0
            cmd_msg.motor_cmd[i].dq = 0.0
            cmd_msg.motor_cmd[i].kd = 0.0
            cmd_msg.motor_cmd[i].tau = 0.0

        # self.init_joint_pos = self.joint_pos_ros2

    def save_logs(self):
        """観測とアクションのログをptファイルとして保存"""
        if not ENABLE_LOGGING or len(self.log_observations) == 0:
            return
            
        # Convert lists to tensors
        observations_tensor = torch.tensor(np.array(self.log_observations), dtype=torch.float32)
        actions_tensor = torch.tensor(np.array(self.log_actions), dtype=torch.float32)
        processed_actions_tensor = torch.tensor(np.array(self.log_processed_actions), dtype=torch.float32)
        
        # Save tensors to pt files
        obs_filename = os.path.join(self.log_dir, f"observations_step_{self.log_counter}.pt")
        action_filename = os.path.join(self.log_dir, f"actions_step_{self.log_counter}.pt")
        processed_action_filename = os.path.join(self.log_dir, f"processed_actions_step_{self.log_counter}.pt")
        
        torch.save(observations_tensor, obs_filename)
        torch.save(actions_tensor, action_filename)
        torch.save(processed_actions_tensor, processed_action_filename)
        
        print(f"観測データの形状: {observations_tensor.shape}")
        print(f"アクションデータの形状: {actions_tensor.shape}")
        print(f"処理済みアクションデータの形状: {processed_actions_tensor.shape}")
        
        # Clear lists to save memory
        self.log_observations.clear()
        self.log_actions.clear()
        self.log_processed_actions.clear()

    def cleanup_logs(self):
        """プログラム終了時の最終ログ保存"""
        if ENABLE_LOGGING and len(self.log_observations) > 0:
            self.save_logs()
            print(f"最終ログを保存しました。合計ステップ数: {self.log_counter}")
    

def main(args=None):
    parser = argparse.ArgumentParser(description='Go1 RL Mujoco Controller')
    parser.add_argument('--model_path', type=str, required=True, 
                        help='Path to the ONNX model file')
    
    # Parse command line arguments
    cmd_args = parser.parse_args()
    
    rclpy.init(args=args)  # Initialize rclpy
    rl_main_node = RlSubPub(model_path=cmd_args.model_path)  # Create an instance of the RlSubPub class
    
    try:
        rclpy.spin(rl_main_node)                               # Keeps the node running, processing incoming messages
    except KeyboardInterrupt:
        print("キーボード割り込みを検出しました。ログを保存中...")
    except Exception as e:
        print(f"エラーが発生しました: {e}")
    finally:
        # Save final logs before shutdown
        if ENABLE_LOGGING:
            rl_main_node.cleanup_logs()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

##For actuator
# ros
# FR_hip   0
# FR_thig  1
# FR_calf  2

# FL_hip   3
# FL_thig  4
# FL_calf  5

# RR_hip   6
# RR_thig  7
# RR_calf  8

# RL_hip   9
# RL_thig  10
# RL_calf  11

# orbit
# FL_hip 0 -> 3
# FR_hip 1 -> 0
# RL_hip 2 -> 9
# RR_hip 3 -> 6

# FL_thigh 4 -> 4
# FR_thigh 5 -> 1
# RL_thigh 6 -> 10
# RR_thigh 7 -> 7

# FL_calf 8  -> 5
# FR_calf 9  -> 2
# RL_calf 10 -> 11
# RR_calf 11 -> 8


# def clip_effort(self, effort):
        
#         return effort

# def compute_effort(self, target_joints): 
#     # compute errors
#     error_pos = target_joints - self.joint_pos_orbit
#     error_vel =  - self.joint_vel_orbit
#     # calculate the desired joint torques 
#     computed_effort = self.stiffness * error_pos + self.damping * error_vel + control_action.joint_efforts
#                                 self.kp                       self.kd                           #tau
#     #print("actuator_pd.py: self.computed_effort", self.computed_effort)
#     # clip the torques based on the motor limits
#     applied_effort = self.clip_effort(computed_effort) #-23~23 for each 12 joint
#     return applied_effort

