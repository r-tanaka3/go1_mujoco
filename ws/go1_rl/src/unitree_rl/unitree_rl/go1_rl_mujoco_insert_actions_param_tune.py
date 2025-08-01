#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from unitree_go.msg import LowState, SportModeState, LowCmd, IMUState, MotorState
from math import tanh
import time
import numpy as np
import argparse

import onnx
import onnxruntime

import os
import pickle

import matplotlib.pyplot as plt

from std_msgs.msg import String
from std_msgs.msg import Float32MultiArray

# Add torch import for logging
import torch
from datetime import datetime

GRAVITY_VEC_W = np.array([0, 0, -1])  # Gravity vector in world frame

INFO_IMU = 1        # Set 1 to info IMU states
INFO_MOTOR = 1      # Set 1 to info motor states
INFO_VEL = 1
INFO_FOOT_STATE = 0  # Set 1 to info foot states (foot position and velocity in body frame)

# Add logging configuration
ENABLE_LOGGING = True  # Set to True to enable observation/action logging
LOG_INTERVAL = 1000    # Save log every 1000 steps


class RlSubPub(Node):
    def __init__(self, model_path):
        super().__init__("rl_main_node") #node name

        # --- ① IsaacLab と同じ PD ゲインを定義 ---
        # joint order: [FR_hip, FR_thigh, FR_calf, FL_hip, …]
        self.kp_values = np.array([
            15.0,  20.0, 20.0,   # FR: hip_roll, hip_pitch, knee
            15.0,  20.0, 20.0,   # FL
            15.0,  20.0, 20.0,   # RR
            15.0,  20.0, 20.0    # RL
        ])
        self.kd_values = np.array([
            0.5, 0.5, 0.5,
            0.5, 0.5, 0.5,
            0.5, 0.5, 0.5,
            0.5, 0.5, 0.5
        ])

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
        self.velocity_commands = np.array([0.3, 0.0, 0.0])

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

        # Initialize ros2 subs and pubs
        self.ros2_set()

        # Set adjustable parameters
        self.set_params()
        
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

    def ros2_set(self):
        #ROS2 settings
        self.lowstate_topic = "/lowstate"
        self.sportstate_topic = "/sportmodestate"
        self.lowcmd_topic = "/lowcmd"

        # Subscriber
        self.lowstate_suber = self.create_subscription(LowState, self.lowstate_topic, self.lowstate_callback, 10)
        self.sportstate_suber = self.create_subscription(SportModeState, self.sportstate_topic, self.sportstate_callback, 10)
        
        # Publisher
        self.lowcmd_puber = self.create_publisher(LowCmd, self.lowcmd_topic, 10)

        timer_period = 0.0374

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

        # self._joint_bias_orbit = np.array([
        #     -0.478,  0.088,  0.385, -0.732,   # hip  (FL, FR, RL, RR)
        #     0.277, -0.457, -0.240, -0.685,   # thigh (FL, FR, RL, RR)
        #     0.079,  0.606,  0.122,  0.301    # calf  (FL, FR, RL, RR)
        # ])
        
        # # manual hip bias
        # self._joint_bias_orbit = np.array([
        #     -0.1,  0,  0.05, -0.15,   # hip  (FL, FR, RL, RR)
        #     0, 0, 0, 0,   # thigh (FL, FR, RL, RR)
        #     0, 0,  0, 0    # calf  (FL, FR, RL, RR)
        # ])

        # manual all bias
        self._joint_bias_orbit = np.array([
            -0.1,  0,  0.05, -0.15,   # hip  (FL, FR, RL, RR)
            0, 0, 0, -0.1,   # thigh (FL, FR, RL, RR)
            0.02, 0.05,  0, 0    # calf  (FL, FR, RL, RR)
        ])
        
        self._action_scale = 0.25
        self._hip_scale_reduction = 1.0
        self._thigh_scale_reduction = 0.5
        self._Fthigh_scale_reduction = 0.5
        self._hip_thigh_scale_reduction = 0.5

    def lowstate_callback(self, data):
        if INFO_IMU:
            # Info IMU states
            self.imu = data.imu_state
            self.ang_vel_x = self.imu.gyroscope[0]
            self.ang_vel_y = self.imu.gyroscope[1]
            self.ang_vel_z = self.imu.gyroscope[2]
            self.ang_vel = np.array([self.ang_vel_x, self.ang_vel_y, self.ang_vel_z])

            self.q0 = self.imu.quaternion[0]
            self.q1 = self.imu.quaternion[1]
            self.q2 = self.imu.quaternion[2]
            self.q3 = self.imu.quaternion[3]
            imu_orientation = np.array([self.q0, self.q1, self.q2, self.q3])  # Example quaternion (identity quaternion)
            imu_orientation = imu_orientation.reshape(1, 4)
            projected_gravity = self.calculate_projected_gravity(imu_orientation)
            self.projected_gravity = projected_gravity.reshape(3,)

            self.ax = self.imu.accelerometer[0]
            self.ay = self.imu.accelerometer[1]
            self.az = self.imu.accelerometer[2]

            self.roll = self.imu.rpy[0]
            self.pitch = self.imu.rpy[1]
            self.yaw = self.imu.rpy[2]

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

            self.motor_received = True
          
    def sportstate_callback(self, data):
        if INFO_VEL:
            # Info motion states
            self.lin_vel_x = data.velocity[0]
            self.lin_vel_y = data.velocity[1]
            self.lin_vel_z = data.velocity[2]
            self.lin_vel = np.array([self.lin_vel_x, self.lin_vel_y, self.lin_vel_z])
            self.yaw = data.yaw_speed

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
        target_pos = self.orbit_stand_up_joint_pos + move #+ self._joint_bias_orbit
        print("target_pos ", target_pos)

        return target_pos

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

    def lowcmd_ts_publish(self):
        if not (self.standup_complete and self.imu_received and self.motor_received and self.lin_vel_received):
            # If data has not been received from both topics, do nothing
            print("[ERROR]: Data has not been received from all topics yet. Waiting for data...")
            return
        
        self.lowcmd_count += 1

        cmd_msg = LowCmd()

        #observation
        obs = self.integrate_subs()
            
        inputs = obs
        inputs = inputs.astype(np.float32)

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
            cmd_msg.motor_cmd[i].q = float(self.target_joints_ros2[i])
            cmd_msg.motor_cmd[i].kp = 20.0
            # cmd_msg.motor_cmd[i].kp = float(self.kp_values[i])
            cmd_msg.motor_cmd[i].dq = 0.0
            cmd_msg.motor_cmd[i].kd = 0.5
            # cmd_msg.motor_cmd[i].kd = float(self.kd_values[i])
            cmd_msg.motor_cmd[i].tau = 0.0

        self.lowcmd_puber.publish(cmd_msg)

        self.imu_received = False
        self.motor_received = False
        self.lin_vel_received = False
    
    def integrate_subs(self):
        # Create a simple observation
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
                # Total time for standing up or standing down is about 1.2s
                phase = np.tanh(runing_time / 80.0)
                for i in range(12):
                    cmd_msg.motor_cmd[i].q = phase * self.stand_up_joint_pos[i] + (
                        1 - phase) * self.stand_down_joint_pos[i]
                    cmd_msg.motor_cmd[i].kp = phase * 50.0 + (1 - phase) * 20.0
                    cmd_msg.motor_cmd[i].dq = 0.0
                    cmd_msg.motor_cmd[i].kd = phase * 3.5 + (1 - phase) * 0.5
                    cmd_msg.motor_cmd[i].tau = 0.0

                self.lowcmd_puber.publish(cmd_msg)  # Publish lowcmd message
                
            else:
                break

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

