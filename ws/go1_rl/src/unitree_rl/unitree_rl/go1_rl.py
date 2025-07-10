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

GRAVITY_VEC_W = np.array([0, 0, -1])  # Gravity vector in world frame


INFO_IMU = 1        # Set 1 to info IMU states
INFO_MOTOR = 1      # Set 1 to info motor states

MEAN_STD_CHECK = 0
Z_NORMALIZATION = 0

SENSOR = 0
OUTPUT = 0
MEAN_VISUALIZATION = 0

TEACHER_STUDENT = 1
GO1_MOTOR_MLP = 0
ESTIMATOR = 0
MULTIHISTORY = 0

KEY_BOARD = 1


import rclpy
from rclpy.node import Node


class RlSubPub(Node):
    def __init__(self):
        super().__init__("rl_main_node") #node name

        #load onnx model
        self.load_model()

        # Initialize velocity attributes
        self.lin_vel_x = 0.0
        self.lin_vel_y = 0.0
        self.lin_vel_z = 0.0
        self.ang_vel_x = 0.0
        self.ang_vel_y = 0.0
        self.ang_vel_z = 0.0
        self.joint_pos_ros2 = np.zeros(12)
        self.joint_pos_array = np.zeros(12)
        self.joint_vel_array = np.zeros(12)
        self.last_action = np.zeros(12)
        self.projected_gravity = np.zeros(3)
        self.height_scan = np.zeros(187)
        if KEY_BOARD:
            self.lin_x = 0.0
            self.lin_y = 0.0
            self.ang_z = 0.0
            self.velocity_commands = np.array([self.lin_x, self.lin_y, self.ang_z])
        else:
            self.velocity_commands = np.array([0.3, 0.0, 0.0])

        if TEACHER_STUDENT:
            #history
            self.num_history = 15
            self.base_lin_vel_history = np.zeros((1, self.num_history*3))
            self.base_ang_vel_history = np.zeros((1, self.num_history*3))
            self.command_history = np.zeros((1, self.num_history*3))
            self.action_history = np.zeros((1, self.num_history*12))
            self.projected_gravity_history = np.zeros((1, self.num_history*3))
            self.joint_pos_abs_history = np.zeros((1, self.num_history*12))
            self.joint_vel_abs_history = np.zeros((1, self.num_history*12))
            self.joint_pos_rel_history = np.zeros((1, self.num_history*12))
            self.joint_vel_rel_history = np.zeros((1, self.num_history*12))

        self.prev_time = None
        self.lowpass_ax = 0
        self.lowpass_ay = 0
        self.lowpass_az = 0
        self.ax = 0
        self.ay = 0
        self.az = 0
        self.highpass_ax = 0
        self.highpass_ay = 0
        self.highpass_az = 0
        self.old_ax = 0
        self.old_ay = 0
        self.old_az = 0
        self.lin_vel_x = 0
        self.lin_vel_y = 0
        self.lin_vel_z = 0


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
        self.dt = 0.002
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
        
        if GO1_MOTOR_MLP:
            self.input_idx = [0, 1, 2]
            history_length = max(self.input_idx) + 1
            self._joint_pos_error_history = np.zeros(
                1, history_length, 12
            )
            self._joint_vel_history = np.zeros(1, history_length, 12)
            self._joint_vel = np.zeros(1, 12)

            self._saturation_effort = 23.7
            self.velocity_limit = 30.0
            self._zeros_effort = np.zeros_like(self.computed_effort)
            self.effort_limit = 23.7

        if Z_NORMALIZATION:
            # Initialize the normalizer
            self.z_normalizer = ZNormalizer()

        if SENSOR:
            #Check Sensors
            self.list_lin_vel_x = []
            self.list_lin_vel_y = []
            self.list_lin_vel_z = []
            self.list_ang_vel_x = []
            self.list_ang_vel_y = []
            self.list_ang_vel_z = []
            self.list_joint_pos_0 = []
            self.list_joint_pos_1 = []
            self.list_joint_pos_2 = []
            self.list_joint_pos_3 = []
            self.list_joint_pos_4 = []
            self.list_joint_pos_5 = []
            self.list_joint_pos_6 = []
            self.list_joint_pos_7 = []
            self.list_joint_pos_8 = []
            self.list_joint_pos_9 = []
            self.list_joint_pos_10 = []
            self.list_joint_pos_11 = []
            self.list_joint_vel_0 = []
            self.list_joint_vel_1 = []
            self.list_joint_vel_2 = []
            self.list_joint_vel_3 = []
            self.list_joint_vel_4 = []
            self.list_joint_vel_5 = []
            self.list_joint_vel_6 = []
            self.list_joint_vel_7 = []
            self.list_joint_vel_8 = []
            self.list_joint_vel_9 = []
            self.list_joint_vel_10 = []
            self.list_joint_vel_11 = []

            #Check Output
            self.list_raw_action_0 = []
            self.list_raw_action_1 = []
            self.list_raw_action_2 = []
            self.list_raw_action_3 = []
            self.list_raw_action_4 = []
            self.list_raw_action_5 = []
            self.list_raw_action_6 = []
            self.list_raw_action_7 = []
            self.list_raw_action_8 = []
            self.list_raw_action_9 = []
            self.list_raw_action_10 = []
            self.list_raw_action_11 = []
            self.list_orbit_target_joint_0 = []
            self.list_orbit_target_joint_1 = []
            self.list_orbit_target_joint_2 = []
            self.list_orbit_target_joint_3 = []
            self.list_orbit_target_joint_4 = []
            self.list_orbit_target_joint_5 = []
            self.list_orbit_target_joint_6 = []
            self.list_orbit_target_joint_7 = []
            self.list_orbit_target_joint_8 = []
            self.list_orbit_target_joint_9 = []
            self.list_orbit_target_joint_10 = []
            self.list_orbit_target_joint_11 = []
            self.list_ros2_target_joint_0 = []
            self.list_ros2_target_joint_1 = []
            self.list_ros2_target_joint_2 = []
            self.list_ros2_target_joint_3 = []
            self.list_ros2_target_joint_4 = []
            self.list_ros2_target_joint_5 = []
            self.list_ros2_target_joint_6 = []
            self.list_ros2_target_joint_7 = []
            self.list_ros2_target_joint_8 = []
            self.list_ros2_target_joint_9 = []
            self.list_ros2_target_joint_10 = []
            self.list_ros2_target_joint_11 = []

        if MEAN_VISUALIZATION:
            # Initialize an empty list to hold the arrays
            self.obs_accumulated_arrays = [] #list type
            self.lin_vel_accumulated_arrays = []
            self.ang_vel_accumulated_arrays = []
            self.projected_gravity_accumulated_arrays = []
            self.velocity_commands_accumulated_arrays = []
            self.joint_pos_accumulated_arrays = []
            self.joint_vel_accumulated_arrays = []
            self.height_scan_accumulated_arrays = []
            self.action_accumulated_arrays = []

        # Initialize lowcmd
        self.init_cmd()

        # Prompt the user to enter velocity commands
        #input_str = input("Enter velocity commands separated by spaces (e.g., '0.9 -0.9 0.4'): ")
        # Convert the input string to a numpy array of floats
        #self.velocity_commands = np.array([float(x) for x in input_str.split()])

        # Start
        print("Press enter to start")
        input()
        #self.standup()

    def load_model(self):
        # load onnx model and start session
        if TEACHER_STUDENT:
            #--teacher-student
            if MULTIHISTORY:
                pass
            else:
                #--walked! self._action_scale = 0.35, cmd_msg.motor_cmd[i].kp = 30.0
                # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_student_rapid_teacher_DRWTW_command_adaptation(h15)_basevel_joint_rapid_pos_bestrew_push_heading_false_commandWTW_rapid_hidden_flat.onnx"
                # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/adaptation_student_rapid_teacher_DRWTW_command_adaptation(h15)_basevel_joint_rapid_pos_bestrew_push_heading_false_commandWTW_rapid_hidden_flat.onnx"
                #--walked only with left legs
                # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_push_heading_false_rapid_hidden_flat.onnx"
                # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/adaptation_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_push_heading_false_rapid_hidden_flat.onnx"
                # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fat0062505_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat.onnx"
                # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/adaptation_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fat0062505_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat.onnx"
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
                # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc0125004_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat_4.onnx"
                # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/adaptation_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc0125004_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat_4.onnx"
                #--
                # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc0125004_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat_5.onnx"
                # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/adaptation_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc0125004_push_heading_false_rapid_hidden_kl74_hip_reduction05_flat_5.onnx"
                #--
                # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_lab.onnx"
                # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/adaptation_lab.onnx"


                ###---IsaacLab---###

                #--Go1 motor MLP
                # policy_model_path = "/home/techshare/go1_ws/src/go1_rl_ws/unitree_rl/src/unitree_rl/files/policy_Go1MotorMLP_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc0125004_push_heading_false_rapid_hidden_adaptation48_kl74_hip_reduction05_flat.onnx"
                # adaptation_model_path = "/home/techshare/go1_ws/src/go1_rl_ws/unitree_rl/src/unitree_rl/files/adaptation_Go1MotorMLP_student_rapid_teacher_DRWTW_adaptation(h15)_rapid_same_frequency_rapid_pos_bestrew_fc0125004_push_heading_false_rapid_hidden_adaptation48_kl74_hip_reduction05_flat.onnx"
                #--
                # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/.onnx"
                # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/.onnx"
                policy_model_path = "/home/techshare/go1_ws/src/go1_rl_ws/unitree_rl/src/unitree_rl/files/koji/policy.onnx"
                adaptation_model_path = "/home/techshare/go1_ws/src/go1_rl_ws/unitree_rl/src/unitree_rl/files/koji/adaptation.onnx"
                #--
                # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/.onnx"
                # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/.onnx"
                #--
                # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/.onnx"
                # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/.onnx"
                #--
                # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/.onnx"
                # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/.onnx"
                #--
                # policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/.onnx"
                # adaptation_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/.onnx"
        elif ESTIMATOR:
            policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/.onnx"
            estimator_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/.onnx"
        else:
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_12000.onnx" #default settings
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_6500_specify_joint_order.onnx" #specify joint order afterwards
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_model_height_noise_0.5.onnx" #get back to default height noise afterwards
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_model_specify_initial_pos_vel.onnx" #specify initial pos and vel afterwards
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_model_non_projected_gravity.onnx" #get back to defalt projected gravity setting
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_model_action_scale_0.2.onnx" #get back to defau action scale
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_action_scale_0.2.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_normalized.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_start.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_reverse_hip.onnx" #non height and reserve hip afterwards
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_reverse_hip_even.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_reverse_hip_even_bh10_05_flat.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_reverse_hip_even_bh10_03_flat.onnx"
            ##policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_even_bh10_03_flat.onnx" #worked best so far in mujoco
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_even_bh10_05_flat.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_even_bh10_04_flat.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_even_bh10_04_flat_DR1.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_even_bh10_04_jpl3_06_flat_DR2.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_even_bh10_03_flat_DR3.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_even_bh10_03_uc1_calf_flat_DR2.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_rear_thigh_bh10_03_uc1_calf_flat.onnx" #worked best so far in mujoco
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_even_bh10_03_jd01_flat.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_even_rear_thigh_bh10_03_flat.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_even_bh10_034_flat.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_even_bh10_03_thigh_reduction05_flat.onnx" 
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_even_bh10_034_hip_reduction05_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_normalised_non_height_real_pos_bh10_03_flat.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_normalised_non_height_mujoco_pos_bh10_03_thigh_reduction05_flat.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitreemove = orbit_action * self._action_scale
            # t_rl/files/policy_non_height_even_bh10_03_thigh_reduction05_flat.onnx" #worked
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_normalised_non_height_non_projectedgravity_real_pos_bh10_03_flat_DR2.onnx" #DR2 is too much -> just stand up straigh without any movement -> conservative
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_even_bh10_03_thigh_reduction02_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_normalised_non_height_non_projectedgravity_real_pos_bh10_03_flat_DR4.onnx"
            #policy_model_path = "/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/files/policy_non_height_even_bh10_03_flat.onnx"
            #print("check if go1 stands up straight without any movement")
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_real_pos_bh10_03_flat_DR4.onnx" #conservative
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_real_pos_bh10_03_flat_DR4.onnx" #conservative
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_real_pos_rapid_bh03_flat.onnx" #not learnt
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_normalised_non_height_non_projectedgravity_real_pos_rapid_bh03_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_real_pos_bh10_03_flat.onnx"
            ##policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_real_pos_bh10_03_thigh_reduction05_flat.onnx" #back thigh is large
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_real_pos_bh10_03_hip_reduction05__flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_nomalised_non_height_non_projectedgravity_real_pos_bh10_03_thigh_reduction05_flat.onnx"

            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_real_pos_bh10_03_flat.onnx"  #basic #too big
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_nomalised_non_height_non_projectedgravity_real_pos_bh10_03_flat.onnx" #normalisation basic #shivering(too small) -> normalisation + thigh reduction
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_real_pos_bh10_03_jpl3_09_flat.onnx" #weird walk
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_real_pos_bh03_hip_reduction05_rapid.onnx" #back calf is large
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_real_pos_bh10_03_hip_reduction05_flat.onnx" #only hip moved, large
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_real_pos_bh10_03_jd005_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_real_pos_bh10_03_jd001_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_rapid_pos_bh10_034_hip_reduction05_restitution_range_flat.onnx" #no movement and start 暴れる -> 034 or hip reduction or domain randomaization?
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_rapid_uc1_calf_mass_friction_lin_ang_heading_false_flat.onnx" #no movement and jump forward
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_rapid_bh10_03_uc1_calf_mass_friction_lin_ang_heading_false_flat.onnx" #no movement and jump forward
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_rapid_bh10_03_uc1_calf_mass_friction_lin_ang_heading_false_z03_flat.onnx" #no movement and jump forward
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_rapid_pos_bh10_03_uc1_calf_flat.onnx" #walk a bit and 暴れる when it falls down -> sensitive because of lack of domain randomization
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_rapid_pos_bh10_03_uc1_calf_non_reduction_flat.onnx"
            ##policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_rapid_pos_reward_bh03_mass_friction_lin_ang_heading_false_z03_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_non_height_non_projectedgravity_rapid_pos_scale_mass_friction_lin_ang_heading_false_z03_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_friction_restitution_rapid_pos_scale_mass_friction_restitution_heading_false_z03_flat.onnx" #no movement -> big thigh
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_nomalised_critic_mass_friction_restitution_rapid_pos_scale_mass_friction_restitution_heading_false_z03_flat.onnx" -> good but small movement
            #------policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_rapid_pos_scale_mass_heading_false_z03_flat.onnx" #walked!! hip reduction 0.5, action scale 0.1, kp 35~. But almost walking with rear legs -> even initial position
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_normalised_critic_mass_rapid_pos_scale_mass_heading_false_z03_no_reduction_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_normalised_critic_mass_rapid_pos_scale_bh30_02_mass_heading_false_z02_no_reduction_flat.onnx" #just shivering, almost no movement
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_rapid_pos_scale_bh30_02_mass_heading_false_z02_no_reduction_flat.onnx" #walked with spider position. And rear is big -> 0.34 or even initial position
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_rapid_pos_scale_bh30_034_mass_heading_false_z034_hip_reduction05_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_rapid_pos_thigheven0.8_scale_bh30_03_mass_heading_false_z03_hip_reduction05_flat.onnx" #frist movement and huge and fall down -> reward for smoothness
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass05_rapid_pos_thigheven0.8_scale_bh30_03_mass05_heading_false_z03_hip_reduction05_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass05_rapid_pos_thigheven0.8_scale_bh30_03_mass05_heading_false_z03_Fthigh_reduction05_flat.onnx" #walked like a drunk -> DR in the friction. check the joint position.
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass05_rapid_pos_thigheven0.8_scale_bh30_03_mass05_heading_false_z03_no_reduction_N1_flat.onnx" #shit
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass05_rapid_pos_thigheven0.8_scale_bh30_034_mass05_heading_false_z034_no_reduction_flat.onnx" #tries to walk but sliperly -> 0.3 would be better
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass05_rapid_pos_scale_Kp30_bh30_03_mass05_heading_false_z03_no_reduction_flat.onnx" #go around in circle
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass05_friction_restitution_rapid_pos_scale_bh30_03_mass05_friction_restitution_heading_false_z03_no_reduction_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_rapid_pos_scale_fat05_mass_heading_false_z03_no_reduction_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_rapid_pos_scale_fat1_mass_heading_false_z03_no_reduction_flat.onnx" #awkward but good way to walk, walking with front legs
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_rapid_pos_scale_fat1_ar01_mass_heading_false_z03_no_reduction_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_rapid_pos_scale_fat1_mass_heading_false_z03_hip_reduction05_flat.onnx" #still only rear motion is huge
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_low_pos_fat107_mass_heading_false_z03_hip_reduction05_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_low_pos_Ffat107_mass_heading_false_z03_hip_reduction05_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_low_pos2_fat107_mass_heading_false_z03_hip_reduction05_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_low_pos2_fat_ol105_mass_heading_false_z03_lin_range06_hip_reduction05_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_go1_actuator_rapid_pos_go1reward_mass_non_reduction_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_go1_actuator_rapid_pos_go1reward_mass_height_hip_reduction_rough.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_go1_actuator_rapid_pos_go1reward_mass_height_non_reduction_lr4_rough.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_go1_actuator_rapid_pos_go1reward_mass_height_non_reduction_lr4_kl63_rough.onnx"
            #1.
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_rapid_pos_bh10_03_mass_non_reduction_lr4_kl63_flat.onnx" #fall forward. thigh is a bit back and can not keep balance
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_rapid_pos_bh10_03_mass_non_reduction_lr4_kl63_flat_2.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_rapid_pos_bh10_03_mass_projected_gravity_non_reduction_lr4_kl63_flat.onnx"
            #3.
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_rapid_pos_bh10_03_fat103_mass_non_reduction_lr4_kl63_flat.onnx"
            #1.
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_rapid_pos_bh10_03_jpl3_mass_non_reduction_lr4_kl63_flat.onnx"
            #From the best
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass5_rapid_pos_scale_fat105_mass5_range06_flat.onnx"
            #RL for Blind Stair Climbing
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_RLBSC_rapid_pos_scale_fat105_mass5_range06_flat.onnx" #stand straigh with momentum and fall over -> too much mass?
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_RLBSC_rapid_pos_scale_fat105_mass5_s4d3friction_range06_flat.onnx" #stand straigh with momentum and fall over -> I'm sure too much mass
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_RLBSC_critic_height_rapid_pos_bestrew_dv1e5_mass_s8d6friction_range06_rough.onnx" #raise one leg
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_RLBSC_no_footsensor_rapid_pos_bestrew_mass_s8d6friction_range06_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_rapid_pos_bestrew_mass_heading_false_flat.onnx" #good, action_scale 1.5 and kp 35 but sensitive
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_projected_gravity_critic_mass_rapid_pos_bestrew_mass_heading_false_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_DRWTW_rapid_pos_bestrew_mass_DRWTW_push_heading_false_flat.onnx" #rarely move because of domain randomaization or "its" overfitting. -> use previous policy
            policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_DRWTW_rapid_pos_bestrew_mass_DRWTW_push_heading_false_flat_2.onnx" #rarely move -> normalisation?
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_DRWTW_rapid_pos_bestrew_fatd05_mass_DRWTW_push_heading_false_flat.onnx" #simply not walking but trying to walk symmetrically
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_rapid_pos_bestrew_fatd05_mass_push_heading_false_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_rapid_pos_bestrew_xy15z075_mass_push_heading_false_flat.onnx"
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_rapid_pos_bestrew_fc0125_mass_push_heading_false_flat.onnx" #trying to raise its feet but the feet height seems not enough at least to real go1
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_rapid_pos_bestrew_fc025_005_mass_push_heading_false_flat.onnx" #raising feet too much
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/policy_critic_mass_sensor_rapid_pos_bestrew_fc025_005_mass_push_heading_false_flat.onnx" #raising feet too much -> weight 0.125 is enough
            #policy_model_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/"

        if GO1_MOTOR_MLP:
            go1_motor_mlp_path = "/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/files/.onnx"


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

        if GO1_MOTOR_MLP:
            #--policy
            go1_motor_model = onnx.load(go1_motor_mlp_path)
            onnx.checker.check_model(go1_motor_model)
            print(onnx.helper.printable_graph(go1_motor_model.graph))
            self.go1_motor_sess = onnxruntime.InferenceSession(go1_motor_model.SerializeToString())

            #--policy
            print("----Go1 Motor Model----")
            # input data
            self.go1_motor_input_name = self.go1_motor_sess.get_inputs()[0].name
            print("Input name  :", self.go1_motor_input_name)
            go1_motor_input_shape = self.go1_motor_sess.get_inputs()[0].shape
            print("Input shape :", go1_motor_input_shape)
            go1_motor_input_type = self.go1_motor_sess.get_inputs()[0].type
            print("Input type  :", go1_motor_input_type) #tensor(float)
            # output data
            self.go1_motor_output_name = self.go1_motor_sess.get_outputs()[0].name
            print("Output name  :", self.go1_motor_output_name)  #actions
            go1_motor_output_shape = self.go1_motor_sess.get_outputs()[0].shape
            print("Output shape :", go1_motor_output_shape) #[1, 12]
            go1_motor_output_type = self.go1_motor_sess.get_outputs()[0].type
            print("Output type  :", go1_motor_output_type) #tensor(float)

            breakpoint()


    def ros2_set(self):
        #ROS2 settings
        self.lowstate_topic = "low_state"
        self.lowcmd_topic = "low_cmd"
        if KEY_BOARD:
            self.cmd_topic = "cmd_vel"

        # Subscriber
        self.lowstate_suber = self.create_subscription(LowState, self.lowstate_topic, self.lowstate_callback, 10)
        if KEY_BOARD:
            self.keyboard_suber = self.create_subscription(Twist, self.cmd_topic, self.keyboard_callback, 10)
        
        # Publisher
        self.lowcmd_puber = self.create_publisher(LowCmd, self.lowcmd_topic, 10)

        if MULTIHISTORY:
            # Publisher
            self.obs_wp_topic = "obs_wp"
            self.obs_wp_puber = self.create_publisher(Float32MultiArray, self.obs_wp_topic, 10)
            self.cmd_his_wp_topic = "cmd_his_wp"
            self.cmd_his_wp_puber = self.create_publisher(Float32MultiArray, self.cmd_his_wp_topic, 10)
            self.action_his_wp_topic = "action_his_wp"
            self.action_his_wp_puber = self.create_publisher(Float32MultiArray, self.action_his_wp_topic, 10)

            obs_cmd_action_his_wp_timer_period = 0.01
            self.obs_cmd_action_his_wp_timer = self.create_timer(obs_cmd_action_his_wp_timer_period, self.obs_cmd_action_his_wp_publish)

            # Subscriber
            self.lowstate_wp_topic = "low_state_wp" 
            self.lowstate_wp_puber = self.create_subscription(LowState, self.lowstate_wp_topic, self.lowstate_wp_callback, 10)

        #----3rd----
        #timer_period = 0.001 #callback to execute every 0.001 seconds (1000 Hz)
        #works with policy_non_height_even_bh10_03_flat.onnx
        #timer_period = 0.005 #callback to execute every 0.005 seconds (200 Hz) 
        main_timer_period = 0.01 #callback to execute every 0.01 seconds (100 Hz) #mininum frequency
        #main_timer_period = 0.02 #callback to execute every 0.02 seconds (50 Hz)
        

        if TEACHER_STUDENT:
            if GO1_MOTOR_MLP:
                self.main_timer = self.create_timer(main_timer_period, self.lowcmd_ts_go1_motor_mlp_publish)
            else:
                self.main_timer = self.create_timer(main_timer_period, self.lowcmd_ts_publish)
                
        elif ESTIMATOR:
            self.main_timer = self.create_timer(main_timer_period, self.lowcmd_estimator_publish)
        else:
            # symmetiric and asymmetric actor-critic PPO
            self.main_timer = self.create_timer(main_timer_period, self.lowcmd_publish)
        # Initially stop the second timer
        self.main_timer.cancel()

        #----2nd----
        standup_timer_period = 0.005
        self.standup_timer = self.create_timer(standup_timer_period, self.standup)
        self.standup_timer.cancel()
        self.standup_completed = False

        #----1st----
        init_timer_period = 0.005
        self.init_timer = self.create_timer(init_timer_period, self.init_cmd)
        self.init_completed = False
        self.init_count = 0


    def set_params(self):
        self.mean_std_interval = 10000
        self.visualization_interval = 1000
        self.sensor_interval = 120
        self.output_interval = 40
        self.lowcmd_count = 0
        self.history_count = 0
        self.baselin_count = 0
        #                                      #hip thigh calf
        # self.stand_up_joint_pos = np.array([-0.27, 0.8, -1.6,  #FR
        #                                     -0.27, 0.8, -1.6,  #FL
        #                                     -0.27, 0.8, -1.6,  #RR
        #                                     -0.27, 0.8, -1.6]) #RL
        

        #ros2                                  hip        thigh       calf
        # self.stand_up_joint_pos = np.array([0.00571868, 0.608813,  -1.21763,                #FR
        #                                     -0.00571868, 0.608813,  -1.21763,               #FL
        #                                      0.00571868, rear_thigh, -1.21763,  #0.608813     #RR
        #                                     -0.00571868, rear_thigh,  -1.21763],dtype=float)  #RL
        
        #0.708813 woked with policy_non_height_rear_thigh_bh10_03_uc1_calf_flat.onnx
        
        # self.stand_up_joint_pos_hip_reverse = np.array([-0.00571868, 0.608813,  -1.21763,                #FR
        #                                                 0.00571868, 0.608813,  -1.21763,                 #FL
        #                                                -0.00571868, 0.608813, -1.21763,    #-1.11763      #RR
        #                                                 0.00571868, 0.608813,  -1.21763],dtype=float)    #RL
        #orbit
        self.orbit_stand_up_joint_pos = self.ros2_to_orbit(self.stand_up_joint_pos)
        #print("self.orbit_stand_up_joint_pos ", self.orbit_stand_up_joint_pos)
        # self.up_offset = np.array([-0.00571868, 0.00571868, -0.00571868, 0.00571868,          
        #                            0.608813,   0.608813,    0.608813,   0.608813,                
        #                            -1.21763,   -1.21763,    -1.01763,   -1.01763], dtype=float)


        #                                               FL           FR           RL          RR
        # self.orbit_stand_up_joint_pos = np.array([-0.00571868, 0.00571868, -0.00571868, 0.00571868,               hip
        #                                             0.608813,   0.608813,    0.608813,   0.608813,                thigh
        #                                             -1.21763,   -1.21763,    -1.01763,   -1.01763], dtype=float)  calf
        # # #                                             FL           FR           RL          RR
        # self.orbit_stand_up_joint_pos = np.array([-0.00571868, 0.00571868, -0.00571868, 0.00571868, 
        #                                             0.608813,   0.608813,    0.608813,   0.608813, 
        #                                             -1.21763,   -1.21763,    -1.21763,   -1.21763], dtype=float)
        #breakpoint()
        
        self._action_scale = 0.3
        self._hip_scale_reduction = 0.5
        self._thigh_scale_reduction = 0.5
        self._Fthigh_scale_reduction = 0.5
        self._hip_thigh_scale_reduction = 0.5
        #self._scale = 0.8 #worked with policy_non_height_even_bh10_03_flat.onnx
        #self._scale = 0.6 #worked with policy_non_height_rear_thigh_bh10_03_uc1_calf_flat.onnx
        #self._scale = 0.8

    def obs_cmd_action_his_wp_publish(self):
        if not self.standup_completed:
            # Standup not completed, do not proceed
            return
        
        self.lowcmd_count += 1

        # observation
        obs = self.obs
        # Create the Float32MultiArray message
        obs_msg = Float32MultiArray()
        # Populate the message with the numpy array
        obs_msg.data = obs
        # Publish the message
        self.obs_wp_puber.publish(obs_msg)

        # cmd history
        cmd_his = self.cmd_history 
        # Create the Float32MultiArray message
        cmd_his_msg = Float32MultiArray()
        # Populate the message with the numpy array
        cmd_his_msg.data = cmd_his
        # Publish the message
        self.cmd_his_wp_puber.publish(cmd_his_msg)

        # action history
        action_his = self.action_history
        # Create the Float32MultiArray message
        action_his_msg = Float32MultiArray()
        # Populate the message with the numpy array
        action_his_msg.data = action_his
        # Publish the message
        self.action_his_wp_puber.publish(action_his_msg)

    def lowstate_wp_callback(self, data):
        self.obs = data

    def keyboard_callback(self, data):
        lin_x = data.linear.x
        lin_y = data.linear.y
        ang_z = data.angular.z
        if lin_x == 0.5:
            lin_x = 0.4
        if lin_y == 0.5:
            lin_y = 0.4
        self.lin_x = lin_x
        self.lin_y = lin_y
        self.ang_z = ang_z

    def lowstate_callback(self, data):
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
            if MULTIHISTORY:
                pass
            else:
                self.projected_gravity_history = np.concatenate((self.projected_gravity_history[:, 3:], self.projected_gravity.reshape((-1, 3))), axis=-1)
            #self.get_logger().info(f"projected_gravity: {self.projected_gravity}")
            #self.get_logger().info(f"projected_gravity_history: {self.multi_history.projected_gravity_history}")
            #self.get_logger().info(f"projected_gravity_history: {self.multi_history.test}")
            #self.get_logger().info(f"q0: {self.q0}; q1: {self.q1}; q2: {self.q2}; q3: {self.q3}")

            self.ax = self.imu.accelerometer[0]
            self.ay = self.imu.accelerometer[1]
            self.az = self.imu.accelerometer[2]
            #self.get_logger().info(f"ax: {self.ax}; ay: {self.ay}; az: {self.az}")
            self.process_imu_data()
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
            self.joint_pos_ros2 = np.array(joint_pos_list)
            #ros2 (joint_pos_list, joint_vel_list) -> orbit (joint_pos_list_orbit, joint_vel_list_orbit)      
            joint_pos_list_orbit = self.ros2_to_orbit(joint_pos_list)
            joint_vel_list_orbit = self.ros2_to_orbit(joint_vel_list)
            # Convert the lists into numpy arrays
            self.joint_pos_array = np.array(joint_pos_list_orbit)
            self.joint_vel_array = np.array(joint_vel_list_orbit)
            # self.get_logger().info(f"joint_pos : {self.joint_pos_array}")
            # self.get_logger().info(f"joint_vel : {self.joint_vel_array}")
            #breakpoint()

            if MULTIHISTORY:
                pass
            else:
                #absolute joint pos and vel
                self.joint_pos_abs_history = np.concatenate((self.joint_pos_abs_history[:, 12:], self.joint_pos_array.reshape((-1, 12))), axis=-1)
                self.joint_vel_abs_history = np.concatenate((self.joint_vel_abs_history[:, 12:], self.joint_vel_array.reshape((-1, 12))), axis=-1)
        
            # #relative joint pos and vel
            # joint_pos_rel = self.joint_pos_array - self.orbit_stand_up_joint_pos
            # joint_vel_rel = self.joint_vel_array
            # self.joint_pos_rel_history = np.concatenate((self.joint_pos_rel_history[:, 12:], joint_pos_rel.reshape((-1, 12))), axis=-1)
            # self.joint_vel_rel_history = np.concatenate((self.joint_vel_rel_history[:, 12:], joint_vel_rel.reshape((-1, 12))), axis=-1)
            
    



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

    def process_imu_data(self, filter_coefficient=0.7):
        current_time = time.time()
        if self.prev_time is None:
            self.prev_time = current_time
            return 0.0, 0.0, 0.0  # Return zero velocities for the first call
        # Calculate time span since last measurement
        time_span = current_time - self.prev_time
        self.prev_time = current_time

        # Low-pass filter
        self.lowpass_ax = self.lowpass_ax * filter_coefficient + self.ax * (1 - filter_coefficient)
        self.lowpass_ay = self.lowpass_ay * filter_coefficient + self.ay * (1 - filter_coefficient)
        self.lowpass_az = self.lowpass_az * filter_coefficient + self.az * (1 - filter_coefficient)

        # High-pass filter
        self.highpass_ax = self.ax - self.lowpass_ax
        self.highpass_ay = self.ay - self.lowpass_ay
        self.highpass_az = self.az - self.lowpass_az
        # self.highpass_ax = self.ax + self.lowpass_ax
        # self.highpass_ay = self.ay + self.lowpass_ay
        # self.highpass_az = self.az + self.lowpass_az

        # Calculate speed (trapezoidal integration of acceleration)
        self.lin_vel_x = ((self.highpass_ax + self.old_ax) * time_span) / 2
        self.old_ax = self.highpass_ax
        self.lin_vel_y = ((self.highpass_ay + self.old_ay) * time_span) / 2
        self.old_ay = self.highpass_ay
        self.lin_vel_z = ((self.highpass_az + self.old_az) * time_span) / 2
        self.old_az = self.highpass_az

        base_lin_vel = np.array([self.lin_vel_x, self.lin_vel_y, self.lin_vel_z])
        base_ang_vel = np.array([self.ang_vel_x, self.ang_vel_y, self.ang_vel_z])
        self.base_lin_vel_history = np.concatenate((self.base_lin_vel_history[:, 3:], base_lin_vel.reshape((-1, 3))), axis=-1)
        self.base_ang_vel_history = np.concatenate((self.base_ang_vel_history[:, 3:], base_ang_vel.reshape((-1, 3))), axis=-1)
        # print("self.base_lin_vel_history ", self.base_lin_vel_history)
        # print("self.base_ang_vel_history ", self.base_ang_vel_history)
        #self.baselin_count += 1
        #print("self.baselin_count ", self.baselin_count)

    def check_sensors(self):
        if Z_NORMALIZATION:
            lin_vel_file_path = f"/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/data/check_sensor_normalised/lin_vel_{self.lowcmd_count}_normalised.png"
            ang_vel_file_path = f"/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/data/check_sensor_normalised/ang_vel_{self.lowcmd_count}_normalised.png"
            joint_pos_file_path = f"/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/data/check_sensor_normalised/joint_pos_{self.lowcmd_count}_normalised.png"
            joint_vel_file_path = f"/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/data/check_sensor_normalised/joint_vel_{self.lowcmd_count}_normalised.png"
        else:
            lin_vel_file_path = f"/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/data/check_sensor/lin_vel_{self.lowcmd_count}.png"
            ang_vel_file_path = f"/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/data/check_sensor/ang_vel_{self.lowcmd_count}.png"
            joint_pos_file_path = f"/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/data/check_sensor/joint_pos_{self.lowcmd_count}.png"
            joint_vel_file_path = f"/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/data/check_sensor/joint_vel_{self.lowcmd_count}.png"


        # Create a figure with two subplots (1 row, 3 columns)
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 15))
        # Plot the graph
        ax1.plot(self.list_lin_vel_x)  # Provide custom x-values
        ax1.set_title('lin_vel_x')
        ax1.set_xlabel('Step')
        ax1.set_ylabel('lin_vel_x')

        # Plot the graph
        ax2.plot(self.list_lin_vel_y)
        ax2.set_title('lin_vel_y')
        ax2.set_xlabel('Step')
        ax2.set_ylabel('lin_vel_y')

        # Plot the graph
        ax3.plot(self.list_lin_vel_z)
        ax3.set_title('lin_vel_z')
        ax3.set_xlabel('Step')
        ax3.set_ylabel('lin_vel_z')
        
        # Adjust layout to prevent overlap
        plt.tight_layout()
        # Construct the file path using an f-string with the variable
        #lin_vel_file_path = f'/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/data/policy_model_specify_initial_pos_vel/lin_vel_{self.lowcmd_count}.png'
        # Save the combined figure to a file
        plt.savefig(lin_vel_file_path)
        # Clear the figure to free up memory
        plt.clf()

        # Create a figure with two subplots (1 row, 3 columns)
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 15))
        # Plot the graph
        ax1.plot(self.list_ang_vel_x)  # Provide custom x-values
        ax1.set_title('ang_vel_x')
        ax1.set_xlabel('Step')
        ax1.set_ylabel('ang_vel_x')

        # Plot the graph
        ax2.plot(self.list_ang_vel_y)
        ax2.set_title('ang_vel_y')
        ax2.set_xlabel('Step')
        ax2.set_ylabel('ang_vel_y')

        # Plot the graph
        ax3.plot(self.list_ang_vel_z)
        ax3.set_title('ang_vel_z')
        ax3.set_xlabel('Step')
        ax3.set_ylabel('ang_vel_z')
        
        # Adjust layout to prevent overlap
        plt.tight_layout()
        # Construct the file path using an f-string with the variable
        #ang_vel_file_path = f'/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/data/policy_model_specify_initial_pos_vel/ang_vel_{self.lowcmd_count}.png'
        # Save the combined figure to a file
        plt.savefig(ang_vel_file_path)
        # Clear the figure to free up memory
        plt.clf()


        # Create a figure with 4 rows and 3 columns
        fig, axs = plt.subplots(4, 3, figsize=(15, 15))
        # Flatten the 2D array of axes for easy iteration
        axs = axs.flatten()

        # Plot the graph
        axs[0].plot(self.list_joint_pos_0)  # Provide custom x-values
        axs[0].set_title('Joint Position 0')
        axs[0].set_xlabel('Time Step')
        axs[0].set_ylabel('Position')
        # Plot the graph
        axs[1].plot(self.list_joint_pos_1)  # Provide custom x-values
        axs[1].set_title('Joint Position 1')
        axs[1].set_xlabel('Time Step')
        axs[1].set_ylabel('Position')
        # Plot the graph
        axs[2].plot(self.list_joint_pos_2)  # Provide custom x-values
        axs[2].set_title('Joint Position 2')
        axs[2].set_xlabel('Time Step')
        axs[2].set_ylabel('Position')
        # Plot the graph
        axs[3].plot(self.list_joint_pos_3)  # Provide custom x-values
        axs[3].set_title('Joint Position 3')
        axs[3].set_xlabel('Time Step')
        axs[3].set_ylabel('Position')
        # Plot the graph
        axs[4].plot(self.list_joint_pos_4)  # Provide custom x-values
        axs[4].set_title('Joint Position 4')
        axs[4].set_xlabel('Time Step')
        axs[4].set_ylabel('Position')
        # Plot the graph
        axs[5].plot(self.list_joint_pos_5)  # Provide custom x-values
        axs[5].set_title('Joint Position 5')
        axs[5].set_xlabel('Time Step')
        axs[5].set_ylabel('Position')
        # Plot the graph
        axs[6].plot(self.list_joint_pos_6)  # Provide custom x-values
        axs[6].set_title('Joint Position 6')
        axs[6].set_xlabel('Time Step')
        axs[6].set_ylabel('Position')
        # Plot the graph
        axs[7].plot(self.list_joint_pos_7)  # Provide custom x-values
        axs[7].set_title('Joint Position 7')
        axs[7].set_xlabel('Time Step')
        axs[7].set_ylabel('Position')
        # Plot the graph
        axs[8].plot(self.list_joint_pos_8)  # Provide custom x-values
        axs[8].set_title('Joint Position 8')
        axs[8].set_xlabel('Time Step')
        axs[8].set_ylabel('Position')
        # Plot the graph
        axs[9].plot(self.list_joint_pos_9)  # Provide custom x-values
        axs[9].set_title('Joint Position 9')
        axs[9].set_xlabel('Time Step')
        axs[9].set_ylabel('Position')
        # Plot the graph
        axs[10].plot(self.list_joint_pos_10)  # Provide custom x-values
        axs[10].set_title('Joint Position 10')
        axs[10].set_xlabel('Time Step')
        axs[10].set_ylabel('Position')
        # Plot the graph
        axs[11].plot(self.list_joint_pos_11)  # Provide custom x-values
        axs[11].set_title('Joint Position 11')
        axs[11].set_xlabel('Time Step')
        axs[11].set_ylabel('Position')

        # Adjust layout to prevent overlap
        plt.tight_layout()
        # Save the combined figure to a file
        plt.savefig(joint_pos_file_path)
        # Clear the figure to free up memory
        plt.clf()


        # Create a figure with 4 rows and 3 columns
        fig, axs = plt.subplots(4, 3, figsize=(15, 15))
        # Flatten the 2D array of axes for easy iteration
        axs = axs.flatten()

        # Plot the graph
        axs[0].plot(self.list_joint_vel_0)  # Provide custom x-values
        axs[0].set_title('Joint Velocity 0')
        axs[0].set_xlabel('Time Step')
        axs[0].set_ylabel('Velocity')
        # Plot the graph
        axs[1].plot(self.list_joint_vel_1)  # Provide custom x-values
        axs[1].set_title('Joint Velocity 1')
        axs[1].set_xlabel('Time Step')
        axs[1].set_ylabel('Velocity')
        # Plot the graph
        axs[2].plot(self.list_joint_vel_2)  # Provide custom x-values
        axs[2].set_title('Joint Velocity 2')
        axs[2].set_xlabel('Time Step')
        axs[2].set_ylabel('Velocity')
        # Plot the graph
        axs[3].plot(self.list_joint_vel_3)  # Provide custom x-values
        axs[3].set_title('Joint Velocity 3')
        axs[3].set_xlabel('Time Step')
        axs[3].set_ylabel('Velocity')
        # Plot the graph
        axs[4].plot(self.list_joint_vel_4)  # Provide custom x-values
        axs[4].set_title('Joint Velocity 4')
        axs[4].set_xlabel('Time Step')
        axs[4].set_ylabel('Velocity')
        # Plot the graph
        axs[5].plot(self.list_joint_vel_5)  # Provide custom x-values
        axs[5].set_title('Joint Velocity 5')
        axs[5].set_xlabel('Time Step')
        axs[5].set_ylabel('Velocity')
        # Plot the graph
        axs[6].plot(self.list_joint_vel_6)  # Provide custom x-values
        axs[6].set_title('Joint Velocity 6')
        axs[6].set_xlabel('Time Step')
        axs[6].set_ylabel('Velocity')
        # Plot the graph
        axs[7].plot(self.list_joint_vel_7)  # Provide custom x-values
        axs[7].set_title('Joint Velocity 7')
        axs[7].set_xlabel('Time Step')
        axs[7].set_ylabel('Velocity')
        # Plot the graph
        axs[8].plot(self.list_joint_vel_8)  # Provide custom x-values
        axs[8].set_title('Joint Velocity 8')
        axs[8].set_xlabel('Time Step')
        axs[8].set_ylabel('Velocity')
        # Plot the graph
        axs[9].plot(self.list_joint_vel_9)  # Provide custom x-values
        axs[9].set_title('Joint Velocity 9')
        axs[9].set_xlabel('Time Step')
        axs[9].set_ylabel('Velocity')
        # Plot the graph
        axs[10].plot(self.list_joint_vel_10)  # Provide custom x-values
        axs[10].set_title('Joint Velocity 10')
        axs[10].set_xlabel('Time Step')
        axs[10].set_ylabel('Velocity')
        # Plot the graph
        axs[11].plot(self.list_joint_vel_11)  # Provide custom x-values
        axs[11].set_title('Joint Velocity 11')
        axs[11].set_xlabel('Time Step')
        axs[11].set_ylabel('Velocity')

        # Adjust layout to prevent overlap
        plt.tight_layout()
        # Save the combined figure to a file
        plt.savefig(joint_vel_file_path)
        # Clear the figure to free up memory
        plt.clf()

    def check_output(self):
        if Z_NORMALIZATION:
            raw_action_file_path = f"/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/data/check_output_normalised/raw_action_{self.lowcmd_count}_normalised.png"
            orbit_target_joint_file_path = f"/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/data/check_output_normalised/orbit_target_joint_{self.lowcmd_count}_normalised.png"
            ros2_target_joint_file_path = f"/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/data/check_output_normalised/ros2_target_joint_{self.lowcmd_count}_normalised.png"
        else:
            raw_action_file_path = f"/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/data/check_output/raw_action_{self.lowcmd_count}.png"
            orbit_target_joint_file_path = f"/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/data/check_output/orbit_target_joint_{self.lowcmd_count}.png"
            ros2_target_joint_file_path = f"/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/data/check_output/ros2_target_joint_{self.lowcmd_count}.png"

        # Create a figure with 4 rows and 3 columns
        fig, axs = plt.subplots(4, 3, figsize=(15, 15))
        # Flatten the 2D array of axes for easy iteration
        axs = axs.flatten()
        # Plot the graph
        axs[0].plot(self.list_raw_action_0)  # Provide custom x-values
        axs[0].set_title('Raw Action 0')
        axs[0].set_xlabel('Time Step')
        axs[0].set_ylabel('Position')
        # Plot the graph
        axs[1].plot(self.list_raw_action_1)  # Provide custom x-values
        axs[1].set_title('Raw Action 1')
        axs[1].set_xlabel('Time Step')
        axs[1].set_ylabel('Position')
        # Plot the graph
        axs[2].plot(self.list_raw_action_2)  # Provide custom x-values
        axs[2].set_title('Raw Action 2')
        axs[2].set_xlabel('Time Step')
        axs[2].set_ylabel('Position')
        # Plot the graph
        axs[3].plot(self.list_raw_action_3)  # Provide custom x-values
        axs[3].set_title('Raw Action 3')
        axs[3].set_xlabel('Time Step')
        axs[3].set_ylabel('Position')
        # Plot the graph
        axs[4].plot(self.list_raw_action_4)  # Provide custom x-values
        axs[4].set_title('Raw Action 4')
        axs[4].set_xlabel('Time Step')
        axs[4].set_ylabel('Position')
        # Plot the graph
        axs[5].plot(self.list_raw_action_5)  # Provide custom x-values
        axs[5].set_title('Raw Action 5')
        axs[5].set_xlabel('Time Step')
        axs[5].set_ylabel('Position')
        # Plot the graph
        axs[6].plot(self.list_raw_action_6)  # Provide custom x-values
        axs[6].set_title('Raw Action 6')
        axs[6].set_xlabel('Time Step')
        axs[6].set_ylabel('Position')
        # Plot the graph
        axs[7].plot(self.list_raw_action_7)  # Provide custom x-values
        axs[7].set_title('Raw Action 7')
        axs[7].set_xlabel('Time Step')
        axs[7].set_ylabel('Position')
        # Plot the graph
        axs[8].plot(self.list_raw_action_8)  # Provide custom x-values
        axs[8].set_title('Raw Action 8')
        axs[8].set_xlabel('Time Step')
        axs[8].set_ylabel('Position')
        # Plot the graph
        axs[9].plot(self.list_raw_action_9)  # Provide custom x-values
        axs[9].set_title('Raw Action 9')
        axs[9].set_xlabel('Time Step')
        axs[9].set_ylabel('Position')
        # Plot the graph
        axs[10].plot(self.list_raw_action_10)  # Provide custom x-values
        axs[10].set_title('Raw Action 10')
        axs[10].set_xlabel('Time Step')
        axs[10].set_ylabel('Position')
        # Plot the graph
        axs[11].plot(self.list_raw_action_11)  # Provide custom x-values
        axs[11].set_title('Raw Action 11')
        axs[11].set_xlabel('Time Step')
        axs[11].set_ylabel('Position')
        # Adjust layout to prevent overlap
        plt.tight_layout()
        # Save the combined figure to a file
        plt.savefig(raw_action_file_path)
        # Clear the figure to free up memory
        plt.clf()


        # Create a figure with 4 rows and 3 columns
        fig, axs = plt.subplots(4, 3, figsize=(15, 15))
        # Flatten the 2D array of axes for easy iteration
        axs = axs.flatten()
        # Plot the graph
        axs[0].plot(self.list_orbit_target_joint_0)  # Provide custom x-values
        axs[0].set_title('Joint Position 0')
        axs[0].set_xlabel('Time Step')
        axs[0].set_ylabel('Position')
        # Plot the graph
        axs[1].plot(self.list_orbit_target_joint_1)  # Provide custom x-values
        axs[1].set_title('Joint Position 1')
        axs[1].set_xlabel('Time Step')
        axs[1].set_ylabel('Position')
        # Plot the graph
        axs[2].plot(self.list_orbit_target_joint_2)  # Provide custom x-values
        axs[2].set_title('Joint Position 2')
        axs[2].set_xlabel('Time Step')
        axs[2].set_ylabel('Position')
        # Plot the graph
        axs[3].plot(self.list_orbit_target_joint_3)  # Provide custom x-values
        axs[3].set_title('Joint Position 3')
        axs[3].set_xlabel('Time Step')
        axs[3].set_ylabel('Position')
        # Plot the graph
        axs[4].plot(self.list_orbit_target_joint_4)  # Provide custom x-values
        axs[4].set_title('Joint Position 4')
        axs[4].set_xlabel('Time Step')
        axs[4].set_ylabel('Position')
        # Plot the graph
        axs[5].plot(self.list_orbit_target_joint_5)  # Provide custom x-values
        axs[5].set_title('Joint Position 5')
        axs[5].set_xlabel('Time Step')
        axs[5].set_ylabel('Position')
        # Plot the graph
        axs[6].plot(self.list_orbit_target_joint_6)  # Provide custom x-values
        axs[6].set_title('Joint Position 6')
        axs[6].set_xlabel('Time Step')
        axs[6].set_ylabel('Position')
        # Plot the graph
        axs[7].plot(self.list_orbit_target_joint_7)  # Provide custom x-values
        axs[7].set_title('Joint Position 7')
        axs[7].set_xlabel('Time Step')
        axs[7].set_ylabel('Position')
        # Plot the graph
        axs[8].plot(self.list_orbit_target_joint_8)  # Provide custom x-values
        axs[8].set_title('Joint Position 8')
        axs[8].set_xlabel('Time Step')
        axs[8].set_ylabel('Position')
        # Plot the graph
        axs[9].plot(self.list_orbit_target_joint_9)  # Provide custom x-values
        axs[9].set_title('Joint Position 9')
        axs[9].set_xlabel('Time Step')
        axs[9].set_ylabel('Position')
        # Plot the graph
        axs[10].plot(self.list_orbit_target_joint_10)  # Provide custom x-values
        axs[10].set_title('Joint Position 10')
        axs[10].set_xlabel('Time Step')
        axs[10].set_ylabel('Position')
        # Plot the graph
        axs[11].plot(self.list_orbit_target_joint_11)  # Provide custom x-values
        axs[11].set_title('Joint Position 11')
        axs[11].set_xlabel('Time Step')
        axs[11].set_ylabel('Position')
        # Adjust layout to prevent overlap
        plt.tight_layout()
        # Save the combined figure to a file
        plt.savefig(orbit_target_joint_file_path)
        # Clear the figure to free up memory
        plt.clf()

        # Create a figure with 4 rows and 3 columns
        fig, axs = plt.subplots(4, 3, figsize=(15, 15))
        # Flatten the 2D array of axes for easy iteration
        axs = axs.flatten()
        # Plot the graph
        axs[0].plot(self.list_ros2_target_joint_0)  # Provide custom x-values
        axs[0].set_title('Joint Position 0')
        axs[0].set_xlabel('Time Step')
        axs[0].set_ylabel('Position')
        # Plot the graph
        axs[1].plot(self.list_ros2_target_joint_1)  # Provide custom x-values
        axs[1].set_title('Joint Position 1')
        axs[1].set_xlabel('Time Step')
        axs[1].set_ylabel('Position')
        # Plot the graph
        axs[2].plot(self.list_ros2_target_joint_2)  # Provide custom x-values
        axs[2].set_title('Joint Position 2')
        axs[2].set_xlabel('Time Step')
        axs[2].set_ylabel('Position')
        # Plot the graph
        axs[3].plot(self.list_ros2_target_joint_3)  # Provide custom x-values
        axs[3].set_title('Joint Position 3')
        axs[3].set_xlabel('Time Step')
        axs[3].set_ylabel('Position')
        # Plot the graph
        axs[4].plot(self.list_ros2_target_joint_4)  # Provide custom x-values
        axs[4].set_title('Joint Position 4')
        axs[4].set_xlabel('Time Step')
        axs[4].set_ylabel('Position')
        # Plot the graph
        axs[5].plot(self.list_ros2_target_joint_5)  # Provide custom x-values
        axs[5].set_title('Joint Position 5')
        axs[5].set_xlabel('Time Step')
        axs[5].set_ylabel('Position')
        # Plot the graph
        axs[6].plot(self.list_ros2_target_joint_6)  # Provide custom x-values
        axs[6].set_title('Joint Position 6')
        axs[6].set_xlabel('Time Step')
        axs[6].set_ylabel('Position')
        # Plot the graph
        axs[7].plot(self.list_ros2_target_joint_7)  # Provide custom x-values
        axs[7].set_title('Joint Position 7')
        axs[7].set_xlabel('Time Step')
        axs[7].set_ylabel('Position')
        # Plot the graph
        axs[8].plot(self.list_ros2_target_joint_8)  # Provide custom x-values
        axs[8].set_title('Joint Position 8')
        axs[8].set_xlabel('Time Step')
        axs[8].set_ylabel('Position')
        # Plot the graph
        axs[9].plot(self.list_ros2_target_joint_9)  # Provide custom x-values
        axs[9].set_title('Joint Position 9')
        axs[9].set_xlabel('Time Step')
        axs[9].set_ylabel('Position')
        # Plot the graph
        axs[10].plot(self.list_ros2_target_joint_10)  # Provide custom x-values
        axs[10].set_title('Joint Position 10')
        axs[10].set_xlabel('Time Step')
        axs[10].set_ylabel('Position')
        # Plot the graph
        axs[11].plot(self.list_ros2_target_joint_11)  # Provide custom x-values
        axs[11].set_title('Joint Position 11')
        axs[11].set_xlabel('Time Step')
        axs[11].set_ylabel('Position')
        # Adjust layout to prevent overlap
        plt.tight_layout()
        # Save the combined figure to a file
        plt.savefig(ros2_target_joint_file_path)
        # Clear the figure to free up memory
        plt.clf()

        #breakpoint()

    def process_orbit_action(self, orbit_action):
        # thigh scale reduction
        # move = orbit_action * self._action_scale
        # # for i in range(4):
        # #     move[i+4] *= self._thigh_scale_reduction
        # move[4] *= self._Fthigh_scale_reduction  #front thigh
        # move[5] *= self._Fthigh_scale_reduction #front thigh
        # target_pos = self.orbit_stand_up_joint_pos + move

        # hip scale reduction
        move = orbit_action * self._action_scale
        for i in range(4):
            move[i] *= self._hip_thigh_scale_reduction
        target_pos = self.orbit_stand_up_joint_pos + move

        # move = orbit_action * self._action_scale
        # target_pos = self.orbit_stand_up_joint_pos + move
        return target_pos
        #return self.orbit_stand_up_joint_pos

        # orbit (for actuator and sensor)
        # FL_hip 0
        # FR_hip 1
        # RL_hip 2
        # RR_hip 3

        # FL_thigh 4 
        # FR_thigh 5
        # RL_thigh 6   
        # RR_thigh 7

        # FL_calf 8
        # FR_calf 9
        # RL_calf 10
        # RR_calf 11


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


    def get_effort(self, target_joints_orbit):
        # move history queue by 1 and update top of history
        # -- positions
        self._joint_pos_error_history = self._joint_pos_error_history.roll(1, 1)
        #print("self._joint_pos_error_history ", self._joint_pos_error_history)
        self._joint_pos_error_history[:, 0] = target_joints_orbit - self.joint_pos_array
        #print("self._joint_pos_error_history ", self._joint_pos_error_history.shape) 
        # torch.Size([10, 3, 12]) self._num_envs, history_length, self.num_joints
        # -- velocity
        self._joint_vel_history = self._joint_vel_history.roll(1, 1)
        self._joint_vel_history[:, 0] = self.joint_vel_array
        # save current joint vel for dc-motor clipping
        self._joint_vel[:] = self.joint_vel_array

        # compute network inputs
        # -- positions
        pos_input = np.concatenate([self._joint_pos_error_history[:, i].unsqueeze(2) for i in self.input_idx], dim=2)
        
        pos_input = pos_input.view(12, -1)
        #print("pos_input ", pos_input.shape) #torch.Size([120, 3]), 120 = self._num_envs * self.num_joints
        #print(pos_input)
        # -- velocity
        vel_input = np.concatenate([self._joint_vel_history[:, i].unsqueeze(2) for i in self.input_idx], dim=2)
        vel_input = vel_input.view(12, -1)
        #print("vel_input ", vel_input.shape) #torch.Size([120, 3])
        #print(vel_input)

        #obs + obs_history
        inputs = np.concatenate((pos_input, vel_input), axis = -1)
        inputs = inputs.astype(np.float32)
        # print("inputs ", inputs.shape) #(1, 60)

        torques = self.go1_motor_sess.run([self.go1_motor_output_name], {self.go1_motor_input_name: inputs}) #orbit
        

        #print("network_input ", network_input.shape) #torch.Size([120, 6])
        #print(network_input)

        #print("self.network ", self.network)
        #breakpoint()

        # run network inference
        torques = self.GO1_MOTOR_MLP_network(inputs).view(1, 12)
        #print("torques ", torques.shape) #torch.Size([10, 12])
        #print(torques)
        self.computed_effort = torques.view(1, 12)
        #print("self.computed_effort ", self.computed_effort.shape) #torch.Size([10, 12])
        #print(self.computed_effort)

        # clip the computed effort based on the motor limits
        applied_effort = self._clip_effort(self.computed_effort)

        return applied_effort

    def _clip_effort(self, effort):
        # compute torque limits
        # -- max limit
        max_effort = self._saturation_effort * (1.0 - self._joint_vel / self.velocity_limit)
        max_effort = np.clip(max_effort, min=self._zeros_effort, max=self.effort_limit)
        # -- min limit
        min_effort = self._saturation_effort * (-1.0 - self._joint_vel / self.velocity_limit)
        min_effort = np.clip(min_effort, min=-self.effort_limit, max=self._zeros_effort)

        #print("actuator_pd.py: max_effort", max_effort)
        #print("actuator_pd.py: min_effort", min_effort)

        # clip the torques based on the motor limits
        return np.clip(effort, min=min_effort, max=max_effort)

    def get_latent(self):
        # obs_history = np.concatenate([
        #     self.base_lin_vel_history,  # lin_vel
        #     self.base_ang_vel_history,  # ang_vel
        #     self.command_history,  # velocity commands (flattened if necessary)
        #     self.joint_pos_rel_history,  # joint_pos (flattened if necessary)
        #     self.joint_vel_rel_history,  # joint_vel (flattened if necessary)
        #     #self.projected_gravity_history,
        #     self.action_history,  # last_actions (flattened if necessary)
        #     #self.height_scan  # height_scan (flattened if necessary)
        #     ], axis = -1)

        #--rapid
        obs_history = np.concatenate([
            self.joint_pos_abs_history,  # joint_pos (flattened if necessary)
            self.joint_vel_abs_history,  # joint_vel (flattened if necessary)
            self.projected_gravity_history,
            self.action_history,  # last_actions (flattened if necessary)
            self.command_history,  # velocity commands (flattened if necessary)
            ], axis = -1)
        
        obs_history = obs_history.astype(np.float32)
        latent = self.adaptation_sess.run([self.adaptation_output_name], {self.adaptation_input_name: obs_history}) 

        return latent


    def lowcmd_ts_go1_motor_mlp_publish(self):
        if not self.standup_completed:
            # Standup not completed, do not proceed
            return
        
        self.lowcmd_count += 1

        cmd_msg = LowCmd()
        cmd_msg.head[0] = 0xFE
        cmd_msg.head[1] = 0xEF
        cmd_msg.level_flag = 0xFF

        if KEY_BOARD:
            self.velocity_commands = np.array([self.lin_x, self.lin_y, self.ang_z])
            print("velocity commands ", self.velocity_commands)

        #observation
        obs = self.integrate_subs()

        #history
        self.command_history = np.concatenate((self.command_history[:, 3:], self.velocity_commands.reshape((-1, 3))), axis=-1)
        self.action_history = np.concatenate((self.action_history[:, 12:], self.last_action.reshape((-1, 12))), axis=-1)
        latent = self.get_latent()

        #obs + obs_history
        inputs = np.concatenate((obs, latent[0]), axis = -1)
        inputs = inputs.astype(np.float32)
        # print("inputs ", inputs.shape) #(1, 60)

        action = self.policy_sess.run([self.policy_output_name], {self.policy_input_name: inputs}) #orbit
        action = action[0].flatten() #<class 'numpy.ndarray'> #orbit

        #orbit 
        self.last_action = np.array(action) #record lonast action as a numpy array 
        self.last_action = self.last_action.reshape(12) #change the shape into (12,)

        #orbit
        target_joints_orbit = self.process_orbit_action(action) #<class 'numpy.ndarray'>
        applied_effort = self.get_effort(target_joints_orbit)
        #orbit -> ros2
        applied_effort_ros2 = self.orbit_to_ros2(applied_effort)

        for i in range(12):
            cmd_msg.motor_cmd[i].mode = 0x0A
            cmd_msg.motor_cmd[i].q = 0.0 #float(self.stand_up_joint_pos[i])  # Target angular(rad)
            cmd_msg.motor_cmd[i].kp = 0.0  #25.0   #100.0   #25.0     # Position(rad) control kp gain
            cmd_msg.motor_cmd[i].dq = 0.0           # Target angular velocity(rad/s)
            cmd_msg.motor_cmd[i].kd = 0.0   #2.0   #0.5     # Position(rad) control kd gain
            cmd_msg.motor_cmd[i].tau = float(applied_effort_ros2[i])          # target torque (N.m)
        # cmd_msg.motor_cmd[0].tau = -0.65
        # cmd_msg.motor_cmd[3].tau = 0.65
        # cmd_msg.motor_cmd[6].tau = -0.65
        # cmd_msg.motor_cmd[9].tau = 0.65

        self.lowcmd_puber.publish(cmd_msg)

    def lowcmd_ts_publish(self):
        if not self.standup_completed:
            # Standup not completed, do not proceed
            return
        
        self.lowcmd_count += 1

        cmd_msg = LowCmd()
        cmd_msg.head[0] = 0xFE
        cmd_msg.head[1] = 0xEF
        cmd_msg.level_flag = 0xFF

        if KEY_BOARD:
            self.velocity_commands = np.array([self.lin_x, self.lin_y, self.ang_z])
            print("velocity commands ", self.velocity_commands)

        #observation
        obs = self.integrate_subs()

        #history
        self.command_history = np.concatenate((self.command_history[:, 3:], self.velocity_commands.reshape((-1, 3))), axis=-1)
        self.action_history = np.concatenate((self.action_history[:, 12:], self.last_action.reshape((-1, 12))), axis=-1)
        latent = self.get_latent()

        #obs + obs_history
        inputs = np.concatenate((obs, latent[0]), axis = -1)
        inputs = inputs.astype(np.float32)
        # print("inputs ", inputs.shape) #(1, 60)

        action = self.policy_sess.run([self.policy_output_name], {self.policy_input_name: inputs}) #orbit
        action = action[0].flatten() #<class 'numpy.ndarray'> #orbit

        #orbit 
        self.last_action = np.array(action) #record lonast action as a numpy array 
        self.last_action = self.last_action.reshape(12) #change the shape into (12,)

        #orbit
        self.target_joints_orbit = self.process_orbit_action(action) #<class 'numpy.ndarray'>
        # print("shape of self.target_joints_orbit ", self.target_joints_orbit)
        # breakpoint()

        #orbit -> ros2
        self.target_joints_ros2 = self.orbit_to_ros2(self.target_joints_orbit)

        for i in range(12):
            cmd_msg.motor_cmd[i].mode = 0x0A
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

    def lowcmd_publish(self):
        if not self.standup_completed:
            # Standup not completed, do not proceed
            return

        self.lowcmd_count += 1
        #print("self.lowcmd_count ", self.lowcmd_count)
        cmd_msg = LowCmd()
        cmd_msg.head[0] = 0xFE
        cmd_msg.head[1] = 0xEF
        cmd_msg.level_flag = 0xFF

        
        if Z_NORMALIZATION:
            #integrate the followings as each of them is obtained in different callbacks
            lin_vel = np.array([self.lin_vel_x, self.lin_vel_y, self.lin_vel_z])
            ang_vel = np.array([self.ang_vel_x, self.ang_vel_y, self.ang_vel_z])
            #print("lin_vel before normalization ", lin_vel)
            # print("ang_vel before normalization ", ang_vel)
            #print("joint_pos before normalization ", self.joint_pos_array)
            # print("joint_vel before normalization ", self.joint_vel_array)

            #append values at the time and
            self.lin_vel_accumulated_arrays.append(lin_vel)
            self.ang_vel_accumulated_arrays.append(ang_vel)
            self.joint_pos_accumulated_arrays.append(self.joint_pos_array)
            self.joint_vel_accumulated_arrays.append(self.joint_vel_array)

            #compute mean and std dynamically based on the above four values
            #update self._mean and self._std
            self.compute_mean_std()

            #get normalized values
            self.normalized_lin_vel = self.z_normalizer.normalize(lin_vel, self.lin_vel_mean_array, self.lin_vel_std_array)
            self.normalized_ang_vel = self.z_normalizer.normalize(ang_vel, self.ang_vel_mean_array, self.ang_vel_std_array)
            self.normalized_joint_pos = self.z_normalizer.normalize(self.joint_pos_array, self.joint_pos_mean_array, self.joint_pos_std_array)
            self.normalized_joint_vel = self.z_normalizer.normalize(self.joint_vel_array, self.joint_vel_mean_array, self.joint_vel_std_array)
        
            #print("lin_vel after normalization ", self.normalized_lin_vel)
            # print("ang_vel after normalization ", self.normalized_ang_vel)
            #print("joint_pos after normalization ", self.normalized_joint_pos)
            # print("joint_vel after normalization ", self.normalized_joint_vel)

            #For varification
            #denormalized_lin_vel = self.normalizer.denormalize(self.normalized_lin_vel, self.lin_vel_mean_array, self.lin_vel_std_array)
            #print("denormalized_lin_vel ", denormalized_lin_vel)

            #breakpoint()

        if SENSOR:
            if Z_NORMALIZATION:
                self.list_lin_vel_x.append(self.normalized_lin_vel[0])
                self.list_lin_vel_y.append(self.normalized_lin_vel[1])
                self.list_lin_vel_z.append(self.normalized_lin_vel[2])
                self.list_ang_vel_x.append(self.normalized_ang_vel[0])
                self.list_ang_vel_y.append(self.normalized_ang_vel[1])
                self.list_ang_vel_z.append(self.normalized_ang_vel[2])
                self.list_joint_pos_0.append(self.normalized_joint_pos[0])
                self.list_joint_pos_1.append(self.normalized_joint_pos[1])
                self.list_joint_pos_2.append(self.normalized_joint_pos[2])
                self.list_joint_pos_3.append(self.normalized_joint_pos[3])
                self.list_joint_pos_4.append(self.normalized_joint_pos[4])
                self.list_joint_pos_5.append(self.normalized_joint_pos[5])
                self.list_joint_pos_6.append(self.normalized_joint_pos[6])
                self.list_joint_pos_7.append(self.normalized_joint_pos[7])
                self.list_joint_pos_8.append(self.normalized_joint_pos[8])
                self.list_joint_pos_9.append(self.normalized_joint_pos[9])
                self.list_joint_pos_10.append(self.normalized_joint_pos[10])
                self.list_joint_pos_11.append(self.normalized_joint_pos[11])
                self.list_joint_vel_0.append(self.normalized_joint_vel[0])
                self.list_joint_vel_1.append(self.normalized_joint_vel[1])
                self.list_joint_vel_2.append(self.normalized_joint_vel[2])
                self.list_joint_vel_3.append(self.normalized_joint_vel[3])
                self.list_joint_vel_4.append(self.normalized_joint_vel[4])
                self.list_joint_vel_5.append(self.normalized_joint_vel[5])
                self.list_joint_vel_6.append(self.normalized_joint_vel[6])
                self.list_joint_vel_7.append(self.normalized_joint_vel[7])
                self.list_joint_vel_8.append(self.normalized_joint_vel[8])
                self.list_joint_vel_9.append(self.normalized_joint_vel[9])
                self.list_joint_vel_10.append(self.normalized_joint_vel[10])
                self.list_joint_vel_11.append(self.normalized_joint_vel[11])
            else:
                self.list_lin_vel_x.append(self.lin_vel_x)
                self.list_lin_vel_y.append(self.lin_vel_y)
                self.list_lin_vel_z.append(self.lin_vel_z)
                self.list_ang_vel_x.append(self.ang_vel_x)
                self.list_ang_vel_y.append(self.ang_vel_y)
                self.list_ang_vel_z.append(self.ang_vel_z)
                self.list_joint_pos_0.append(self.joint_pos_array[0])
                self.list_joint_pos_1.append(self.joint_pos_array[1])
                self.list_joint_pos_2.append(self.joint_pos_array[2])
                self.list_joint_pos_3.append(self.joint_pos_array[3])
                self.list_joint_pos_4.append(self.joint_pos_array[4])
                self.list_joint_pos_5.append(self.joint_pos_array[5])
                self.list_joint_pos_6.append(self.joint_pos_array[6])
                self.list_joint_pos_7.append(self.joint_pos_array[7])
                self.list_joint_pos_8.append(self.joint_pos_array[8])
                self.list_joint_pos_9.append(self.joint_pos_array[9])
                self.list_joint_pos_10.append(self.joint_pos_array[10])
                self.list_joint_pos_11.append(self.joint_pos_array[11])
                self.list_joint_vel_0.append(self.joint_vel_array[0])
                self.list_joint_vel_1.append(self.joint_vel_array[1])
                self.list_joint_vel_2.append(self.joint_vel_array[2])
                self.list_joint_vel_3.append(self.joint_vel_array[3])
                self.list_joint_vel_4.append(self.joint_vel_array[4])
                self.list_joint_vel_5.append(self.joint_vel_array[5])
                self.list_joint_vel_6.append(self.joint_vel_array[6])
                self.list_joint_vel_7.append(self.joint_vel_array[7])
                self.list_joint_vel_8.append(self.joint_vel_array[8])
                self.list_joint_vel_9.append(self.joint_vel_array[9])
                self.list_joint_vel_10.append(self.joint_vel_array[10])
                self.list_joint_vel_11.append(self.joint_vel_array[11])

            if self.lowcmd_count == self.sensor_interval:
                self.check_sensors()
                #breakpoint()   

        #observation
        obs = self.integrate_subs()
        obs = obs.astype(np.float32)

        # #For normal actor-critic
        action = self.policy_sess.run([self.policy_output_name], {self.policy_input_name: obs}) #orbit
        #For teacher-student
        #action = self.policy_sess.run([self.policy_output_name], {self.policy_input_name: inputs}) #orbit
        action = action[0].flatten() #<class 'numpy.ndarray'> #orbit

        if MEAN_VISUALIZATION:
            lin_vel = obs[0, 0:3]
            ang_vel = obs[0, 3:6]
            projected_gravity = obs[0, 6:9]
            velocity_commands = obs[0, 9:12]
            joint_pos = obs[0, 12:24]
            joint_vel = obs[0, 24:36]
            #height_scan = obs[0, 48:]

            #visualization, data analysis
            self.obs_accumulated_arrays.append(obs)
            self.action_accumulated_arrays.append(action)
            self.lin_vel_accumulated_arrays.append(lin_vel)
            self.ang_vel_accumulated_arrays.append(ang_vel)
            self.projected_gravity_accumulated_arrays.append(projected_gravity)
            self.velocity_commands_accumulated_arrays.append(velocity_commands)
            self.joint_pos_accumulated_arrays.append(joint_pos)
            self.joint_vel_accumulated_arrays.append(joint_vel)
            #self.height_scan_accumulated_arrays.append(height_scan)

            if self.lowcmd_count == self.visualization_interval:
                self.visualize_mean()
                #breakpoint()

        if MEAN_STD_CHECK:
            lin_vel = obs[0, 0:3]
            ang_vel = obs[0, 3:6]
            joint_pos = obs[0, 12:24]
            joint_vel = obs[0, 24:36]
            #height_scan = obs[0, 48:]

            #visualization, data analysis
            self.lin_vel_accumulated_arrays.append(lin_vel)
            self.ang_vel_accumulated_arrays.append(ang_vel)
            self.joint_pos_accumulated_arrays.append(joint_pos)
            self.joint_vel_accumulated_arrays.append(joint_vel)

            if self.lowcmd_count == self.mean_std_interval:
                self.compute_mean_std()
                breakpoint()

        #orbit 
        self.last_action = np.array(action) #record lonast action as a numpy array 
        self.last_action = self.last_action.reshape(12) #change the shape into (12,)

        #orbit
        target_joints_orbit = self.process_orbit_action(action) #<class 'numpy.ndarray'>
        #orbit -> ros2
        self.target_joints_ros2 = self.orbit_to_ros2(target_joints_orbit)

        for i in range(12):
            cmd_msg.motor_cmd[i].mode = 0x0A
            cmd_msg.motor_cmd[i].q = float(self.target_joints_ros2[i]) #float(self.stand_up_joint_pos[i])  # Target angular(rad)
            cmd_msg.motor_cmd[i].kp = 35.0  #25.0   #100.0   #25.0     # Position(rad) control kp gain
            cmd_msg.motor_cmd[i].dq = 0.0           # Target angular velocity(rad/s)
            cmd_msg.motor_cmd[i].kd = 0.5   #2.0   #0.5     # Position(rad) control kd gain
            cmd_msg.motor_cmd[i].tau = 0.0          # target torque (N.m)
        # cmd_msg.motor_cmd[0].tau = -0.65
        # cmd_msg.motor_cmd[3].tau = 0.65
        # cmd_msg.motor_cmd[6].tau = -0.65
        # cmd_msg.motor_cmd[9].tau = 0.65

        # ros2 (for actuator and sensor)
        # FR_hip   0 <- 1
        # FR_thig  1 <- 5
        # FR_calf  2 <- 9

        # FL_hip   3 <- 0
        # FL_thig  4 <- 4
        # FL_calf  5 <- 8

        # RR_hip   6 <- 3
        # RR_thig  7 <- 7
        # RR_calf  8 <- 11

        # RL_hip   9  <- 2
        # RL_thig  10 <- 6
        # RL_calf  11 <- 10

        self.lowcmd_puber.publish(cmd_msg)
        #self.get_logger().info("Publishing the low level command")
        #print("Desired position ", self.target_joints_ros2)

        # for i in range(12):
        #     cmd_msg.motor_cmd[i].mode = 0x0A
        #     cmd_msg.motor_cmd[i].q = float(self.stand_up_joint_pos[i])
        #     cmd_msg.motor_cmd[i].kp = 50.0
        #     cmd_msg.motor_cmd[i].dq = 0.0
        #     cmd_msg.motor_cmd[i].kd = 3.5
        #     cmd_msg.motor_cmd[i].tau = 0.0
        # cmd_msg.motor_cmd[0].q += 0.147
        # cmd_msg.motor_cmd[6].q += 0.172

        if OUTPUT:
            self.list_raw_action_0.append(action[0])
            self.list_raw_action_1.append(action[1])
            self.list_raw_action_2.append(action[2])
            self.list_raw_action_3.append(action[3])
            self.list_raw_action_4.append(action[4])
            self.list_raw_action_5.append(action[5])
            self.list_raw_action_6.append(action[6])
            self.list_raw_action_7.append(action[7])
            self.list_raw_action_8.append(action[8])
            self.list_raw_action_9.append(action[9])
            self.list_raw_action_10.append(action[10])
            self.list_raw_action_11.append(action[11])

            self.list_orbit_target_joint_0.append(target_joints_orbit[0])
            self.list_orbit_target_joint_1.append(target_joints_orbit[1])
            self.list_orbit_target_joint_2.append(target_joints_orbit[2])
            self.list_orbit_target_joint_3.append(target_joints_orbit[3])
            self.list_orbit_target_joint_4.append(target_joints_orbit[4])
            self.list_orbit_target_joint_5.append(target_joints_orbit[5])
            self.list_orbit_target_joint_6.append(target_joints_orbit[6])
            self.list_orbit_target_joint_7.append(target_joints_orbit[7])
            self.list_orbit_target_joint_8.append(target_joints_orbit[8])
            self.list_orbit_target_joint_9.append(target_joints_orbit[9])
            self.list_orbit_target_joint_10.append(target_joints_orbit[10])
            self.list_orbit_target_joint_11.append(target_joints_orbit[11])

            self.list_ros2_target_joint_0.append(self.target_joints_ros2[0])
            self.list_ros2_target_joint_1.append(self.target_joints_ros2[1])
            self.list_ros2_target_joint_2.append(self.target_joints_ros2[2])
            self.list_ros2_target_joint_3.append(self.target_joints_ros2[3])
            self.list_ros2_target_joint_4.append(self.target_joints_ros2[4])
            self.list_ros2_target_joint_5.append(self.target_joints_ros2[5])
            self.list_ros2_target_joint_6.append(self.target_joints_ros2[6])
            self.list_ros2_target_joint_7.append(self.target_joints_ros2[7])
            self.list_ros2_target_joint_8.append(self.target_joints_ros2[8])
            self.list_ros2_target_joint_9.append(self.target_joints_ros2[9])
            self.list_ros2_target_joint_10.append(self.target_joints_ros2[10])
            self.list_ros2_target_joint_11.append(self.target_joints_ros2[11])

            if self.lowcmd_count == self.output_interval:
                self.check_output()


        #self.get_logger().info(f"joint_pos : {self.joint_pos_array}")
        #self.get_logger().info(f"joint_vel : {self.joint_vel_array}")

        #self.check_thigh()
        #print("self.lin_vel_x ", self.lin_vel_x )

    
    def compute_mean_std(self):
        lin_vel_stacked_arrays = np.vstack(self.lin_vel_accumulated_arrays)
        ang_vel_stacked_arrays = np.vstack(self.ang_vel_accumulated_arrays)
        joint_pos_stacked_arrays = np.vstack(self.joint_pos_accumulated_arrays)
        joint_vel_stacked_arrays = np.vstack(self.joint_vel_accumulated_arrays)

        self.lin_vel_mean_array = np.mean(lin_vel_stacked_arrays, axis=0)
        self.lin_vel_std_array = np.std(lin_vel_stacked_arrays, axis=0, ddof=0)
        self.ang_vel_mean_array = np.mean(ang_vel_stacked_arrays, axis=0)
        self.ang_vel_std_array = np.std(ang_vel_stacked_arrays, axis=0, ddof=0)
        self.joint_pos_mean_array = np.mean(joint_pos_stacked_arrays, axis=0)
        self.joint_pos_std_array = np.std(joint_pos_stacked_arrays, axis=0, ddof=0)
        self.joint_vel_mean_array = np.mean(joint_vel_stacked_arrays, axis=0)
        self.joint_vel_std_array = np.std(joint_vel_stacked_arrays, axis=0, ddof=0)

        #print("lin_vel_stacked_arrays ", lin_vel_stacked_arrays)
        #print("lin_vel_mean_array ", self.lin_vel_mean_array)
        # print("lin_vel_std_array ", lin_vel_std_array)
        # print("ang_vel_stacked_arrays ", ang_vel_stacked_arrays)
        # print("ang_vel_mean_array ", ang_vel_mean_array)
        # print("ang_vel_std_array ", ang_vel_std_array)
        # print("joint_pos_stacked_arrays ", joint_pos_stacked_arrays)
        # print("joint_pos_mean_array ", joint_pos_mean_array)
        # print("joint_pos_std_array ", joint_pos_std_array)
        # print("joint_vel_stacked_arrays ", joint_vel_stacked_arrays)
        # print("joint_vel_mean_array ", joint_vel_mean_array)
        # print("joint_vel_std_array ", joint_vel_std_array)
        #breakpoint()

    def visualize_mean(self):
        #print("self.obs_accumulated_arrays: ", self.obs_accumulated_arrays)
        #print("self.action_accumulated_arrays: ", self.action_accumulated_arrays)
        # Stack the arrays vertically
        obs_stacked_arrays = np.vstack(self.obs_accumulated_arrays)
        action_stacked_arrays = np.vstack(self.action_accumulated_arrays)
        lin_vel_stacked_arrays = np.vstack(self.lin_vel_accumulated_arrays)
        ang_vel_stacked_arrays = np.vstack(self.ang_vel_accumulated_arrays)
        projected_gravity_stacked_arrays = np.vstack(self.projected_gravity_accumulated_arrays)
        velocity_commands_stacked_arrays = np.vstack(self.velocity_commands_accumulated_arrays)
        joint_pos_stacked_arrays = np.vstack(self.joint_pos_accumulated_arrays)
        joint_vel_stacked_arrays = np.vstack(self.joint_vel_accumulated_arrays)
        #height_scan_stacked_arrays = np.vstack(self.height_scan_accumulated_arrays)

        #print("action_stacked_arrays shape", action_stacked_arrays.shape) #(self.visualization_interval, 12)
        #print("action_stacked_arrays", action_stacked_arrays)
        #list_action_stacked_arrays = action_stacked_arrays.tolist() #2D list (self.visualization_interval, 12)
        #print("list_action_stacked_arrays[0]", list_action_stacked_arrays[0])
        #print("list_action_stacked_arrays", list_action_stacked_arrays)
        #breakpoint()

        # Calculate the mean along the first axis (axis=0)
        obs_mean_array = np.mean(obs_stacked_arrays, axis=0)
        action_mean_array = np.mean(action_stacked_arrays, axis=0)
        lin_vel_mean_array = np.mean(lin_vel_stacked_arrays, axis=0)
        ang_vel_mean_array = np.mean(ang_vel_stacked_arrays, axis=0)
        projected_gravity_mean_array = np.mean(projected_gravity_stacked_arrays, axis=0)
        velocity_commands_mean_array = np.mean(velocity_commands_stacked_arrays, axis=0)
        joint_pos_mean_array = np.mean(joint_pos_stacked_arrays, axis=0)
        joint_vel_mean_array = np.mean(joint_vel_stacked_arrays, axis=0)
        #height_scan_mean_array = np.mean(height_scan_stacked_arrays, axis=0)
        #print
        #print("Mean of obs accumulated arrays:", obs_mean_array)
        #print("Mean of action accumulated arrays:", action_mean_array)

        obs_action_file_path = f"/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/data/check_mean/obs_action_average_{self.lowcmd_count}.png"
        each_obs_file_path = f"/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/data/check_mean/each_obs_average_{self.lowcmd_count}.png"
        each_preset_obs_file_path = f"/home/koyo/go1_ws/src/unitree_rl/src/unitree_rl/data/check_mean/each_preset_obs_average_{self.lowcmd_count}.png"

        ##Visualization
        # Create a figure with two subplots (1 row, 2 columns)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        # Plot the first graph (Obs average)
        ax1.plot(obs_mean_array)  # Provide custom x-values
        ax1.set_title('Obs Average')
        ax1.set_xlabel('Index')
        ax1.set_ylabel('Average')
        # set custom x-axis ticks
        custom_ticks = [0, 3, 6, 9, 12, 24, 36, 48]
        #custom_ticks = [0, 3, 6, 9, 12, 24, 36, 48, 234]
        ax1.set_xticks(custom_ticks)
        # Set custom x-axis tick labels font size
        ax1.set_xticklabels(custom_ticks, fontsize=8)

        # Plot the second graph (Action average)
        ax2.plot(action_mean_array)
        ax2.set_title('Action Average')
        ax2.set_xlabel('Index')
        ax2.set_ylabel('Average')
        # set custom x-axis ticks
        custom_ticks = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        ax2.set_xticks(custom_ticks)
        # Add the mean value text to the corner of the subplot
        # (0.95, 0.95) corresponds to the top-right corner in normalized axis coordinates
        # Ensure the mean_value is included in the formatted string
        whole_action_mean = np.mean(action_mean_array)
        ax2.text(0.98, 0.1, f'Mean: {whole_action_mean:.2f}', transform=ax2.transAxes,
                fontsize=10, verticalalignment='top', horizontalalignment='right',
                bbox=dict(facecolor='white', alpha=0.5))
        
        # Adjust layout to prevent overlap
        plt.tight_layout()
        # Construct the file path using an f-string with the variable
        #obs_action_file_path = f'/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/data/height_noise_0.5/obs_action_average_{self.lowcmd_count}_d5.png'
        #obs_action_file_path = f'/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/data/action_scale_0.2/obs_action_average_{self.lowcmd_count}.png'
        #obs_action_file_path = f'/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/data/specify_initial_pos_vel/obs_action_average_{self.lowcmd_count}.png'
        # Save the combined figure to a file
        plt.savefig(obs_action_file_path)
        # Clear the figure to free up memory
        plt.clf()


        # Create a figure with seven subplots arranged vertically (2 rows, 2 columns)
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        # Plot the graph
        axes[0, 0].plot(lin_vel_mean_array, color='blue')
        axes[0, 0].set_title('lin_vel average')
        axes[0, 0].set_xlabel('Index')
        axes[0, 0].set_ylabel('Average')
        # set custom x-axis ticks
        custom_ticks = [0, 1, 2, 3]
        axes[0, 0].set_xticks(custom_ticks)
        # Set custom x-axis scale
        axes[0, 0].set_xlim([-0.2, len(lin_vel_mean_array) - 0.8])  # Set limits based on the number
        # Plot the graph
        axes[0, 1].plot(ang_vel_mean_array, color='green')
        axes[0, 1].set_title('ang_vel average')
        axes[0, 1].set_xlabel('Index')
        axes[0, 1].set_ylabel('Average')
        # set custom x-axis ticks
        custom_ticks = [0, 1, 2, 3]
        axes[0, 1].set_xticks(custom_ticks)
        # Set custom x-axis scale
        axes[0, 1].set_xlim([-0.2, len(ang_vel_mean_array) - 0.8])  # Set limits based on the number
        # Plot the graph
        axes[1, 0].plot(joint_pos_mean_array, color='magenta')
        axes[1, 0].set_title('joint_pos average')
        axes[1, 0].set_xlabel('Index')
        axes[1, 0].set_ylabel('Average')
        # set custom x-axis ticks
        custom_ticks = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        axes[1, 0].set_xticks(custom_ticks)
        # Plot the graph
        axes[1, 1].plot(joint_vel_mean_array, color='red')
        axes[1, 1].set_title('joint_vel average')
        axes[1, 1].set_xlabel('Index')
        axes[1, 1].set_ylabel('Average')
        # set custom x-axis ticks
        custom_ticks = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        axes[1, 1].set_xticks(custom_ticks)

        # Adjust layout to prevent overlap
        plt.tight_layout()
        # Construct the file path using an f-string with the variable
        #each_obs_file_path = f'/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/data/height_noise_0.5/each_obs_average_{self.lowcmd_count}_d5.png'
        #each_obs_file_path = f'/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/data/action_scale_0.2/each_obs_average_{self.lowcmd_count}.png'
        #each_obs_file_path = f'/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/data/specify_initial_pos_vel/each_obs_average_{self.lowcmd_count}.png'
        # Save the combined figure to a file
        plt.savefig(each_obs_file_path)
        # Clear the figure to free up memory
        plt.clf()


        # Create a figure with seven subplots arranged vertically (1 row, 2 columns)
        fig, axes = plt.subplots(2, 1, figsize=(10, 15))
        # Plot the graph
        axes[0].plot(projected_gravity_mean_array, color='red')
        axes[0].set_title('projected_gravity (pre-set) average')
        axes[0].set_xlabel('Index')
        axes[0].set_ylabel('Average')
        # set custom x-axis ticks
        custom_ticks = [0, 1, 2, 3]
        axes[0].set_xticks(custom_ticks)
        # Set custom x-axis scale
        axes[0].set_xlim([-0.2, len(projected_gravity_mean_array) - 0.8])  # Set limits based on the number
        # Plot the graph
        axes[1].plot(velocity_commands_mean_array, color='black')
        axes[1].set_title('velocity_commands (pre-set) average')
        axes[1].set_xlabel('Index')
        axes[1].set_ylabel('Average')
        # set custom x-axis ticks
        custom_ticks = [0, 1, 2, 3]
        axes[1].set_xticks(custom_ticks)
        # Set custom x-axis scale
        axes[1].set_xlim([-0.2, len(velocity_commands_mean_array) - 0.8])  # Set limits based on the number
        # # Plot the graph
        # axes[2].plot(height_scan_mean_array, color='purple')
        # axes[2].set_title('height_scan (pre-set) average')
        # axes[2].set_xlabel('Index')
        # axes[2].set_ylabel('Average')
        # # set custom x-axis ticks
        # custom_ticks = [0, 187]
        # axes[2].set_xticks(custom_ticks)

        # Adjust layout to prevent overlap
        plt.tight_layout()
        # Construct the file path using an f-string with the variable
        #each_preset_obs_file_path = f'/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/data/height_noise_0.5/each_preset_obs_average_{self.lowcmd_count}.png'
        #each_preset_obs_file_path = f'/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/data/action_scale_0.2/each_preset_obs_average_{self.lowcmd_count}.png'
        #each_preset_obs_file_path = f'/home/koyo/unitree_ros2/unitree_ws/src/unitree_rl/data/specify_initial_pos_vel/each_preset_obs_average_{self.lowcmd_count}.png'
        # Save the combined figure to a file
        plt.savefig(each_preset_obs_file_path)
        # Clear the figure to free up memory
        plt.clf()

        #finish
        #rclpy.shutdown()

    def integrate_subs(self):
        if Z_NORMALIZATION:
            integrated_subs = np.concatenate([
            self.normalized_lin_vel ,  # lin_vel
            self.normalized_ang_vel ,  # ang_vel
            #self.projected_gravity,  # projected gravity (flattened if necessary)
            self.velocity_commands,  # velocity commands (flattened if necessary)
            self.normalized_joint_pos,  # joint_pos (flattened if necessary)
            self.normalized_joint_vel,  # joint_vel (flattened if necessary)
            self.last_action,  # last_actions (flattened if necessary)
            #self.height_scan  # height_scan (flattened if necessary)
        ])
        else:
            # ang_vel = np.array([self.ang_vel_x, self.ang_vel_y, self.ang_vel_z])
            # lin_vel = np.array([self.lin_vel_x, self.lin_vel_y, self.lin_vel_z])

            # integrated_subs = np.concatenate([
            #     lin_vel,  # lin_vel
            #     ang_vel,  # ang_vel
            #     self.velocity_commands,  # velocity commands (flattened if necessary)
            #     self.joint_pos_array,  # joint_pos (flattened if necessary)
            #     self.joint_vel_array,  # joint_vel (flattened if necessary)
            #     self.last_action,  # last_actions (flattened if necessary)
            #     self.projected_gravity,
            #     #self.height_scan  # height_scan (flattened if necessary)
            # ])

            if TEACHER_STUDENT:
                #--rapid
                integrated_subs = np.concatenate([
                    self.joint_pos_array,  # joint_pos (flattened if necessary)
                    self.joint_vel_array,  # joint_vel (flattened if necessary)
                    self.projected_gravity,
                    self.last_action,  # last_actions (flattened if necessary)
                    self.velocity_commands,  # velocity commands (flattened if necessary)
                ])
            else:
                lin_vel = np.array([self.lin_vel_x, self.lin_vel_y, self.lin_vel_z])
                ang_vel = np.array([self.ang_vel_x, self.ang_vel_y, self.ang_vel_z])

                integrated_subs = np.concatenate([
                lin_vel,  # lin_vel
                ang_vel,  # ang_vel
                self.velocity_commands,  # velocity commands (flattened if necessary)
                self.joint_pos_array,  # joint_pos (flattened if necessary)
                self.joint_vel_array,  # joint_vel (flattened if necessary)
                self.last_action,  # last_actions (flattened if necessary)
                #self.projected_gravity,
                #self.height_scan  # height_scan (flattened if necessary)
            ])

            

        #convert rank one into rank two
        integrated_subs = integrated_subs.reshape(1, -1) 

        return integrated_subs
    
    def standup(self):
        if not self.init_completed:
            # Standup not completed, do not proceed
            return
        """
        no timer_function
               +                 -> does not work
        standup
         while True:
            self.joit_pos_array

        timer_function
               +                 -> does not work
        standup
         while True:
            self.joit_pos_array
        """

        self.cmd_msg = LowCmd()
        self.cmd_msg.head[0] = 0xFE
        self.cmd_msg.head[1] = 0xEF
        self.cmd_msg.level_flag = 0xFF

        # for i in range(12):
        #     self.cmd_msg.motor_cmd[i].mode = 0x0A #0x01  # Set torque mode, 0x00 is passive mode
        #     self.cmd_msg.motor_cmd[i].q = 0.0
        #     self.cmd_msg.motor_cmd[i].kp = 0.0
        #     self.cmd_msg.motor_cmd[i].dq = 0.0
        #     self.cmd_msg.motor_cmd[i].kd = 0.0
        #     self.cmd_msg.motor_cmd[i].tau = 0.0
        # self.lowcmd_puber.publish(self.cmd_msg)
        # pos = self.joint_pos_array
        # print("current pos: ", pos)

        step_start = time.perf_counter()
        self.running_time += self.dt
        if (self.running_time < 3.0):
            # Stand up in first 3 second
            #print("stand up")
            # Total time for standing up or standing down is about 1.2s
            phase = np.tanh(self.running_time / 1.2)
            for i in range(12):
                self.cmd_msg.motor_cmd[i].mode = 0x0A
                # self.cmd_msg.motor_cmd[i].q = phase * self.stand_up_joint_pos[i] + (
                #     1 - phase) * self.stand_down_joint_pos[i]
                self.cmd_msg.motor_cmd[i].q = phase * self.stand_up_joint_pos[i] + (
                    1 - phase) * self.init_joint_pos[i]
                self.cmd_msg.motor_cmd[i].kp = phase * 50.0 + (1 - phase) * 20.0
                self.cmd_msg.motor_cmd[i].dq = 0.0
                self.cmd_msg.motor_cmd[i].kd = 3.5
                self.cmd_msg.motor_cmd[i].tau = 0.0
            # self.cmd_msg.motor_cmd[0].q += 0.120
            # self.cmd_msg.motor_cmd[6].q += 0.225
            self.cmd_msg.motor_cmd[0].tau = 0.65
            self.cmd_msg.motor_cmd[3].tau = -0.65
            self.cmd_msg.motor_cmd[6].tau = 0.65
            self.cmd_msg.motor_cmd[9].tau = -0.65
        else:
            # Set the flag indicating standup is completed
            self.standup_completed = True
            # Cancel the standup timer as its task is done
            self.standup_timer.cancel()
            # Start the second timer
            self.main_timer.reset()
            # if TEACHER_STUDENT:
            #     self.history_timer.reset()

            # # Then stand down
            # print("stand down")
            # phase = np.tanh((self.running_time - 3.0) / 1.2)
            # for i in range(12):
            #     cmd_msg.motor_cmd[i].mode = 0x0A
            #     cmd_msg.motor_cmd[i].q = phase * self.stand_down_joint_pos[i] + (
            #         1 - phase) * self.stand_up_joint_pos[i]
            #     cmd_msg.motor_cmd[i].kp = 50.0
            #     cmd_msg.motor_cmd[i].dq = 0.0
            #     cmd_msg.motor_cmd[i].kd = 3.5
            #     cmd_msg.motor_cmd[i].tau = 0.0
            # cmd_msg.motor_cmd[0].q += 0.147
            # cmd_msg.motor_cmd[6].q += 0.172
            # # cmd_msg.motor_cmd[0].tau = 0.65
            # # cmd_msg.motor_cmd[3].tau = -0.65
            # # cmd_msg.motor_cmd[6].tau = 0.65
            # # cmd_msg.motor_cmd[9].tau = -0.65
        
        #cmd.crc = crc.Crc(cmd)
        self.lowcmd_puber.publish(self.cmd_msg)
        #self.get_logger().info("Publishing standup command")
        self.pos = self.joint_pos_array
        #print("Current position ", self.pos)
        # Current position      [-0.22187373 -0.31143466 -0.20255667 
        #                        -0.31052634  0.76983649  0.76771706
        #                         0.80816782  0.80362618 -1.79436755 
        #                        -1.73526573 -1.86150289 -1.80385447]
                                              #hip thigh calf
        # self.stand_up_joint_pos = np.array([-0.27, 0.8, -1.6,  #FR
        #                                     -0.27, 0.8, -1.6,  #FL
        #                                     -0.27, 0.8, -1.6,  #RR
        #                                     -0.27, 0.8, -1.6]) #RL
        #print("current pos: ", pos)
        #self.check_hip()

        time_until_next_step = self.dt - (time.perf_counter() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)
        
        #self.baselin_count = 0
        
    def check_hip(self):
        print("hip-------")
        #ros2
        # print("default ", self.stand_up_joint_pos[0], self.stand_up_joint_pos[3], self.stand_up_joint_pos[6], self.stand_up_joint_pos[9])
        # print("target pos ", self.target_joints_ros2[0], self.target_joints_ros2[3], self.target_joints_ros2[6], self.target_joints_ros2[9])
        #print("FR: ", self.pos[0], "FL: ", self.pos[3], "RR: ", self.pos[6], "RL: ", self.pos[9])
        F_dif = self.pos[0] - self.pos[3] #FR - FL = -0.147
        print("Front dif ", F_dif)
        R_dif = self.pos[6] - self.pos[9] #RR - RL = -0.172
        print("Rear dif ", R_dif)

    def init_cmd(self):
        self.init_count += 1

        cmd_msg = LowCmd()
        cmd_msg.head[0] = 0xFE
        cmd_msg.head[1] = 0xEF
        cmd_msg.level_flag = 0xff
        # Initialize the motor_cmd list with 20 MotorCmd objects
        for i in range(20):
            cmd_msg.motor_cmd[i].mode = 0x0A #0x01 # Set torque mode, 0x00 is passive mode
            cmd_msg.motor_cmd[i].q = 0.0
            cmd_msg.motor_cmd[i].kp = 0.0
            cmd_msg.motor_cmd[i].dq = 0.0
            cmd_msg.motor_cmd[i].kd = 0.0
            cmd_msg.motor_cmd[i].tau = 0.0
        self.lowcmd_puber.publish(cmd_msg)
        self.init_joint_pos = self.joint_pos_ros2
        #print("Initial position ", self.init_joint_pos)
        #breakpoint()
        if self.init_count == 100:
            self.init_completed = True
            self.init_timer.cancel()
            self.standup_timer.reset()
            #print("Initial position ", self.init_joint_pos)
            # print("FR hip ", self.init_joint_pos[0])
            # print("FL hip ", self.init_joint_pos[3])
            # print("RR hip ", self.init_joint_pos[6])
            # print("RL hip ", self.init_joint_pos[9])
            #breakpoint()                                #hip        thigh        calf
            # Initial position                     [-0.46082401  1.246647   -2.75666809  FR
            #                                       0.30937579  1.18475974 -2.78525019   FL
            #                                      -0.49830759  1.15351331 -2.74302316   RR
            #                                      0.28763652  1.19923234 -2.78977156]   RL

            # self.stand_down_joint_pos = np.array([-0.02, 1.3, -2.8, 
            #                                       -0.02, 1.3, -2.8, 
            #                                       -0.02, 1.3, -2.8, 
            #                                       -0.02, 1.3, -2.8 ])


class ZNormalizer:
    def __init__(self, eps=1e-8):
        self.eps = eps

    def normalize(self, x, mean, std):
        return (x - mean) / (std + self.eps)

    def denormalize(self, y, mean, std):
        return y * (std + self.eps) + mean


   
def main(args=None):
    rclpy.init(args=args)  # Initialize rclpy
    rl_main_node = RlSubPub()  # Create an instance of the RlSubPub class
    rclpy.spin(rl_main_node)                               # Keeps the node running, processing incoming messages
    rclpy.shutdown()


if __name__ == '__main__':
    main()


# def orbit_to_ros2(self, obit):
#     ros2 = [obit[1], obit[5], obit[9], 
#             obit[0], obit[4], obit[8], 
#             obit[3], obit[7], obit[11], 
#             obit[2], obit[6], obit[10]]
#     return ros2

# orbit (for actuator and sensor)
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
  
#　　　　🔽　from orbit

# #orbit -> ros2      
# ros2_action = [action[1], action[5], action[9], 
#                action[0], action[4], action[8], 
#                action[3], action[7], action[11], 
#                action[2], action[6], action[10]]


#　　　　🔽　to ros2

# ros2 (for actuator and sensor)
# FR_hip   0 <- 1
# FR_thig  1 <- 5
# FR_calf  2 <- 9

# FL_hip   3 <- 0
# FL_thig  4 <- 4
# FL_calf  5 <- 8

# RR_hip   6 <- 3
# RR_thig  7 <- 7
# RR_calf  8 <- 11

# RL_hip   9  <- 2
# RL_thig  10 <- 6
# RL_calf  11 <- 10


# ros2 (for actuator and sensor)
# FR_hip   0 -> 1
# FR_thig  1 -> 5
# FR_calf  2 -> 9

# FL_hip   3 -> 0
# FL_thig  4 -> 4
# FL_calf  5 -> 8

# RR_hip   6 -> 3
# RR_thig  7 -> 7
# RR_calf  8 -> 11

# RL_hip   9  -> 2
# RL_thig  10 -> 6
# RL_calf  11 -> 10

#      🔽　to orbit

# orbit (for actuator and sensor)
# FL_hip 0 <- 3
# FR_hip 1 <- 0
# RL_hip 2 <- 9
# RR_hip 3 <- 6 

# FL_thigh 4 <- 4 
# FR_thigh 5 <- 1
# RL_thigh 6 <- 10   
# RR_thigh 7 <- 7

# FL_calf 8  <- 5
# FR_calf 9  <- 2 
# RL_calf 10 <- 11
# RR_calf 11 <- 8

