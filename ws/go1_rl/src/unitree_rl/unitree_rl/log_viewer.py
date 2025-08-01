#!/usr/bin/env python3

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import argparse
from pathlib import Path
import re

class Go1LogViewer:
    def __init__(self, log_dir):
        """
        Go1ログビューアー
        
        Args:
            log_dir: ログディレクトリのパス
        """
        self.log_dir = log_dir
        self.observations = None
        self.actions = None
        self.timestamps = None
        
        # 観測データの次元定義（TEACHER_STUDENT=0の場合）
        # projected_gravity(3) + joint_pos_orbit(12) + joint_vel_orbit(12) + last_action(12) + velocity_commands(3) = 42
        self.obs_dims = {
            'projected_gravity': (0, 3),      # 0-2: 重力ベクトル
            'joint_pos': (3, 15),            # 3-14: 関節位置
            'joint_vel': (15, 27),           # 15-26: 関節速度
            'last_action': (27, 39),         # 27-38: 前回のアクション
            'velocity_commands': (39, 42)    # 39-41: 速度コマンド
        }
        
        # 関節名の定義（orbit順序）
        self.joint_names = [
            'FL_hip', 'FR_hip', 'RL_hip', 'RR_hip',     # 0-3: Hip joints
            'FL_thigh', 'FR_thigh', 'RL_thigh', 'RR_thigh',  # 4-7: Thigh joints
            'FL_calf', 'FR_calf', 'RL_calf', 'RR_calf'  # 8-11: Calf joints
        ]

    def load_logs(self):
        """Load log files and combine into time series data"""
        print(f"Loading from log directory: {self.log_dir}")
        
        # Get observation and action files
        obs_files = sorted(glob.glob(os.path.join(self.log_dir, "observations_step_*.pt")))
        action_files = sorted(glob.glob(os.path.join(self.log_dir, "actions_step_*.pt")))
        
        if len(obs_files) == 0 or len(action_files) == 0:
            raise ValueError(f"Log files not found: {self.log_dir}")
        
        print(f"Number of observation files: {len(obs_files)}")
        print(f"Number of action files: {len(action_files)}")
        
        # ステップ番号でソート
        def extract_step(filename):
            match = re.search(r'step_(\d+)\.pt', filename)
            return int(match.group(1)) if match else 0
        
        obs_files.sort(key=extract_step)
        action_files.sort(key=extract_step)
        
        # データを読み込んで結合
        obs_data = []
        action_data = []
        timestamps = []
        
        for obs_file, action_file in zip(obs_files, action_files):
            obs = torch.load(obs_file, map_location='cpu')
            action = torch.load(action_file, map_location='cpu')
            
            # Check file size consistency
            if obs.shape[0] != action.shape[0]:
                print(f"Warning: Data size mismatch {obs_file}")
                continue
            
            obs_data.append(obs)
            action_data.append(action)
            
            # タイムスタンプを生成（ファイルのステップ番号を基準）
            step_num = extract_step(obs_file)
            file_timestamps = np.arange(len(obs)) + step_num - len(obs)
            timestamps.append(file_timestamps)
        
        # 全データを結合
        self.observations = torch.cat(obs_data, dim=0).numpy()
        self.actions = torch.cat(action_data, dim=0).numpy()
        self.timestamps = np.concatenate(timestamps)
        
        # 観測データの形状を修正（3次元の場合は2次元に変換）
        if len(self.observations.shape) == 3:
            self.observations = self.observations.squeeze(1)  # (N, 1, D) -> (N, D)
        
        print(f"Loading complete:")
        print(f"  Observation data shape: {self.observations.shape}")
        print(f"  Action data shape: {self.actions.shape}")
        print(f"  Time series steps: {len(self.timestamps)}")

    def plot_observations(self):
        """観測データを可視化"""
        if self.observations is None:
            raise ValueError("先にload_logs()を実行してください")
        
        # 観測データの次元数をチェックして調整
        obs_dim = self.observations.shape[1]
        print(f"Observation data dimensions: {obs_dim}")
        
        # Adjust dimension mapping to actual data
        if obs_dim != 42:
            print(f"Warning: Expected dimension (42) differs from actual dimension: {obs_dim}")
            # Estimate observation data structure
            if obs_dim >= 3:
                self.obs_dims['projected_gravity'] = (0, 3)
            if obs_dim >= 15:
                self.obs_dims['joint_pos'] = (3, 15)
            if obs_dim >= 27:
                self.obs_dims['joint_vel'] = (15, 27)
            if obs_dim >= 39:
                self.obs_dims['last_action'] = (27, 39)
            if obs_dim >= 42:
                self.obs_dims['velocity_commands'] = (39, 42)
            else:
                # Limit to available range if dimensions are insufficient
                max_end = min(obs_dim, 42)
                self.obs_dims['velocity_commands'] = (39, max_end) if obs_dim > 39 else (obs_dim-3, obs_dim)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Observation Data Time Series Visualization', fontsize=16)
        
        # 1. 重力ベクトル
        ax = axes[0, 0]
        try:
            gravity_start, gravity_end = self.obs_dims['projected_gravity']
            if gravity_end <= obs_dim:
                gravity_data = self.observations[:, gravity_start:gravity_end]
                for i, label in enumerate(['X', 'Y', 'Z']):
                    if i < gravity_data.shape[1]:
                        ax.plot(self.timestamps, gravity_data[:, i], label=label, alpha=0.8)
                ax.set_title('Projected Gravity Vector')
                ax.legend()
            else:
                ax.text(0.5, 0.5, 'Insufficient Data', transform=ax.transAxes, ha='center')
                ax.set_title('Projected Gravity Vector (Insufficient Data)')
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)}', transform=ax.transAxes, ha='center')
            ax.set_title('Projected Gravity Vector (Error)')
        ax.set_xlabel('Step')
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)
        
        # 2. 関節位置
        ax = axes[0, 1]
        try:
            pos_start, pos_end = self.obs_dims['joint_pos']
            if pos_end <= obs_dim:
                pos_data = self.observations[:, pos_start:pos_end]
                for i in range(min(4, pos_data.shape[1])):  # 最初の4関節のみ表示
                    if i < len(self.joint_names):
                        ax.plot(self.timestamps, pos_data[:, i], label=self.joint_names[i], alpha=0.8)
                ax.set_title('Joint Position (First 4 Joints)')
                ax.legend()
            else:
                ax.text(0.5, 0.5, 'Insufficient Data', transform=ax.transAxes, ha='center')
                ax.set_title('Joint Position (Insufficient Data)')
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)}', transform=ax.transAxes, ha='center')
            ax.set_title('Joint Position (Error)')
        ax.set_xlabel('Step')
        ax.set_ylabel('Angle [rad]')
        ax.grid(True, alpha=0.3)
        
        # 3. 関節速度
        ax = axes[0, 2]
        try:
            vel_start, vel_end = self.obs_dims['joint_vel']
            if vel_end <= obs_dim:
                vel_data = self.observations[:, vel_start:vel_end]
                for i in range(min(4, vel_data.shape[1])):  # 最初の4関節のみ表示
                    if i < len(self.joint_names):
                        ax.plot(self.timestamps, vel_data[:, i], label=self.joint_names[i], alpha=0.8)
                ax.set_title('Joint Velocity (First 4 Joints)')
                ax.legend()
            else:
                ax.text(0.5, 0.5, 'Insufficient Data', transform=ax.transAxes, ha='center')
                ax.set_title('Joint Velocity (Insufficient Data)')
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)}', transform=ax.transAxes, ha='center')
            ax.set_title('Joint Velocity (Error)')
        ax.set_xlabel('Step')
        ax.set_ylabel('Angular Velocity [rad/s]')
        ax.grid(True, alpha=0.3)
        
        # 4. 前回アクション
        ax = axes[1, 0]
        try:
            last_action_start, last_action_end = self.obs_dims['last_action']
            if last_action_end <= obs_dim:
                last_action_data = self.observations[:, last_action_start:last_action_end]
                for i in range(min(4, last_action_data.shape[1])):
                    if i < len(self.joint_names):
                        ax.plot(self.timestamps, last_action_data[:, i], label=self.joint_names[i], alpha=0.8)
                ax.set_title('Previous Action (First 4 Joints)')
                ax.legend()
            else:
                ax.text(0.5, 0.5, 'Insufficient Data', transform=ax.transAxes, ha='center')
                ax.set_title('Previous Action (Insufficient Data)')
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)}', transform=ax.transAxes, ha='center')
            ax.set_title('Previous Action (Error)')
        ax.set_xlabel('Step')
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)
        
        # 5. 速度コマンド
        ax = axes[1, 1]
        try:
            cmd_start, cmd_end = self.obs_dims['velocity_commands']
            if cmd_end <= obs_dim:
                cmd_data = self.observations[:, cmd_start:cmd_end]
                cmd_labels = ['Linear X', 'Linear Y', 'Angular Z']
                for i, label in enumerate(cmd_labels):
                    if i < cmd_data.shape[1]:
                        ax.plot(self.timestamps, cmd_data[:, i], label=label, alpha=0.8)
                ax.set_title('Velocity Commands')
                ax.legend()
            else:
                ax.text(0.5, 0.5, 'Insufficient Data', transform=ax.transAxes, ha='center')
                ax.set_title('Velocity Commands (Insufficient Data)')
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)}', transform=ax.transAxes, ha='center')
            ax.set_title('Velocity Commands (Error)')
        ax.set_xlabel('Step')
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)
        
        # 6. 観測データの統計
        ax = axes[1, 2]
        try:
            obs_mean = np.mean(self.observations, axis=0)
            obs_std = np.std(self.observations, axis=0)
            x_pos = np.arange(len(obs_mean))
            ax.bar(x_pos, obs_mean, yerr=obs_std, alpha=0.7, capsize=2)
            ax.set_title('Observation Data Mean and Std')
            ax.set_xlabel('Observation Dimension')
            ax.set_ylabel('Value')
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)}', transform=ax.transAxes, ha='center')
            ax.set_title('Observation Data Statistics (Error)')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig

    def plot_actions(self):
        """アクションデータを可視化"""
        if self.actions is None:
            raise ValueError("先にload_logs()を実行してください")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle('Action Data Time Series Visualization', fontsize=16)
        
        # 1. All joint actions
        ax = axes[0, 0]
        for i in range(min(12, self.actions.shape[1])):
            ax.plot(self.timestamps, self.actions[:, i], label=self.joint_names[i], alpha=0.8)
        ax.set_title('All Joint Actions')
        ax.set_xlabel('Step')
        ax.set_ylabel('Action Value')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # 2. Hip joints only
        ax = axes[0, 1]
        hip_indices = [0, 1, 2, 3]  # FL_hip, FR_hip, RL_hip, RR_hip
        for i in hip_indices:
            if i < self.actions.shape[1]:
                ax.plot(self.timestamps, self.actions[:, i], label=self.joint_names[i], alpha=0.8)
        ax.set_title('Hip Joint Actions')
        ax.set_xlabel('Step')
        ax.set_ylabel('Action Value')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. Thigh joints only
        ax = axes[1, 0]
        thigh_indices = [4, 5, 6, 7]  # FL_thigh, FR_thigh, RL_thigh, RR_thigh
        for i in thigh_indices:
            if i < self.actions.shape[1]:
                ax.plot(self.timestamps, self.actions[:, i], label=self.joint_names[i], alpha=0.8)
        ax.set_title('Thigh Joint Actions')
        ax.set_xlabel('Step')
        ax.set_ylabel('Action Value')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 4. Calf joints only
        ax = axes[1, 1]
        calf_indices = [8, 9, 10, 11]  # FL_calf, FR_calf, RL_calf, RR_calf
        for i in calf_indices:
            if i < self.actions.shape[1]:
                ax.plot(self.timestamps, self.actions[:, i], label=self.joint_names[i], alpha=0.8)
        ax.set_title('Calf Joint Actions')
        ax.set_xlabel('Step')
        ax.set_ylabel('Action Value')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig

    def plot_statistics(self):
        """統計情報を可視化"""
        if self.observations is None or self.actions is None:
            raise ValueError("先にload_logs()を実行してください")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle('Statistics', fontsize=16)
        
        # 1. Action distribution
        ax = axes[0, 0]
        ax.hist(self.actions.flatten(), bins=50, alpha=0.7, edgecolor='black')
        ax.set_title('Action Value Distribution')
        ax.set_xlabel('Action Value')
        ax.set_ylabel('Frequency')
        ax.grid(True, alpha=0.3)
        
        # 2. Observation distribution
        ax = axes[0, 1]
        ax.hist(self.observations.flatten(), bins=50, alpha=0.7, edgecolor='black')
        ax.set_title('Observation Value Distribution')
        ax.set_xlabel('Observation Value')
        ax.set_ylabel('Frequency')
        ax.grid(True, alpha=0.3)
        
        # 3. Action correlation matrix
        ax = axes[1, 0]
        action_corr = np.corrcoef(self.actions.T)
        im = ax.imshow(action_corr, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
        ax.set_title('Action Correlation Matrix')
        ax.set_xlabel('Joint Index')
        ax.set_ylabel('Joint Index')
        plt.colorbar(im, ax=ax)
        
        # 4. Time series statistics
        ax = axes[1, 1]
        window_size = max(100, len(self.timestamps) // 20)
        action_rolling_std = []
        for i in range(window_size, len(self.actions)):
            window_std = np.std(self.actions[i-window_size:i])
            action_rolling_std.append(window_std)
        
        ax.plot(self.timestamps[window_size:], action_rolling_std, alpha=0.8)
        ax.set_title(f'Action Variability (window={window_size})')
        ax.set_xlabel('Step')
        ax.set_ylabel('Standard Deviation')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig

    def show_summary(self):
        """データの概要を表示"""
        if self.observations is None or self.actions is None:
            raise ValueError("先にload_logs()を実行してください")
        
        print("\n=== Log Data Summary ===")
        print(f"Log Directory: {self.log_dir}")
        print(f"Data Points: {len(self.timestamps)}")
        print(f"Observation Data Shape: {self.observations.shape}")
        print(f"Action Data Shape: {self.actions.shape}")
        print(f"Observation Dimensions: {self.observations.shape[1]}")
        print(f"Action Dimensions: {self.actions.shape[1]}")
        
        # Display detailed observation data structure
        print(f"\nObservation Data Structure (Expected vs Actual):")
        for key, (start, end) in self.obs_dims.items():
            if end <= self.observations.shape[1]:
                sample_data = self.observations[0, start:end] if len(self.observations) > 0 else []
                print(f"  {key}: Index {start}-{end-1} (Size: {end-start})")
                print(f"    Sample values: {sample_data}")
            else:
                print(f"  {key}: Index {start}-{end-1} (Insufficient data)")
        
        print(f"\nObservation Data Statistics:")
        print(f"  Mean: {np.mean(self.observations):.4f}")
        print(f"  Std: {np.std(self.observations):.4f}")
        print(f"  Min: {np.min(self.observations):.4f}")
        print(f"  Max: {np.max(self.observations):.4f}")
        
        print(f"\nAction Data Statistics:")
        print(f"  Mean: {np.mean(self.actions):.4f}")
        print(f"  Std: {np.std(self.actions):.4f}")
        print(f"  Min: {np.min(self.actions):.4f}")
        print(f"  Max: {np.max(self.actions):.4f}")
        
        print(f"\nJoint-wise Action Statistics:")
        for i, joint_name in enumerate(self.joint_names):
            if i < self.actions.shape[1]:
                joint_data = self.actions[:, i]
                print(f"  {joint_name}: Mean={np.mean(joint_data):.3f}, Std={np.std(joint_data):.3f}")
            else:
                print(f"  {joint_name}: No data")


def main():
    parser = argparse.ArgumentParser(description='Go1ログビューアー')
    parser.add_argument('--log_dir', type=str, 
                        help='ログディレクトリのパス（指定しない場合は最新のログを使用）')
    
    args = parser.parse_args()
    
    # ログディレクトリの決定
    if args.log_dir:
        log_dir = args.log_dir
    else:
        # Auto-select latest log from logs directory
        logs_base = "logs"
        if not os.path.exists(logs_base):
            print(f"Error: {logs_base} directory not found")
            return
        
        log_dirs = [d for d in os.listdir(logs_base) if d.startswith('go1_logs_')]
        if not log_dirs:
            print(f"Error: No log directories found in {logs_base}")
            return
        
        log_dirs.sort(reverse=True)  # Sort by newest first
        log_dir = os.path.join(logs_base, log_dirs[0])
        print(f"Using latest log directory: {log_dir}")
    
    # ログビューアーを作成して実行
    try:
        viewer = Go1LogViewer(log_dir)
        viewer.load_logs()
        viewer.show_summary()
        
        # Visualization and save as images
        print("\nPlotting observation data...")
        obs_fig = viewer.plot_observations()
        obs_filename = os.path.join(log_dir, "observation_plots.png")
        obs_fig.savefig(obs_filename, dpi=300, bbox_inches='tight')
        print(f"  Saved: {obs_filename}")
        
        print("Plotting action data...")
        action_fig = viewer.plot_actions()
        action_filename = os.path.join(log_dir, "action_plots.png")
        action_fig.savefig(action_filename, dpi=300, bbox_inches='tight')
        print(f"  Saved: {action_filename}")
        
        print("Plotting statistics...")
        stats_fig = viewer.plot_statistics()
        stats_filename = os.path.join(log_dir, "statistics_plots.png")
        stats_fig.savefig(stats_filename, dpi=300, bbox_inches='tight')
        print(f"  Saved: {stats_filename}")
        
        # Close figures to free memory
        plt.close(obs_fig)
        plt.close(action_fig)
        plt.close(stats_fig)
        
        print(f"\nPlotting complete. All plots saved to: {log_dir}")
        
    except Exception as e:
        print(f"Error occurred: {e}")
        return


if __name__ == '__main__':
    main() 