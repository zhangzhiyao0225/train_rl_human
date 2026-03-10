from os import stat
from .alpha_env import NeobotAlpha
from collections import defaultdict
from multiprocessing import Process
import numpy as np
import matplotlib.pyplot as plt


class CsvLogger:
    def __init__(self, env: NeobotAlpha):
        self.env = env
        import csv
        from pathlib import Path

        # Ensure directory exists and create file
        log_path = Path(env.cfg.debug.debug_log_path)
        log_path.mkdir(parents=True, exist_ok=True)
        file_name = env.cfg.debug.debug_log_path + "/" + "debug_log.csv"

        self.csv_file = open(file_name, mode="w", newline="")
        self.csv_writer = csv.writer(self.csv_file)

        self.csv_writer.writerow(
            [
                "ref_left_hip_pitch",
                "ref_left_hip_roll",
                "ref_left_hip_yaw",
                "ref_left_knee",
                "ref_left_ankle_pitch",
                "ref_left_ankle_roll",
                "ref_right_hip_pitch",
                "ref_right_hip_roll",
                "ref_right_hip_yaw",
                "ref_right_knee",
                "ref_right_ankle_pitch",
                "ref_right_ankle_roll",
            ]
        )

    def log(self):
        ref_traj = self.env.ref_dof_pos[0].detach().cpu().numpy()
        row = list(ref_traj)
        self.csv_writer.writerow(row)

    def close(self):
        self.csv_file.close()
        print("Saving runtime log to", self.env.cfg.debug.debug_log_path)


class Plotter:
    def __init__(self, env: NeobotAlpha):
        self.env = env
        self.state_log = defaultdict(list)

        self.keywards_dict = {
            0: "hip_pitch",
            1: "hip_roll",
            2: "hip_yaw",
            3: "knee",
            4: "ankle_pitch",
            5: "ankle_roll",
        }
        self.robot_index = 1

    def update(self):

        state_list = []
        state_list.extend(
            [
                (
                    f"dof_pos_{self.keywards_dict[i]}",
                    self.env.dof_pos[self.robot_index, i].item(),
                )
                for i in range(6)
            ]
        )
        state_list.extend(
            [
                (
                    f"dof_pos_target_{self.keywards_dict[i]}",
                    (
                        self.env.action[self.robot_index, i]
                        * self.env.cfg.control.action_scale
                        + self.env.default_dof_pos[self.robot_index, i]
                    ).item(),
                )
                for i in range(6)
            ]
        )
        state_list.extend(
            [
                (
                    f"left_ref_action_{self.keywards_dict[i]}",
                    (self.env.ref_action[self.robot_index, i]).item(),
                )
                for i in range(6)
            ]
        )
        state_list.extend(
            [
                (
                    f"right_ref_action_{self.keywards_dict[i - 6]}",
                    (self.env.ref_action[self.robot_index, i]).item(),
                )
                for i in range(6, 12)
            ]
        )
        state_list.extend(
            [
                (
                    f"left_ref_dof_pos_{self.keywards_dict[i]}",
                    (self.env.ref_dof_pos[self.robot_index, i]).item(),
                )
                for i in range(6)
            ]
        )
        state_list.extend(
            [
                (
                    f"right_ref_dof_pos_{self.keywards_dict[i - 6]}",
                    (self.env.ref_dof_pos[self.robot_index, i]).item(),
                )
                for i in range(6, 12)
            ]
        )
        state_list.extend(
            [
                (
                    f"dof_vel_{self.keywards_dict[i]}",
                    self.env.dof_vel[self.robot_index, i].item(),
                )
                for i in range(6)
            ]
        )
        state_list.extend(
            [
                (
                    f"dof_torque_{self.keywards_dict[i]}",
                    self.env.torque[self.robot_index, i].item(),
                )
                for i in range(6)
            ]
        )
        state_list.append(
            (
                "command_x",
                self.env.commands[self.robot_index, 0].item(),
            )
        )
        state_list.append(
            (
                "command_y",
                self.env.commands[self.robot_index, 1].item(),
            )
        )
        state_list.append(
            (
                "command_yaw",
                self.env.commands[self.robot_index, 2].item(),
            )
        )
        state_list.append(
            (
                "base_vel_x",
                self.env.base_lin_vel[self.robot_index, 0].item(),
            )
        )
        state_list.append(
            (
                "base_vel_y",
                self.env.base_lin_vel[self.robot_index, 1].item(),
            )
        )
        state_list.append(
            (
                "base_vel_z",
                self.env.base_lin_vel[self.robot_index, 2].item(),
            )
        )
        state_list.append(
            (
                "foot_contact_left",
                self.env.contact_force[
                    self.robot_index, self.env.feet_indices[0], 2
                ].item(),
            )
        )
        state_list.append(
            (
                "foot_contact_right",
                self.env.contact_force[
                    self.robot_index, self.env.feet_indices[1], 2
                ].item(),
            )
        )
        state_list.append(
            (
                "foot_vel_z_left",
                self.env.rigid_body_state[
                    self.robot_index, self.env.feet_indices[0], 9
                ].item(),
            )
        )
        state_list.append(
            (
                "foot_vel_z_right",
                self.env.rigid_body_state[
                    self.robot_index, self.env.feet_indices[1], 9
                ].item(),
            )
        )
        state_list.append(
            (
                "target_feet_height_left",
                self.env.target_feet_height[self.robot_index, 0].item(),
            )
        )
        state_list.append(
            (
                "target_feet_height_right",
                self.env.target_feet_height[self.robot_index, 1].item(),
            )
        )

        state_dist = dict(state_list)
        for key, value in state_dist.items():
            self.state_log[key].append(value)

    def plot(self):
        print("Plotting process started")
        time = []
        fig, axs = plt.subplots(3, 3)
        for key, value in self.state_log.items():
            time = np.linspace(0, len(value) * self.env.dt, len(value))
            break

        a = axs[0, 0]
        a.plot(time, self.state_log["foot_contact_left"], label="left")
        a.plot(time, self.state_log["foot_contact_right"], label="right")
        a.set(xlabel="time [s]", ylabel="Contact Force [N]", title="Contact Force")
        a.legend()

        a = axs[0, 1]
        a.plot(time, self.state_log["dof_pos_knee"], label="actual")
        a.plot(time, self.state_log["dof_pos_target_knee"], label="target")
        a.set(xlabel="time [s]", ylabel="Joint Pos [rad]", title="Joint Position Knee")
        a.legend()

        a = axs[0, 2]
        a.plot(time, self.state_log["dof_pos_ankle_pitch"], label="actual")
        a.plot(time, self.state_log["dof_pos_target_ankle_pitch"], label="target")
        a.set(
            xlabel="time [s]", ylabel="Joint Pos [rad]", title="Joint Position AnkleP"
        )
        a.legend()

        a = axs[1, 0]
        a.plot(time, self.state_log["dof_torque_knee"], label="knee")
        a.plot(time, self.state_log["dof_torque_ankle_pitch"], label="ankle_p")
        a.set(xlabel="time [s]", ylabel="Joint Torque [Nm]", title="Joint Torque")
        a.legend()

        a = axs[1, 1]
        a.plot(time, self.state_log["dof_vel_knee"], label="knee")
        a.plot(time, self.state_log["dof_vel_ankle_pitch"], label="ankle_p")
        a.set(
            xlabel="time [s]",
            ylabel="Joint Veloity [rad/s]",
            title="Joint Velocity",
        )
        a.legend()

        a = axs[1, 2]
        a.plot(time, self.state_log["command_x"], label="command")
        a.plot(time, self.state_log["base_vel_x"], label="actual")
        a.set(
            xlabel="time [s]",
            ylabel="Velocity [m/s]",
            title="Velocity Tracking",
        )
        a.legend()

        a = axs[2, 0]
        a.plot(time, self.state_log["foot_vel_z_left"], label="left")
        a.plot(time, self.state_log["foot_vel_z_right"], label="right")
        a.set(
            xlabel="time [s]",
            ylabel="Velocity [m/s]",
            title="Feet Z Velocity",
        )
        a.legend()

        a = axs[2, 1]
        a.plot(time, self.state_log["left_ref_dof_pos_hip_pitch"], label="lhp")
        a.plot(time, self.state_log["left_ref_dof_pos_knee"], label="ln")
        a.plot(time, self.state_log["left_ref_dof_pos_ankle_pitch"], label="lap")
        # a.plot(time, self.state_log["left_ref_dof_pos_hip_roll"], label="lhr")
        # a.plot(time, self.state_log["left_ref_dof_pos_hip_yaw"], label="lhy")
        # a.plot(time, self.state_log["left_ref_dof_pos_ankle_roll"], label="lar")
        a.plot(time, self.state_log["right_ref_dof_pos_hip_pitch"], label="hip")
        a.plot(time, self.state_log["right_ref_dof_pos_knee"], label="knee")
        a.plot(time, self.state_log["right_ref_dof_pos_ankle_pitch"], label="ankle")
        a.set(
            xlabel="time [s]",
            ylabel="Joint Pos [rad]",
            title="Joint Target Pos",
        )
        a.legend()

        a = axs[2, 2]
        a.plot(time, self.state_log["target_feet_height_left"], label="left")
        a.plot(time, self.state_log["target_feet_height_right"], label="right")
        a.set(
            xlabel="time [s]",
            ylabel="Height [m]",
            title="Target Feet Height",
        )
        a.legend()

        plt.show()

    def close(self):
        self.plot_process = Process(target=self.plot)
        self.plot_process.start()
