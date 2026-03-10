import torch
from typing import Tuple, Union
from isaacgym import gymapi, gymutil, gymtorch
from ..neobot_base import NeobotBase
from .beta_config import BetaEnvConfig
from neobot import utils


class NeobotBeta(NeobotBase):
    # cfg: BetaEnvConfig

    def __init__(self, cfg):
        super().__init__(cfg)

    def step(
        self, actions: torch.Tensor
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict
    ]:
        # Domain randomization
        if self.cfg.domain_rand.enable_action_delay:
            actions = torch.clip(
                actions,
                -self.cfg.normalization.clip_actions,
                self.cfg.normalization.clip_actions,
            )
            self.delay = (
                torch.rand(
                    (self.num_envs, 1),
                    device=self.device,
                    dtype=torch.float,
                    requires_grad=False,
                )
                * self.cfg.domain_rand.action_delay_factor
            )
            actions[:] = (1 - self.delay) * actions + self.delay * self.action

        if self.cfg.domain_rand.enable_action_noise:
            actions += (
                actions
                * torch.randn_like(
                    actions, device=self.device, dtype=torch.float, requires_grad=False
                )
                * self.cfg.domain_rand.action_noise_std
            )

        return super().step(actions)

    def reset(self, env_ids: Union[list, torch.Tensor], all_envs=False):
        return super().reset(env_ids, all_envs)

    def get_commands(self) -> torch.Tensor:
        return self.commands

    """
    Functions to init the simulation.
    """

    def _init_buffer(self):
        super()._init_buffer()
        self.max_push_lin_vel = torch.tensor(
            self.cfg.domain_rand.max_push_lin_vel,
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.max_push_ang_vel = torch.tensor(
            self.cfg.domain_rand.max_push_ang_vel,
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.commands_scale = torch.tensor(
            [self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel],
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )

        # Domain randomization buffers
        self.rand_push_lin_vel = torch.zeros(
            (self.num_envs, 3),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.rand_push_ang_vel = torch.zeros(
            (self.num_envs, 3),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )

        # Simulation variable buffers
        self.commands = torch.zeros(
            (self.num_envs, self.cfg.command.num_commands),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.traj_phase = torch.zeros(
            (self.num_envs,), dtype=torch.float, device=self.device, requires_grad=False
        )
        self.random_gait_bias = (
            torch.arange(
                self.num_envs,
                device=self.device,
                dtype=torch.float,
                requires_grad=False,
            )
            % 2
        ) * 0.5
        self.stance_mask = torch.ones(
            (self.num_envs, 2),
            device=self.device,
            dtype=torch.bool,
            requires_grad=False,
        )
        self.contact_mask = torch.zeros(
            (self.num_envs, 2),
            device=self.device,
            dtype=torch.bool,
            requires_grad=False,
        )
        self.sin_pos = torch.zeros(
            (self.num_envs,), device=self.device, dtype=torch.float, requires_grad=False
        )
        self.cos_pos = torch.ones(
            (self.num_envs,), device=self.device, dtype=torch.float, requires_grad=False
        )
        self.ref_dof_pos = torch.zeros(
            (self.num_envs, self.num_actions),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.ref_action = torch.zeros(
            (self.num_envs, self.num_actions),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.target_feet_height = torch.zeros(
            (self.num_envs, 2),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.q = torch.zeros(
            (self.num_envs, self.num_actions),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )  # q = (dof_pos - default_dof_pos) * scale
        self.q_dot = torch.zeros(
            (self.num_envs, self.num_actions),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )  # q_dot = dof_vel * scale
        self.pos_diff = torch.zeros(
            (self.num_envs, self.num_actions),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )  # pos_diff = (ref_dof_pos - dof_pos)
        self.delay = torch.zeros(
            (self.num_envs, 1),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.last_action = torch.zeros_like(
            self.action, device=self.device, dtype=torch.float, requires_grad=False
        )
        self.last_last_action = torch.zeros_like(
            self.action, device=self.device, dtype=torch.float, requires_grad=False
        )
        self.last_dof_vel = torch.zeros(
            (self.num_envs, self.num_actions),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.last_root_vel = torch.zeros(
            (self.num_envs, 6),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.last_rigid_state = torch.zeros(
            (self.num_envs, self.num_bodies, 13),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.feet_air_time = torch.zeros(
            (self.num_envs, 2),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.contact_filter = torch.zeros(
            (self.num_envs, 2),
            device=self.device,
            dtype=torch.bool,
            requires_grad=False,
        )
        self.first_contact_mask = torch.zeros(
            (self.num_envs, 2),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.last_contact_mask = torch.zeros(
            (self.num_envs, 2),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.feet_quat = torch.zeros(
            (self.num_envs, 2, 4),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.feet_euler_xyz = torch.zeros(
            (self.num_envs, 2, 3),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.feet_z_pos = (
            torch.ones(
                (self.num_envs, 2),
                device=self.device,
                dtype=torch.float,
                requires_grad=False,
            )
            * self.cfg.gait.ankle_to_ground_distance
        )
        self.last_feet_z_pos = self.feet_z_pos.clone()
        self.feet_height = torch.zeros(
            (self.num_envs, 2),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.phase_length_buf = torch.zeros(
            self.num_envs,
            device=self.device,
            dtype=torch.long,
            requires_grad=False,
        )

    def _parse_config(self):
        super()._parse_config()
        self.command_range = utils.class_to_dict(self.cfg.command.ranges)
        self.push_intervel_step = int(self.cfg.domain_rand.push_intervel_sec / self.dt)
        self.gait_cycle_time = self.cfg.gait.gait_cycle_time
        self.cmd_resample_step = int(self.cfg.command.resampling_time / self.dt)
        self.stand_threshold = self.cfg.gait.stand_threshold
        self.stand_ratio = self.cfg.command.stand_ratio

        self.hip_p_idx = self.cfg.asset.hip_p_idx
        self.hip_r_idx = self.cfg.asset.hip_r_idx
        self.hip_y_idx = self.cfg.asset.hip_y_idx
        self.knee_idx = self.cfg.asset.knee_idx
        self.ankle_p_idx = self.cfg.asset.ankle_p_idx
        self.ankle_r_idx = self.cfg.asset.ankle_r_idx

    def _get_noise_scale_vec(self):
        self.noise_level = self.cfg.domain_rand.noise_level

        noise_scales = self.cfg.domain_rand.noise_scales
        if self.cfg.domain_rand.enable_observer_noise:
            self.propr_obs_noise_scale[5:17] = (
                noise_scales.dof_pos * self.obs_scales.dof_pos
            )
            self.propr_obs_noise_scale[17:29] = (
                noise_scales.dof_vel * self.obs_scales.dof_vel
            )
            self.propr_obs_noise_scale[29:41] = 0.0
            self.propr_obs_noise_scale[41:44] = (
                noise_scales.ang_vel * self.obs_scales.ang_vel
            )
            self.propr_obs_noise_scale[44:47] = (
                noise_scales.gravity * self.obs_scales.gravity
            )
            self.extero_obs_noise_scale = (
                self.obs_scales.height_measurements
                * self.obs_scales.height_measurements
            )

    """
    Functions processing the simulation.
    """

    def _compute_observations(self):
        self.privileged_obs_buf[:] = torch.cat(
            (
                self.sin_pos.unsqueeze(1),  # 1
                self.cos_pos.unsqueeze(1),  # 1
                self.commands * self.commands_scale,  # 3
                self.q * self.obs_scales.dof_pos,  # 12
                self.q_dot * self.obs_scales.dof_vel,  # 12
                self.action,  # 12
                # diff,  # 12
                self.pos_diff,
                self.base_lin_vel * self.obs_scales.lin_vel,  # 3
                self.base_ang_vel * self.obs_scales.ang_vel,  # 3
                self.projected_gravity * self.obs_scales.gravity,  # 3
                self.rand_push_lin_vel,  # 3
                self.rand_push_ang_vel,  # 3
                self.env_frictions,  # 1
                self.body_mass * self.obs_scales.body_mass,  # 1
                self.stance_mask.to(torch.float),  # 2
                self.contact_mask.to(torch.float),  # 2
            ),
            dim=1,
        )

        self.proprioceptive_obs_buf[:] = torch.cat(
            (
                self.sin_pos.unsqueeze(1),  # 1
                self.cos_pos.unsqueeze(1),  # 1
                self.commands * self.commands_scale,  # 3
                self.q * self.obs_scales.dof_pos,  # 12
                self.q_dot * self.obs_scales.dof_vel,  # 12
                self.action,  # 12
                self.base_ang_vel * self.obs_scales.ang_vel,  # 3
                self.projected_gravity * self.obs_scales.gravity,  # 3
            ),
            dim=1,
        )

        self.exteroceptive_obs_buf[:] = torch.zeros(
            (self.num_envs, self.num_exteroceptive_obs),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )

        if self.cfg.domain_rand.enable_observer_noise:
            self.proprioceptive_obs_buf += (
                torch.randn_like(self.proprioceptive_obs_buf)
                * self.propr_obs_noise_scale
                * self.noise_level
            )

    def _reset_idx(self, env_ids=[], all_envs=False):
        if all_envs:
            env_ids = torch.arange(
                self.num_envs,
                device=self.device,
                dtype=torch.long,
                requires_grad=False,
            )
        super()._reset_idx(env_ids)

    def _step_callback(self):
        # Resample commands
        env_ids = (
            (self.episode_length_buf % self.cmd_resample_step == 0)
            .nonzero(as_tuple=False)
            .flatten()
        )
        self._resample_commands(env_ids)

        # Stand
        self.stand_command = torch.norm(self.commands, dim=1) <= self.stand_threshold
        # Update simulation buffers

        self._update_gait_phase()
        self.q[:] = self.dof_pos - self.default_dof_pos
        self.q_dot[:] = self.dof_vel
        self.pos_diff[:] = self.ref_dof_pos - self.dof_pos

        # Feet haneling
        self.contact_mask[:] = self.contact_force[:, self.feet_indices, 2] > 5.0
        self.contact_filter[:] = torch.logical_or(
            torch.logical_or(self.contact_mask, self.stance_mask),
            self.last_contact_mask,
        )
        self.first_contact_mask[:] = (self.feet_air_time > 0.0) * self.contact_filter
        self.feet_air_time += self.dt

        self.feet_quat[:] = self.rigid_body_state[:, self.feet_indices, 3:7]
        self.feet_euler_xyz[:, 0, :] = utils.get_euler_xyz_tensor(
            self.feet_quat[:, 0, :]
        )
        self.feet_euler_xyz[:, 1, :] = utils.get_euler_xyz_tensor(
            self.feet_quat[:, 1, :]
        )

        self.feet_z_pos[:] = self.rigid_body_state[:, self.feet_indices, 2]
        self.feet_height[:] += self.feet_z_pos - self.last_feet_z_pos

        # Domain randomization
        if self.cfg.domain_rand.enable_push_robots and (
            self.common_step_counter % self.push_intervel_step == 0
        ):
            self._push_robots()

    def _buffer_update_callback(self):
        self.last_last_action[:] = self.last_action
        self.last_action[:] = self.action
        self.last_dof_vel[:] = self.dof_vel
        self.last_root_vel[:] = self.root_state[:, 7:13]
        self.last_rigid_state[:] = self.rigid_body_state
        self.last_contact_mask[:] = self.contact_mask
        self.last_feet_z_pos[:] = self.feet_z_pos
        self.feet_air_time *= ~self.contact_filter
        self.feet_height *= ~self.contact_mask

    def _reset_callback(self, env_ids):
        self._resample_commands(env_ids)

        self.last_last_action[env_ids] = 0.0
        self.last_action[env_ids] = 0.0
        self.last_rigid_state[env_ids] = 0.0
        self.last_dof_vel[env_ids] = 0.0
        self.feet_air_time[env_ids] = 0.0
        self.phase_length_buf[env_ids] = 0

        self.feet_quat[:] = self.rigid_body_state[:, self.feet_indices, 3:7]
        self.feet_euler_xyz[:, 0, :] = utils.get_euler_xyz_tensor(
            self.feet_quat[:, 0, :]
        )
        self.feet_euler_xyz[:, 1, :] = utils.get_euler_xyz_tensor(
            self.feet_quat[:, 1, :]
        )

    def _runtime_log_step(self):
        if not hasattr(self, "csv_logger"):
            import importlib
            import neobot.env.beta.beta_logger as beta_logger_module

            # Force reload
            importlib.reload(beta_logger_module)
            from .beta_logger import CsvLogger

            self.csv_logger = CsvLogger(self)
        self.csv_logger.log()

    def _runtime_plot_step(self):

        if not hasattr(self, "plotter"):
            import importlib
            import neobot.env.beta.beta_logger as beta_plotter_module

            # Force reload
            importlib.reload(beta_plotter_module)
            from .beta_logger import Plotter

            self.plotter = Plotter(self)

        self.plotter.update()

    def _plot_runtime_data(self):
        if hasattr(self, "plotter"):
            self.plotter.close()
            # print("Closing plotter")
            delattr(self, "plotter")

    def _save_runtime_log(self):
        if hasattr(self, "csv_logger"):
            self.csv_logger.close()
            print("Saving runtime log to", self.cfg.debug.debug_log_path)
            delattr(self, "csv_logger")

    def _update_terrain_curriculum(self, env_ids):
        if not hasattr(self, "terrain_cur_flag"):
            self.terrain_cur_flag = True
            return
        distance = torch.norm(
            self.root_state[env_ids, :2] - self.env_origins[env_ids, :2], dim=1
        )
        level_up = (distance > self.terrain.env_length_m / 4) * self.time_out_buf[
            env_ids
        ]
        level_down = (
            distance
            < torch.norm(self.commands[env_ids, :2], dim=1)
            * self.max_episode_length_sec
            * 0.5
        ) * ~self.time_out_buf[env_ids]
        self.terrain_levels[env_ids] += 1 * level_up - 1 * level_down
        self.terrain_levels[env_ids] = torch.where(
            self.terrain_levels[env_ids] >= self.max_terrain_level,
            torch.randint_like(self.terrain_levels[env_ids], self.max_terrain_level),
            torch.clip(self.terrain_levels[env_ids], 0),
        )
        self.env_origins[env_ids] = self.terrain_origins[
            self.terrain_levels[env_ids], self.terrain_types[env_ids]
        ]

    """
    Additional functions processing the simulation.
    """

    def _update_gait_phase(self):
        self.phase_length_buf += 1
        self.phase_length_buf[self.stand_command] = 0

        # Trajectory phase
        self.traj_phase[:] = (
            self.phase_length_buf * self.dt / self.gait_cycle_time
            + self.random_gait_bias
        ) % 1.0

        # Stance mask
        self.sin_pos[:] = torch.sin(2 * torch.pi * self.traj_phase)
        self.stance_mask[:, 0] = self.sin_pos >= 0
        self.stance_mask[:, 1] = self.sin_pos < 0
        # self.stance_mask[torch.abs(self.sin_pos) < 0.1] = 1
        self.stance_mask[
            self.traj_phase < 0.25 * self.cfg.gait.double_support_ratio
        ] = 1
        self.stance_mask[
            (
                torch.logical_and(
                    self.traj_phase >= 0.5 - 0.25 * self.cfg.gait.double_support_ratio,
                    self.traj_phase <= 0.5 + 0.25 * self.cfg.gait.double_support_ratio,
                )
            )
        ] = 1
        self.stance_mask[
            self.traj_phase > 1.0 - 0.25 * self.cfg.gait.double_support_ratio
        ] = 1
        # Reference trajectory
        if self.cfg.gait.ref_trajectory_type == "sin":
            # Deprecated
            pass
            # traj_scale = self.cfg.gait.traj_scale
            #
            # # TODO: Fix this
            # self.ref_action[:, 0] = -self.sin_pos * traj_scale
            # self.ref_action[:, 3] = self.sin_pos * traj_scale * 2
            # self.ref_action[:, 4] = self.sin_pos * traj_scale
            # self.ref_action[self.stance_mask[:, 0], 0:6] = 0.0
            #
            # self.ref_action[:, 6] = self.sin_pos * traj_scale
            # self.ref_action[:, 9] = -self.sin_pos * traj_scale * 2
            # self.ref_action[:, 10] = -self.sin_pos * traj_scale
            # self.ref_action[self.stance_mask[:, 1], 6:12] = 0.0
            #
            # self.ref_dof_pos[:] = self.ref_action + self.default_dof_pos
            # self.ref_action /= self.cfg.control.action_scale
        elif self.cfg.gait.ref_trajectory_type == "sin2":
            traj_scale = self.cfg.gait.traj_scale
            # Avoid memory allocation
            biased_sin = torch.where(
                self.traj_phase < 0.5,
                torch.sin(
                    2
                    * torch.pi
                    * (
                        0.25
                        + (self.traj_phase - 0.25)
                        / (1.0 - self.cfg.gait.double_support_ratio)
                    )
                ),
                torch.sin(
                    2
                    * torch.pi
                    * (
                        0.75
                        + (self.traj_phase - 0.75)
                        / (1.0 - self.cfg.gait.double_support_ratio)
                    )
                ),
            )

            phase_value = biased_sin * biased_sin

            self.ref_action.zero_()
            self.ref_action[:, self.hip_p_idx[0]] = (
                phase_value
                * traj_scale
                * self.cfg.gait.traj_scale_ratio[self.hip_p_idx[0]]
            )
            self.ref_action[:, self.knee_idx[0]] = (
                phase_value
                * traj_scale
                * self.cfg.gait.traj_scale_ratio[self.knee_idx[0]]
            )
            self.ref_action[:, self.ankle_p_idx[0]] = (
                phase_value
                * traj_scale
                * self.cfg.gait.traj_scale_ratio[self.ankle_p_idx[0]]
            )
            self.ref_action[self.stance_mask[:, 0], 0:6] = 0.0

            self.ref_action[:, self.hip_p_idx[1]] = (
                phase_value
                * traj_scale
                * self.cfg.gait.traj_scale_ratio[self.hip_p_idx[1]]
            )
            self.ref_action[:, self.knee_idx[1]] = (
                phase_value
                * traj_scale
                * self.cfg.gait.traj_scale_ratio[self.knee_idx[1]]
            )
            self.ref_action[:, self.ankle_p_idx[1]] = (
                phase_value
                * traj_scale
                * self.cfg.gait.traj_scale_ratio[self.ankle_p_idx[1]]
            )
            self.ref_action[self.stance_mask[:, 1], 6:12] = 0.0

            self.ref_dof_pos[:] = self.ref_action + self.default_dof_pos
            self.ref_action /= self.cfg.control.action_scale

            self.target_feet_height[:, 0] = (
                phase_value * self.cfg.gait.target_feet_height
            )
            self.target_feet_height[:, 1] = (
                phase_value * self.cfg.gait.target_feet_height
            )
            self.target_feet_height *= ~self.stance_mask

        # print(self.stance_mask[0])
        # print(self.ref_action[0, :])
        self.cos_pos[:] = torch.cos(2 * torch.pi * self.traj_phase)

    def _resample_commands(self, env_ids):
        self.commands[env_ids, 0] = self.command_range["lin_vel_x"][0] + (
            self.command_range["lin_vel_x"][1] - self.command_range["lin_vel_x"][0]
        ) * torch.rand(
            (len(env_ids),), device=self.device, dtype=torch.float, requires_grad=False
        )
        self.commands[env_ids, 1] = self.command_range["lin_vel_y"][0] + (
            self.command_range["lin_vel_y"][1] - self.command_range["lin_vel_y"][0]
        ) * torch.rand(
            (len(env_ids),), device=self.device, dtype=torch.float, requires_grad=False
        )
        self.commands[env_ids, 2] = self.command_range["ang_vel_yaw"][0] + (
            self.command_range["ang_vel_yaw"][1] - self.command_range["ang_vel_yaw"][0]
        ) * torch.rand(
            (len(env_ids),), device=self.device, dtype=torch.float, requires_grad=False
        )
        # Set small commands to zero
        self.commands[env_ids, :] *= (
            torch.norm(self.commands[env_ids, :], dim=1) > 0.05
        ).unsqueeze(1)

        # Stand gait command
        stand_cmd_mask = torch.ones(
            env_ids.shape[0],
            dtype=torch.bool,
            device=self.device,
            requires_grad=False,
        )
        stand_cmd_mask[0 : int(env_ids.shape[0] * self.stand_ratio)] = 0.0
        stand_cmd_mask = stand_cmd_mask[torch.randperm(env_ids.shape[0])]
        self.commands[env_ids, :3] *= stand_cmd_mask.unsqueeze(1)

    def _push_robots(self):
        self.rand_push_lin_vel[:] = (
            2
            * self.max_push_lin_vel
            * torch.rand_like(
                self.rand_push_lin_vel,
                device=self.device,
                dtype=torch.float,
                requires_grad=False,
            )
        ) - self.max_push_lin_vel
        self.rand_push_ang_vel[:] = (
            2
            * self.max_push_ang_vel
            * torch.rand_like(
                self.rand_push_ang_vel,
                device=self.device,
                dtype=torch.float,
                requires_grad=False,
            )
        ) - self.max_push_ang_vel
        self.root_state[:, 7:10] += self.rand_push_lin_vel
        self.root_state[:, 10:13] += self.rand_push_ang_vel
        self.gym.set_actor_root_state_tensor(
            self.sim, gymtorch.unwrap_tensor(self.root_state)
        )

    """
    Reward functions
    """

    def _reward_ref_joint_pos(self):
        r = torch.exp(-2 * torch.norm(self.pos_diff, dim=1)) - 0.2 * torch.norm(
            self.pos_diff, dim=1
        ).clamp(0, 0.5)

        r[self.stand_command] = 1.0
        return r

    def _reward_feet_distance(self):
        foot_pos = self.rigid_body_state[:, self.feet_indices, :2]
        foot_dist = torch.norm(foot_pos[:, 0, :] - foot_pos[:, 1, :], dim=1)
        fd = self.cfg.gait.min_ankle_dist
        max_df = self.cfg.gait.max_ankle_dist
        d_min = torch.clamp(foot_dist - fd, -0.5, 0.0)
        d_max = torch.clamp(foot_dist - max_df, 0, 0.5)
        return (
            torch.exp(-torch.abs(d_min) * 100) + torch.exp(-torch.abs(d_max) * 100)
        ) / 2

    def _reward_knee_distance(self):
        knee_pos = self.rigid_body_state[:, self.knee_indices, :2]
        knee_dist = torch.norm(knee_pos[:, 0, :] - knee_pos[:, 1, :], dim=1)
        fd = self.cfg.gait.min_ankle_dist
        max_df = self.cfg.gait.max_ankle_dist / 2
        d_min = torch.clamp(knee_dist - fd, -0.5, 0.0)
        d_max = torch.clamp(knee_dist - max_df, 0, 0.5)
        return (
            torch.exp(-torch.abs(d_min) * 100) + torch.exp(-torch.abs(d_max) * 100)
        ) / 2

    def _reward_foot_slip(self):
        foot_speed_norm = torch.norm(
            self.rigid_body_state[:, self.feet_indices, 7:9], dim=2
        )
        rew = torch.sqrt(foot_speed_norm)
        rew *= self.contact_mask
        return torch.sum(rew, dim=1)

    def _reward_feet_air_time(self):
        air_time = self.feet_air_time.clamp(0, 0.5) * self.first_contact_mask
        return air_time.sum(dim=1)

    def _reward_feet_contact_number(self):
        reward = torch.where(self.contact_mask == self.stance_mask, 1.0, -0.3)
        return torch.mean(reward, dim=1)

    def _reward_double_fly(self):
        reward = torch.sum(self.contact_mask, dim=1) == 0
        return reward.float()

    def _reward_contact_low_vel(self):
        feet_z_vel = self.rigid_body_state[:, self.feet_indices, 9].clip(-2.0, 0.0)
        # TODO: The following clip is meanless.
        rew = torch.sum(
            -torch.square(feet_z_vel) * torch.exp(-self.feet_height * 50).clip(0, 1.5),
            dim=1,
        )
        return rew

    def _reward_orientation(self):
        quat_mismatch = torch.exp(
            -torch.sum(torch.abs(self.base_euler_xyz[:, :2]), dim=1) * 10
        )
        orientation = torch.exp(-torch.norm(self.projected_gravity[:, :2], dim=1) * 20)
        return (quat_mismatch + orientation) / 2.0

    def _reward_contact_force_rate(self):
        if not hasattr(self, "last_contact_force"):
            self.last_contact_force = torch.zeros(
                (self.num_envs, 2),
                device=self.device,
                dtype=torch.float,
                requires_grad=False,
            )
        contact_force_rate = torch.sum(
            torch.square(
                self.contact_force[:, self.feet_indices, 2] - self.last_contact_force
            ),
            dim=1,
        )
        self.last_contact_force[:] = self.contact_force[:, self.feet_indices, 2]
        return contact_force_rate

    def _reward_feet_contact_force(self):
        return torch.sum(
            (
                torch.norm(self.contact_force[:, self.feet_indices, :], dim=-1)
                - self.cfg.reward.max_contact_force
            ).clip(0, 400),
            dim=1,
        )

    def _reward_feet_contact_force_masked(self):
        feet_contact_force = torch.norm(
            self.contact_force[:, self.feet_indices, :], dim=-1
        )
        contact_number = torch.sum(self.stance_mask, dim=1).clip(1, 2)
        max_contact_force = (
            torch.ones(self.num_envs, device=self.device, requires_grad=None)
            * self.cfg.reward.max_contact_force
            / contact_number
        ).unsqueeze(1)
        return torch.sum((feet_contact_force - max_contact_force).clip(0, 400), dim=1)

    def _reward_default_joint_pos(self):
        joint_diff = self.dof_pos - self.default_dof_pos
        left_yaw_roll = joint_diff[
            :, [self.hip_r_idx[0], self.hip_y_idx[0], self.ankle_r_idx[0]]
        ]
        right_yaw_roll = joint_diff[
            :, [self.hip_r_idx[1], self.hip_y_idx[1], self.ankle_r_idx[1]]
        ]
        yaw_roll = torch.norm(left_yaw_roll, dim=1) + torch.norm(right_yaw_roll, dim=1)
        yaw_roll = torch.clamp(yaw_roll - 0.1, 0, 50)
        # return torch.exp(-yaw_roll * 100) - 0.01 * torch.norm(
        #     joint_diff[:, [1, 2, 5, 7, 8, 11]], dim=1
        # )
        return torch.exp(-yaw_roll * 100) - 0.01 * torch.norm(joint_diff, dim=1)

    def _reward_hip_yaw_roll(self):
        roll_diff = (
            self.dof_pos[:, [*self.hip_r_idx, *self.hip_y_idx]]
            - self.default_dof_pos[:, [*self.hip_r_idx, *self.hip_y_idx]]
        )
        roll_norm = torch.norm(roll_diff, dim=1)
        return torch.exp(-roll_norm * 5) - 0.2 * roll_norm

    def _reward_base_height(self):
        measured_heights = torch.sum(
            self.rigid_body_state[:, self.feet_indices, 2] * self.stance_mask, dim=1
        ) / torch.sum(self.stance_mask, dim=1)
        base_height = self.root_state[:, 2] - (
            measured_heights - self.cfg.gait.ankle_to_ground_distance
        )
        return torch.exp(
            -torch.abs(base_height - self.cfg.reward.base_height_target) * 100
        )

    def _reward_base_acc(self):
        root_acc = self.last_root_vel - self.root_state[:, 7:13]
        rew = torch.exp(-torch.norm(root_acc, dim=1) * 3)
        return rew

    def _reward_vel_mismatch_exp(self):
        lin_mismatch = torch.exp(-torch.square(self.base_lin_vel[:, 2]) * 10)
        ang_mismatch = torch.exp(-torch.norm(self.base_ang_vel[:, :2], dim=1) * 5.0)

        c_update = (lin_mismatch + ang_mismatch) / 2.0
        return c_update

    def _reward_track_vel_hard(self):
        # Tracking of linear velocity commands (xy axes)
        lin_vel_error = torch.norm(
            self.commands[:, :2] - self.base_lin_vel[:, :2], dim=1
        )
        lin_vel_error_exp = torch.exp(-lin_vel_error * 10)

        # Tracking of angular velocity commands (yaw)
        ang_vel_error = torch.abs(self.commands[:, 2] - self.base_ang_vel[:, 2])
        ang_vel_error_exp = torch.exp(-ang_vel_error * 10)

        linear_error = 0.2 * (lin_vel_error + ang_vel_error)

        return (lin_vel_error_exp + ang_vel_error_exp) / 2.0 - linear_error

    def _reward_tracking_lin_vel(self):
        lin_vel_error_square = torch.sum(
            torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1
        )
        lin_vel_error_abs = torch.sum(
            torch.abs(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1
        )
        r_square = torch.exp(-lin_vel_error_square * self.cfg.reward.tracking_sigma)
        r_abs = torch.exp(-lin_vel_error_abs * self.cfg.reward.tracking_sigma * 2)
        r = torch.where(self.stand_command, r_abs, r_square)
        return r

    def _reward_tracking_ang_vel(self):
        ang_vel_error_square = torch.square(
            self.commands[:, 2] - self.base_ang_vel[:, 2]
        )
        ang_vel_error_abs = torch.abs(self.commands[:, 2] - self.base_ang_vel[:, 2])
        r_square = torch.exp(-ang_vel_error_square * self.cfg.reward.tracking_sigma)
        r_abs = torch.exp(-ang_vel_error_abs * self.cfg.reward.tracking_sigma * 2)
        r = torch.where(self.stand_command, r_abs, r_square)
        return r

    def _reward_feet_clearance(self):
        swing_mask = ~self.stance_mask
        rew_pos = torch.abs(self.feet_height - self.cfg.gait.target_feet_height) < 0.01
        rew_pos = torch.sum(rew_pos * swing_mask, dim=1)
        return rew_pos

    def _reward_feet_height(self):
        feet_height_diff = self.feet_height - self.target_feet_height
        r = torch.exp(-2 * torch.norm(feet_height_diff, dim=1)) - 0.2 * torch.norm(
            feet_height_diff, dim=1
        ).clamp(0, 0.5)
        return r

    def _reward_feet_height_mse(self):
        feet_height_diff = self.feet_height - self.target_feet_height
        r = torch.sum(torch.square(feet_height_diff), dim=1)
        return r

    def _reward_low_speed(self):
        absolute_speed = torch.abs(self.base_lin_vel[:, 0])
        absolute_command = torch.abs(self.commands[:, 0])

        speed_too_low = absolute_speed < 0.5 * absolute_command
        speed_too_high = absolute_speed > 1.2 * absolute_command
        speed_desired = ~(speed_too_low | speed_too_high)

        sign_mismatch = torch.sign(self.base_lin_vel[:, 0]) != torch.sign(
            self.commands[:, 0]
        )

        reward = torch.zeros_like(self.base_lin_vel[:, 0])

        reward[speed_too_low] = -1.0
        reward[speed_too_high] = 0.0
        reward[speed_desired] = 1.2
        reward[sign_mismatch] = -2.0
        return reward * (self.commands[:, 0].abs() > 0.1)

    def _reward_torques(self):
        return torch.sum(torch.square(self.torque), dim=1)

    def _reward_hip_roll_yaw_torque(self):
        return torch.sum(
            torch.square(self.torque[:, [*self.hip_r_idx, *self.hip_y_idx]]), dim=1
        )

    def _reward_feet_rotation(self):
        feet_euler_xyz_l = self.feet_euler_xyz[:, 0, :]
        feet_euler_xyz_r = self.feet_euler_xyz[:, 1, :]
        rotation = torch.sum(
            torch.square(feet_euler_xyz_l[:, :2])
            + torch.square(feet_euler_xyz_r[:, :2]),
            dim=1,
        )
        r = torch.exp(-rotation * 15)
        return r

    def _reward_dof_vel(self):
        return torch.sum(torch.square(self.dof_vel), dim=1)

    def _reward_dof_acc(self):
        return torch.sum(
            torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1
        )

    def _reward_collision(self):
        return torch.sum(
            1.0
            * (
                torch.norm(
                    self.contact_force[:, self.penalised_contact_indices, :], dim=-1
                )
                > 0.1
            ),
            dim=1,
        )

    def _reward_action_smoothness(self):
        term_1 = torch.sum(torch.square(self.last_action - self.action), dim=1)
        term_2 = torch.sum(
            torch.square(self.action + self.last_last_action - 2 * self.last_action),
            dim=1,
        )
        return term_1 + term_2

    def _reward_action_rate(self):
        return torch.sum(torch.square(self.last_action - self.action), dim=1)

    def _reward_ankle_torques(self):
        return torch.sum(
            torch.square(self.torque[:, [*self.ankle_p_idx, *self.ankle_r_idx]]), dim=1
        )

    def _reward_stand_still(self):
        r = torch.exp(-torch.sum(torch.square(self.q), dim=1))
        r = torch.where(self.stand_command, r, torch.zeros_like(r))
        return r

    def _reward_single_support(self):
        single = self.contact_mask.sum(dim=-1) == 1
        rew = torch.where(self.stand_command, 1.0, single.float())
        return rew

    def _reward_feet_height_mse(self):
        feet_height_diff = self.feet_height - self.target_feet_height
        r = torch.sum(torch.square(feet_height_diff), dim=1)
        return r
