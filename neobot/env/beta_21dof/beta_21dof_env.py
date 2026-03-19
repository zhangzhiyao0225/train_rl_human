import sys
import random
import os
import torch
import numpy as np
from isaacgym import gymapi, gymutil, torch_utils, gymtorch
from typing import Tuple, Union

from neobot.env.vec_env import VecEnv
from neobot import utils
from .beta_21dof_msl_efc_config import BetaEnvConfig


class NeobotBeta(VecEnv):
    # cfg: AlphaEnvConfig

    def __init__(self, cfg):
        self.cfg = cfg
        self._set_seed()
        self._parse_config()
        self.gym = gymapi.acquire_gym()

        # Optimize flags for pytorch JIT. This is commonly used in RL environments
        torch._C._jit_set_profiling_mode(False)
        torch._C._jit_set_profiling_executor(False)

        self._create_sim()
        self._load_asset()
        self._create_envs()
        self._get_rigid_body_indices()
        self.gym.prepare_sim(self.sim)
        self._init_buffer()
        #zzy arm
        self.ref_dof_pos[:] = self.default_dof_pos
        self._get_arm_dof_indices() 

        self.arm_freeze_steps = int(0.5 / self.dt)   # 冻结0.5秒，你可改 0.2~1.0
        self.arm_freeze_cnt = torch.zeros(
            (self.num_envs,), device=self.device, dtype=torch.long, requires_grad=False
        )
        #zzy arm
        self._init_viewer()
        self._prepare_rewards()
        self._reset_idx(all_envs=True)
        self._compute_observations()
    
    # zzy arm
    def _get_arm_dof_indices(self):
        name2id = {n: i for i, n in enumerate(self.dof_names)}

        self.l_shoulder_pitch_idx = name2id["left_shoulder_pitch_joint"]
        self.r_shoulder_pitch_idx = name2id["right_shoulder_pitch_joint"]
        self.l_shoulder_roll_idx  = name2id["left_shoulder_roll_joint"]
        self.r_shoulder_roll_idx  = name2id["right_shoulder_roll_joint"]

        self.l_shoulder_yaw_idx   = name2id["left_shoulder_yaw_joint"]
        self.r_shoulder_yaw_idx   = name2id["right_shoulder_yaw_joint"]

        self.l_elbow_idx          = name2id["left_elbow_pitch_joint"]
        self.r_elbow_idx          = name2id["right_elbow_pitch_joint"]

        self.arm_dof_idx = torch.tensor(
            [
                self.l_shoulder_pitch_idx,
                self.r_shoulder_pitch_idx,
                self.l_shoulder_roll_idx,
                self.r_shoulder_roll_idx,
                self.l_shoulder_yaw_idx,     
                self.r_shoulder_yaw_idx,     
                self.l_elbow_idx,
                self.r_elbow_idx,
            ],
            device=self.device,
            dtype=torch.long,
            requires_grad=False,
        )
    #zzy arm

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

        # Clip actions
        self.action[:] = torch.clip(actions, -self.clip_actions, self.clip_actions).to(
            self.device
        )
        self._render()

        # Run simulation
        for _ in range(self.cfg.control.decimation):

            ## zzy arm 屏蔽下方，修改
            # self.pd_target = (
            #     self.action * self.cfg.control.action_scale + self.default_dof_pos
            # )
            self.pd_target = self.action * self.cfg.control.action_scale + self.default_dof_pos
            self.pd_target[:, self.arm_dof_idx] = self.ref_dof_pos[:, self.arm_dof_idx]

            self.torque = torch.clip(
                self.p_gain * (self.pd_target - self.dof_pos) - self.d_gain * self.dof_vel,
                -self.torque_limit,
                self.torque_limit,
            )

            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torque))
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)

            if self.enable_viewer_sync and self.viewer is not None:
                self.gym.sync_frame_time(self.sim)

            #下面原来是放开的
            # self.torque = torch.clip(
            #     (
            #         self.p_gain * (self.pd_target - self.dof_pos)
            #         - self.d_gain * self.dof_vel
            #     ),
            #     -self.torque_limit,
            #     self.torque_limit,
            # )

            # self.gym.set_dof_actuation_force_tensor(
            #     self.sim, gymtorch.unwrap_tensor(self.torque)
            # )

            # self.gym.simulate(self.sim)
            # self.gym.fetch_results(self.sim, True)
            # self.gym.refresh_dof_state_tensor(self.sim)

            # if self.enable_viewer_sync and self.viewer is not None:
            #     self.gym.sync_frame_time(self.sim)
            
            ## zzy arm 
        # Refresh basic simulation buffer
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.base_quat[:] = self.root_state[:, 3:7]
        self.base_lin_vel[:] = torch_utils.quat_rotate_inverse(
            self.base_quat, self.root_state[:, 7:10]
        )
        self.base_ang_vel[:] = torch_utils.quat_rotate_inverse(
            self.base_quat, self.root_state[:, 10:13]
        )
        self.projected_gravity[:] = torch_utils.quat_rotate_inverse(
            self.base_quat, self.gravity_vec
        )
        self.base_euler_xyz = utils.get_euler_xyz_tensor(self.base_quat)

        self._step_callback()

        self._check_termination()
        self._compute_reward()
        self._reset_idx(self.reset_buf.nonzero(as_tuple=False).flatten())
        self._compute_observations()

        self._buffer_update_callback()

        # Clip observations
        self.proprioceptive_obs_buf = torch.clip(
            self.proprioceptive_obs_buf, -self.clip_observations, self.clip_observations
        )
        self.privileged_obs_buf = torch.clip(
            self.privileged_obs_buf, -self.clip_observations, self.clip_observations
        )
        self.exteroceptive_obs_buf = torch.clip(
            self.exteroceptive_obs_buf, -self.clip_observations, self.clip_observations
        )

        return (
            self.proprioceptive_obs_buf.clone(),
            self.exteroceptive_obs_buf.clone(),
            self.privileged_obs_buf.clone(),
            self.rew_buf.clone(),
            self.reset_buf.clone(),
            self.extra,
        )
    
    def reset(self, env_ids: Union[list, torch.Tensor], all_envs=False):
        self._reset_idx(env_ids, all_envs=all_envs)
        self.step(
            torch.zeros(
                (self.num_envs, self.num_actions),
                device=self.device,
                dtype=torch.float,
                requires_grad=False,
            )
        )
        return (
            self.proprioceptive_obs_buf,
            self.exteroceptive_obs_buf,
            self.privileged_obs_buf,
        )

    def get_proprioceptive_observations(self) -> torch.Tensor:
        return self.proprioceptive_obs_buf

    def get_exteroceptive_observations(self) -> torch.Tensor:
        return self.exteroceptive_obs_buf

    def get_privileged_observations(self) -> torch.Tensor:
        return self.privileged_obs_buf

    def get_domain_randomization_buffers(self) -> dict:
        return {"env_frictions": self.env_frictions, "body_mass": self.body_mass}

    def get_commands(self) -> torch.Tensor:
        return self.commands

    """
    Functions to init the simulation.
    """

    def _parse_config(self):
        """
        Parse simulation parameters from the config file.
        BUG: You should not create any tensor before sim instance is created! Otherwise, isaacgym will crash during simulation.
        """
        self.physics_engine = self.cfg.args.physics_engine
        sim_device_type, self.sim_device_id = gymutil.parse_device_str(
            self.cfg.args.device
        )

        # Parse sim params
        self.sim_params = gymapi.SimParams()
        self.sim_params.physx.use_gpu = self.cfg.args.use_gpu
        self.sim_params.physx.num_subscenes = self.cfg.args.subscenes
        self.sim_params.use_gpu_pipeline = self.cfg.args.use_gpu_pipeline

        gymutil.parse_sim_config(utils.class_to_dict(self.cfg.sim), self.sim_params)

        self.device = (
            self.cfg.args.device
            if sim_device_type == "cuda" and self.sim_params.use_gpu_pipeline
            else "cpu"
        )
        self.headless = self.cfg.args.headless
        self.graphics_device_id = -1 if self.headless else self.sim_device_id

        self.num_envs = self.cfg.env.num_envs
        self.num_proprioceptive_obs = self.cfg.env.num_proprioceptive_observations
        self.num_exteroceptive_obs = self.cfg.env.num_exteroceptive_observations
        self.num_privileged_obs = self.cfg.env.num_privileged_observations
        self.num_actions = self.cfg.env.num_actions

        self.dt = self.cfg.control.decimation * self.cfg.sim.dt  # Policy period
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = utils.class_to_dict(self.cfg.reward.scales)
        self.max_episode_length_sec = self.cfg.env.episode_length_sec
        self.max_episode_length_steps = np.ceil(self.max_episode_length_sec / self.dt)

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
        self.waist_idx = self.cfg.asset.waist_idx

    def _init_buffer(self):
        """
        Initialize buffers for the simulation.
        """
        self.propr_obs_noise_scale = torch.zeros(
            self.num_proprioceptive_obs,
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.extero_obs_noise_scale = 0.0
        self._get_noise_scale_vec()

        # RL buffers
        self.proprioceptive_obs_buf = torch.zeros(
            (self.num_envs, self.num_proprioceptive_obs),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.exteroceptive_obs_buf = torch.zeros(
            (self.num_envs, self.num_exteroceptive_obs),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.privileged_obs_buf = torch.zeros(
            (self.num_envs, self.num_privileged_obs),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.rew_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float, requires_grad=False
        )
        self.reset_buf = torch.ones(
            self.num_envs, device=self.device, dtype=torch.long, requires_grad=False
        )
        self.episode_length_buf = torch.zeros(
            self.num_envs,
            device=self.device,
            dtype=torch.long,
            requires_grad=False,
        )
        self.time_out_buf = torch.zeros(
            self.num_envs,
            device=self.device,
            dtype=torch.bool,
            requires_grad=False,
        )
        self.extra = {}

        # Simulation state buffers
        actor_root_state_tensor = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        contact_forces_tensor = self.gym.acquire_net_contact_force_tensor(self.sim)
        rigid_body_state_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        self.root_state = gymtorch.wrap_tensor(actor_root_state_tensor)
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.contact_force = gymtorch.wrap_tensor(contact_forces_tensor).view(
            self.num_envs, self.num_bodies, 3
        )
        self.rigid_body_state = gymtorch.wrap_tensor(rigid_body_state_tensor).view(
            self.num_envs, self.num_bodies, 13
        )

        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        self.base_quat = self.root_state[:, 3:7]
        self.base_euler_xyz = utils.get_euler_xyz_tensor(self.base_quat)
        self.base_lin_vel = torch_utils.quat_rotate_inverse(
            self.base_quat, self.root_state[:, 7:10]
        )
        self.base_ang_vel = torch_utils.quat_rotate_inverse(
            self.base_quat, self.root_state[:, 10:13]
        )
        self.gravity_vec = torch.tensor(
            [0.0, 0.0, -1.0], device=self.device, dtype=torch.float, requires_grad=False
        ).repeat((self.num_envs, 1))
        self.forward_vec = torch.tensor(
            [1.0, 0.0, 0.0], device=self.device, dtype=torch.float, requires_grad=False
        ).repeat((self.num_envs, 1))
        self.projected_gravity = torch_utils.quat_rotate_inverse(
            self.base_quat, self.gravity_vec
        )
        self.default_dof_pos = torch.zeros(
            (self.num_envs, self.num_dof),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        for i in range(self.num_dof):
            name = self.dof_names[i]
            self.default_dof_pos[:, i] = self.cfg.init_state.default_joint_angles[name]
        self.common_step_counter = 0

        # Controller buffers
        self.pd_target = torch.zeros(
            (self.num_envs, self.num_actions),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.torque = torch.zeros(
            (self.num_envs, self.num_actions),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.p_gain = torch.zeros(
            (self.num_envs, self.num_actions),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.d_gain = torch.zeros(
            (self.num_envs, self.num_actions),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        for i in range(self.num_dof):
            name = self.dof_names[i]
            self.p_gain[:, i] = self.cfg.control.stiffness[name]
            self.d_gain[:, i] = self.cfg.control.damping[name]
        self.action = torch.zeros(
            (self.num_envs, self.num_actions),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.clip_actions = self.cfg.normalization.clip_actions
        self.clip_observations = self.cfg.normalization.clip_observations

        # Random PD gains
        if self.cfg.domain_rand.enable_random_pd:
            p_ratio_range = self.cfg.domain_rand.random_p_ratio_range
            d_ratio_range = self.cfg.domain_rand.random_d_ratio_range

            self.p_gain *= (p_ratio_range[1] - p_ratio_range[0]) * torch.rand_like(
                self.p_gain, device=self.device, dtype=torch.float, requires_grad=False
            ) + p_ratio_range[0]
            self.d_gain *= (d_ratio_range[1] - d_ratio_range[0]) * torch.rand_like(
                self.d_gain, device=self.device, dtype=torch.float, requires_grad=False
            ) + d_ratio_range[0]

        # Viewer flags
        self.runtime_plot_flag = False
        self.runtime_log_flag = False
        self.tracking_mode_flag = False
        self.debug_view_flag = False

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

    def _create_sim(self):
        """
        Create the simulation environment.
        """
        self.up_axis_idx = 2  # z
        self.sim = self.gym.create_sim(
            self.sim_device_id,
            self.graphics_device_id,
            self.physics_engine,
            self.sim_params,
        )

        if self.cfg.terrain.mesh_type == "plane":
            self._create_ground_plane()
        elif self.cfg.terrain.mesh_type == "heightfield":
            self._create_heightfield()
        elif self.cfg.terrain.mesh_type == "trimesh":
            self._create_trimesh()
        else:
            raise ValueError(
                "Unsupported terrain mesh type: {}".format(self.cfg.terrain.mesh_type)
            )

    def _create_envs(self):
        """
        Create environments and actors.
        """

        # Get init state
        base_init_state_list = (
            self.cfg.init_state.pos
            + self.cfg.init_state.rot
            + self.cfg.init_state.lin_vel
            + self.cfg.init_state.ang_vel
        )
        self.base_init_state = torch_utils.to_torch(
            base_init_state_list, device=self.device, dtype=torch.float
        )
        start_pose = gymapi.Transform()

        self._get_env_origins()
        env_lower = gymapi.Vec3(0.0, 0.0, 0.0)
        env_upper = gymapi.Vec3(0.0, 0.0, 0.0)

        # Domain randomization buffer
        self.env_frictions = torch.zeros(
            (self.num_envs, 1), device=self.device, dtype=torch.float
        )
        self.body_mass = torch.zeros(
            (self.num_envs, 1), device=self.device, dtype=torch.float
        )
        self.com_displacements = torch.zeros(
            (self.num_envs, 3),
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )

        # Create envs
        self.actor_handles = []
        self.envs = []

        for i in range(self.num_envs):
            env_handle = self.gym.create_env(
                self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs))
            )
            pos = self.env_origins[i].clone()
            start_pose.p = gymapi.Vec3(*pos)

            # Handle rigid shape properties
            rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(
                self.robot_asset
            )
            rigid_shape_props = self._process_rigid_shape_props(
                rigid_shape_props_asset, i
            )
            self.gym.set_asset_rigid_shape_properties(
                self.robot_asset, rigid_shape_props
            )

            actor_handle = self.gym.create_actor(
                env_handle,
                self.robot_asset,
                start_pose,
                self.cfg.asset.name,
                i,
                self.cfg.asset.self_collisions,
                0,
            )

            # # Handle rigid shape properties
            # rigid_shape_props = self.gym.get_actor_rigid_shape_properties(
            #     env_handle, actor_handle
            # )
            # rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props, i)
            # self.gym.set_actor_rigid_shape_properties(
            #     env_handle, actor_handle, rigid_shape_props
            # )

            # Handle dof properties
            dof_props = self.gym.get_actor_dof_properties(env_handle, actor_handle)
            dof_props = self._process_dof_props(dof_props, i)
            self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)

            # Handle rigid body properties
            body_props = self.gym.get_actor_rigid_body_properties(
                env_handle, actor_handle
            )
            body_props = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(
                env_handle, actor_handle, body_props, recomputeInertia=True
            )

            # Handle color
            self._process_actor_color(env_handle, actor_handle)

            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)

    def _init_viewer(self):
        self.enable_viewer_sync = True
        self.viewer = None
        self.view_robot_idx = 0
        self.lookat_vec = torch.tensor(
            [-0, 2, 1], requires_grad=False, device=self.device
        )

        if self.headless is False:
            self.viewer = self.gym.create_viewer(self.sim, gymapi.CameraProperties())
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_V, "viewer_sync"
            )
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_M, "record_data"
            )
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_P, "plot_data"
            )
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_T, "tracking_mode"
            )
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_B, "debug_view"
            )
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_LEFT_BRACKET, "prev_id"
            )
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_RIGHT_BRACKET, "next_id"
            )

            self._set_camera(self.cfg.viewer.pos, self.cfg.viewer.lookat)

    def _prepare_rewards(self):
        self.reward_functions = []
        self.reward_names = []
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale == 0:
                self.reward_scales.pop(key)
            else:
                self.reward_scales[key] *= self.dt
        for name, scale in self.reward_scales.items():
            if name == "termination":
                continue
            self.reward_names.append(name)
            name = "_reward_" + name
            self.reward_functions.append(getattr(self, name))

        self.episode_rew_sums = {
            name: torch.zeros(
                self.num_envs,
                device=self.device,
                dtype=torch.float,
                requires_grad=False,
            )
            for name in self.reward_scales.keys()
        }

    def _set_seed(self):
        if self.cfg.args.seed == -1:
            self.cfg.args.seed = np.random.randint(0, 10000)
        print("Setting seed: {}".format(self.cfg.args.seed))

        random.seed(self.cfg.args.seed)
        np.random.seed(self.cfg.args.seed)
        torch.manual_seed(self.cfg.args.seed)
        os.environ["PYTHONHASHSEED"] = str(self.cfg.args.seed)
        torch.cuda.manual_seed(self.cfg.args.seed)
        torch.cuda.manual_seed_all(self.cfg.args.seed)

    def _get_rigid_body_indices(self):
        """
        Get indices of crucial links for reward computation, termination checking, etc.
        """
        feet_names = [s for s in self.body_names if self.cfg.asset.foot_name in s]
        knee_names = [s for s in self.body_names if self.cfg.asset.knee_name in s]
        penalized_contact_names = [
            s
            for s in self.body_names
            for name in self.cfg.asset.penalize_contacts_on
            if name in s
        ]
        termination_contact_names = [
            s
            for s in self.body_names
            for name in self.cfg.asset.terminate_after_contact_on
            if name in s
        ]

        self.feet_indices = torch.zeros(
            len(feet_names), dtype=torch.long, device=self.device, requires_grad=False
        )
        for i in range(len(feet_names)):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(
                self.envs[0], self.actor_handles[0], feet_names[i]
            )
        self.knee_indices = torch.zeros(
            len(knee_names), dtype=torch.long, device=self.device, requires_grad=False
        )
        for i in range(len(knee_names)):
            self.knee_indices[i] = self.gym.find_actor_rigid_body_handle(
                self.envs[0], self.actor_handles[0], knee_names[i]
            )
        self.penalised_contact_indices = torch.zeros(
            len(penalized_contact_names),
            dtype=torch.long,
            device=self.device,
            requires_grad=False,
        )
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(
                self.envs[0], self.actor_handles[0], penalized_contact_names[i]
            )

        self.termination_contact_indices = torch.zeros(
            len(termination_contact_names),
            dtype=torch.long,
            device=self.device,
            requires_grad=False,
        )
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(
                self.envs[0], self.actor_handles[0], termination_contact_names[i]
            )

        print(self.body_names)
        print(self.dof_names)

    """
    Function to help initializing. Domain randomization.
    """

    def _get_env_origins(self):
        self.env_origins = torch.zeros(
            (self.num_envs, 3),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        if self.cfg.terrain.mesh_type == "plane":
            num_cols = np.floor(np.sqrt(self.num_envs))
            num_rows = np.ceil(self.num_envs / num_cols)
            xx, yy = torch.meshgrid(
                torch.arange(num_rows), torch.arange(num_cols), indexing="ij"
            )
            spacing = self.cfg.env.env_spacing
            self.env_origins[:, 0] = spacing * xx.flatten()[: self.num_envs]
            self.env_origins[:, 1] = spacing * yy.flatten()[: self.num_envs]
        elif self.cfg.terrain.mesh_type in ["heightfield", "trimesh"]:
            max_init_level = self.terrain.num_rows - 1
            if self.cfg.curriculum.enable_terrain_curriculum:
                max_init_level = self.cfg.curriculum.cur_terrain.max_init_terrain_level
            self.terrain_levels = torch.randint(
                0, max_init_level + 1, (self.num_envs,), device=self.device
            )
            self.terrain_types = (
                torch.div(
                    torch.arange(self.num_envs, device=self.device),
                    (self.num_envs / self.terrain.num_cols),
                    rounding_mode="floor",
                )
                .long()
                .to(self.device)
            )
            self.max_terrain_level = self.terrain.num_rows
            self.terrain_origins = (
                torch.from_numpy(self.terrain.env_origins)
                .to(self.device)
                .to(torch.float)
            )

            self.env_origins[:] = self.terrain_origins[
                self.terrain_levels, self.terrain_types
            ]

    def _load_asset(self):
        # Load and process robot asset
        asset_path = self.cfg.asset.file
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        # Set asset options
        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints
        asset_options.replace_cylinder_with_capsule = (
            self.cfg.asset.replace_cylinder_with_capsule
        )
        asset_options.flip_visual_attachments = self.cfg.asset.flip_visual_attachments
        asset_options.fix_base_link = self.cfg.asset.fix_base_link
        asset_options.density = self.cfg.asset.density
        asset_options.angular_damping = self.cfg.asset.angular_damping
        asset_options.linear_damping = self.cfg.asset.linear_damping
        asset_options.max_angular_velocity = self.cfg.asset.max_angular_velocity
        asset_options.max_linear_velocity = self.cfg.asset.max_linear_velocity
        asset_options.armature = self.cfg.asset.armature
        asset_options.thickness = self.cfg.asset.thickness
        asset_options.disable_gravity = self.cfg.asset.disable_gravity

        self.robot_asset = self.gym.load_asset(
            self.sim, asset_root, asset_file, asset_options
        )
        self.num_dof = self.gym.get_asset_dof_count(self.robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(self.robot_asset)
        self.body_names = self.gym.get_asset_rigid_body_names(self.robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(self.robot_asset)

    def _process_dof_props(self, props, env_id):
        # Get position limit
        if env_id == 0:
            self.dof_pos_limit = torch.zeros(
                (self.num_dof, 2),
                device=self.device,
                dtype=torch.float,
                requires_grad=False,
            )
            self.dof_vel_limit = torch.zeros(
                self.num_dof,
                device=self.device,
                dtype=torch.float,
                requires_grad=False,
            )
            self.torque_limit = torch.zeros(
                self.num_dof,
                device=self.device,
                dtype=torch.float,
                requires_grad=False,
            )
            for i in range(self.num_dof):
                self.dof_pos_limit[i, 0] = (
                    props["lower"][i].item() * self.cfg.safety.pos_limit
                )
                self.dof_pos_limit[i, 1] = (
                    props["upper"][i].item() * self.cfg.safety.pos_limit
                )
                self.dof_vel_limit[i] = (
                    props["velocity"][i].item() * self.cfg.safety.vel_limit
                )
                self.torque_limit[i] = (
                    props["effort"][i].item() * self.cfg.safety.torque_limit
                )

        return props

    def _process_rigid_shape_props(self, props, env_id):
        # Domain randomization
        if self.cfg.domain_rand.enable_random_friction:
            rng = self.cfg.domain_rand.friction_range
            friction = np.random.uniform(rng[0], rng[1])
            for i in range(len(props)):
                props[i].friction = friction
        self.env_frictions[env_id] = props[0].friction

        return props

    def _process_rigid_body_props(self, props, env_id):
        # Domain randomization
        # Random base mass
        if hasattr(self.cfg.domain_rand, "base_name"):
            base_idx = self.body_names.index(self.cfg.domain_rand.base_name)
        else:
            base_idx = 0
        if self.cfg.domain_rand.enable_random_base_mass:
            rng = self.cfg.domain_rand.added_base_mass_range
            props[base_idx].mass += np.random.uniform(rng[0], rng[1])
        self.body_mass[env_id] = props[base_idx].mass

        # Random base com displacement
        if self.cfg.domain_rand.enable_random_base_com:
            comx_displacement, comy_displacement, comz_displacement = (
                self.cfg.domain_rand.base_com_displacement_range
            )
            props[base_idx].com += gymapi.Vec3(
                np.random.uniform(comx_displacement[0], comx_displacement[1]),
                np.random.uniform(comy_displacement[0], comy_displacement[1]),
                np.random.uniform(comz_displacement[0], comz_displacement[1]),
            )
        self.com_displacements[env_id, :] = torch.tensor(
            [props[base_idx].com.x, props[base_idx].com.y, props[base_idx].com.z],
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )

        return props

    def _process_actor_color(self, env_handle, actor_handle):
        self.gym.set_rigid_body_color(
            env_handle,
            actor_handle,
            0,
            gymapi.MESH_VISUAL_AND_COLLISION,
            gymapi.Vec3(0.99, 0.3, 0.2),
        )
        self.gym.set_rigid_body_color(
            env_handle,
            actor_handle,
            1,
            gymapi.MESH_VISUAL_AND_COLLISION,
            gymapi.Vec3(0.50, 0.3, 0.2),
        )
        for i in range(2, 2 + 4):
            self.gym.set_rigid_body_color(
                env_handle,
                actor_handle,
                i,
                gymapi.MESH_VISUAL_AND_COLLISION,
                gymapi.Vec3(0.2, 0.8, 0.2),
            )
        for i in range(8, self.num_bodies - 2):
            self.gym.set_rigid_body_color(
                env_handle,
                actor_handle,
                i,
                gymapi.MESH_VISUAL_AND_COLLISION,
                gymapi.Vec3(0.2, 0.2, 0.8),
            )
        for i in [6, 7]:
            self.gym.set_rigid_body_color(
                env_handle,
                actor_handle,
                i,
                gymapi.MESH_VISUAL_AND_COLLISION,
                gymapi.Vec3(0.8, 0.2, 0.8),
            )
        for i in [12, 13]:
            self.gym.set_rigid_body_color(
                env_handle,
                actor_handle,
                i,
                gymapi.MESH_VISUAL_AND_COLLISION,
                gymapi.Vec3(0.2, 0.8, 0.99),
            )

    def _get_noise_scale_vec(self):
        self.noise_level = self.cfg.domain_rand.noise_level

        noise_scales = self.cfg.domain_rand.noise_scales
        if self.cfg.domain_rand.enable_observer_noise:
            # self.propr_obs_noise_scale[5:18] = (
            #     noise_scales.dof_pos * self.obs_scales.dof_pos
            # )
            # self.propr_obs_noise_scale[18:31] = (
            #     noise_scales.dof_vel * self.obs_scales.dof_vel
            # )
            # self.propr_obs_noise_scale[31:44] = 0.0
            # self.propr_obs_noise_scale[44:47] = (
            #     noise_scales.ang_vel * self.obs_scales.ang_vel
            # )
            # self.propr_obs_noise_scale[47:50] = (
            #     noise_scales.gravity * self.obs_scales.gravity
            # )
            # self.extero_obs_noise_scale = (
            #     self.obs_scales.height_measurements
            #     * self.obs_scales.height_measurements
            # )
            start = 5
            end = start + self.num_actions

            self.propr_obs_noise_scale[start:end] = (
                noise_scales.dof_pos * self.obs_scales.dof_pos
            )

            start = end
            end = start + self.num_actions

            self.propr_obs_noise_scale[start:end] = (
                noise_scales.dof_vel * self.obs_scales.dof_vel
            )

            # action
            start = end
            end = start + self.num_actions
            self.propr_obs_noise_scale[start:end] = 0.0

            # base ang vel
            self.propr_obs_noise_scale[end:end+3] = (
                noise_scales.ang_vel * self.obs_scales.ang_vel
            )

            # gravity
            self.propr_obs_noise_scale[end+3:end+6] = (
                noise_scales.gravity * self.obs_scales.gravity
            )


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
    Visualization functions.
    """

    def _render(self):
        if self.viewer:
            if self.gym.query_viewer_has_closed(self.viewer):
                sys.exit()

            for event in self.gym.query_viewer_action_events(self.viewer):
                if event.action == "viewer_sync" and event.value > 0:
                    self.enable_viewer_sync = not self.enable_viewer_sync
                elif event.action == "record_data" and event.value > 0:
                    if self.runtime_log_flag:
                        print("Saving runtime log...")
                        self._save_runtime_log()
                    else:
                        print("Starting runtime log...")
                    self.runtime_log_flag = not self.runtime_log_flag
                elif event.action == "plot_data" and event.value > 0:
                    if self.runtime_plot_flag:
                        self._plot_runtime_data()
                    else:
                        print("Starting runtime log...")
                    self.runtime_plot_flag = not self.runtime_plot_flag
                elif event.action == "tracking_mode" and event.value > 0:
                    if self.tracking_mode_flag:
                        self.tracking_mode_flag = False
                        print("Tracking mode enabled, viewer sync disabled.")
                    else:
                        self.tracking_mode_flag = True
                        print("Tracking mode disabled, viewer sync enabled.")
                elif event.action == "debug_view" and event.value > 0:
                    if self.debug_view_flag:
                        self.gym.clear_lines(self.viewer)
                        self.debug_view_flag = False
                        print("Debug view disabled.")
                    else:
                        self.debug_view_flag = True
                        print("Debug view enabled.")
                elif event.action == "prev_id" and event.value > 0:
                    if self.view_robot_idx > 0:
                        self.view_robot_idx -= 1
                    else:
                        self.view_robot_idx = self.num_envs - 1
                    print(f"Viewing robot {self.view_robot_idx}.")
                elif event.action == "next_id" and event.value > 0:
                    if self.view_robot_idx < self.num_envs - 1:
                        self.view_robot_idx += 1
                    else:
                        self.view_robot_idx = 0
                    print(f"Viewing robot {self.view_robot_idx}.")

            if self.runtime_log_flag:
                self._runtime_log_step()

            if self.runtime_plot_flag:
                self._runtime_plot_step()

            if self.debug_view_flag:
                self._debug_view()

            if self.enable_viewer_sync:
                if self.tracking_mode_flag:
                    look_at_pos = self.root_state[self.view_robot_idx, :3].clone()
                    p = self.gym.get_viewer_camera_transform(self.viewer, None).p
                    cam_trans = torch.tensor(
                        [p.x, p.y, p.z], requires_grad=False, device=self.device
                    )
                    look_at_pos = self.root_state[self.view_robot_idx, :3].clone()
                    self.lookat_vec = (
                        (cam_trans - look_at_pos)
                        / torch.norm(cam_trans - look_at_pos)
                        * 3.0
                    )
                    cam_pos = look_at_pos + self.lookat_vec
                    self._set_camera(cam_pos, look_at_pos)

                self.gym.step_graphics(self.sim)
                self.gym.draw_viewer(self.viewer, self.sim, True)
            else:
                self.gym.poll_viewer_events(self.viewer)

    def _debug_view(self):
        """
        Implemented in derived classes.
        """
        pass

    def _set_camera(self, pos, lookat):
        cam_pos = gymapi.Vec3(*pos)
        cam_target = gymapi.Vec3(*lookat)
        self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

    """
    Terrain functions.
    """

    def _create_ground_plane(self):
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = self.cfg.terrain.static_friction
        plane_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        plane_params.restitution = self.cfg.terrain.restitution
        self.gym.add_ground(self.sim, plane_params)

    def _create_heightfield(self):
        self.terrain = utils.TerrainGenerator(self.cfg)
        hf_params = gymapi.HeightFieldParams()
        hf_params.column_scale = self.cfg.terrain.horizontal_scale
        hf_params.row_scale = self.cfg.terrain.horizontal_scale
        hf_params.vertical_scale = self.cfg.terrain.vertical_scale
        hf_params.nbRows = self.terrain.tot_rows
        hf_params.nbColumns = self.terrain.tot_cols
        hf_params.transform.p.x = -self.cfg.terrain.border_size
        hf_params.transform.p.y = -self.cfg.terrain.border_size
        hf_params.transform.p.z = 0.0
        hf_params.static_friction = self.cfg.terrain.static_friction
        hf_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        hf_params.restitution = self.cfg.terrain.restitution

        # height_samples for heightfield need to be transposed
        self.gym.add_heightfield(
            self.sim,
            self.terrain.height_field_raw.transpose(1, 0).flatten(),
            hf_params,
        )
        # Height map for the whole environment, biased by the terrain origin
        self.height_samples = torch.tensor(
            self.terrain.height_field_raw, device=self.device
        ).view(self.terrain.tot_rows, self.terrain.tot_cols)
        self.gait_allowed_field = torch.tensor(
            self.terrain.gait_allowed_field, device=self.device
        ).view(self.terrain.tot_rows, self.terrain.tot_cols)

    def _create_trimesh(self):
        self.terrain = utils.TerrainGenerator(self.cfg)
        tm_params = gymapi.TriangleMeshParams()
        tm_params.nb_vertices = self.terrain.vertices.shape[0]
        tm_params.nb_triangles = self.terrain.triangles.shape[0]
        tm_params.transform.p.x = -self.cfg.terrain.border_size
        tm_params.transform.p.y = -self.cfg.terrain.border_size
        tm_params.transform.p.z = 0.0
        tm_params.static_friction = self.cfg.terrain.static_friction
        tm_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        tm_params.restitution = self.cfg.terrain.restitution

        self.gym.add_triangle_mesh(
            self.sim,
            self.terrain.vertices.flatten(order="C"),
            self.terrain.triangles.flatten(order="C"),
            tm_params,
        )
        # Height map for the whole environment, biased by the terrain origin, in z-pixel coordinates
        self.height_samples = torch.tensor(
            self.terrain.height_field_raw, device=self.device
        ).view(self.terrain.tot_rows, self.terrain.tot_cols)

    """
    Functions processing the simulation.
    """

    def _reset_idx(self, env_ids=[], all_envs=False):
        if all_envs:
            env_ids = torch.arange(
                self.num_envs,
                device=self.device,
                dtype=torch.long,
                requires_grad=False,
            )

        if len(env_ids) == 0:
            return

        if (
            self.cfg.terrain.mesh_type in ["heightfield", "trimesh"]
            and self.cfg.curriculum.enable_terrain_curriculum
        ):
            self._update_terrain_curriculum(env_ids)

        # TODO: Terrain curriculum, command curriculum, reward curriculum
        env_ids_int32 = env_ids.to(dtype=torch.int32)

        # Reset DoFs
        self.dof_pos[env_ids] = self.default_dof_pos[env_ids] + (
            self.cfg.init_state.init_joint_bias_scale
            * 2
            * torch.rand(
                (len(env_ids), self.num_dof),
                device=self.device,
            )
            - self.cfg.init_state.init_joint_bias_scale
        )
        self.dof_vel[env_ids] = 0.0
        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

        # Reset root state
        self.root_state[env_ids] = self.base_init_state
        self.root_state[env_ids, :3] += self.env_origins[env_ids]
        if self.cfg.terrain.mesh_type in ["heightfield", "trimesh"]:
            self.root_state[env_ids, :2] += (
                2.0
                * torch.rand(
                    (len(env_ids), 2),
                    device=self.device,
                    dtype=torch.float,
                    requires_grad=False,
                )
                - 1.0
            )
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_state),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

        # Reset buffers
        self._reset_callback(env_ids)

        self.action[env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1

        # Fill extras
        self.extra["episode"] = {}
        for key in self.episode_rew_sums.keys():
            self.extra["episode"]["rew_" + key] = (
                torch.mean(self.episode_rew_sums[key][env_ids])
                / self.max_episode_length_sec
            )
            self.episode_rew_sums[key][env_ids] = 0.0
        if self.cfg.env.send_timeouts:
            self.extra["time_outs"] = self.time_out_buf
        # TODO: Terrain curriculum, command curriculum, reward curriculum

        # Reset gravity
        self.base_quat[env_ids] = self.root_state[env_ids, 3:7]
        self.base_euler_xyz[env_ids] = utils.get_euler_xyz_tensor(
            self.base_quat[env_ids]
        )
        self.projected_gravity[env_ids] = torch_utils.quat_rotate_inverse(
            self.base_quat[env_ids], self.gravity_vec[env_ids]
        )

        # Remeber to reset the observation history buffers, which is outside the RL environment in neobot.

    def _compute_observations(self):
        # zzy arm
            # action used in obs: make it consistent with execution
        action_obs = self.action.clone()
        action_obs[:, self.arm_dof_idx] = self.ref_action[:, self.arm_dof_idx]
        # zzy arm
        self.privileged_obs_buf[:] = torch.cat(
            (
                self.sin_pos.unsqueeze(1),  # 1
                self.cos_pos.unsqueeze(1),  # 1
                self.commands * self.commands_scale,  # 3
                self.q * self.obs_scales.dof_pos,  # 21
                self.q_dot * self.obs_scales.dof_vel,  # 21
                # zzy arm
                # self.action,  # 21
                action_obs,
                # zzy arm
                # diff,  # 21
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
                self.q * self.obs_scales.dof_pos,  # 21
                self.q_dot * self.obs_scales.dof_vel,  # 21
                # zzy arm
                # self.action,  # 21
                action_obs,
                # zzy arm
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

    def _check_termination(self):
        self.reset_buf = torch.any(
            torch.norm(
                self.contact_force[:, self.termination_contact_indices, :], dim=2
            )
            > 1.0,
            dim=1,
        )
        self.time_out_buf = self.episode_length_buf > self.max_episode_length_steps
        # self.reset_buf = torch.logical_or(self.reset_buf, self.time_out_buf)
        self.reset_buf |= self.time_out_buf

    def _compute_reward(self):
        self.rew_buf[:] = 0.0
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            # if "disabled" in name:
            #     if not hasattr(self, "debug_flat"):
            #         self.debug_flat = True
            #         self.debug_count = 0
            #         self.debug_rew = 0
            #     self.debug_count += 1
            #     robot_index = 0
            #     self.debug_rew += rew[robot_index].item()
            #     print(self.debug_rew / self.debug_count * 100)
            self.rew_buf += rew
            self.episode_rew_sums[name] += rew
        if self.cfg.reward.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.0)
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_rew_sums["termination"] += rew

    def _step_callback(self):
        """
        This is to do some processing within each step to update buffers for reward and observation computation, implemented in the derived class.
        """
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

        #zzy arm 0228
        # zzy arm 0228
        cmd_norm = torch.norm(self.commands[:, :3], dim=1)
        arm_idle = cmd_norm < (self.stand_threshold * 0.7)

        # 触发 freeze
        self.arm_freeze_cnt[arm_idle] = self.arm_freeze_steps

        # 递减一次（只减一次）
        self.arm_freeze_cnt -= 1
        self.arm_freeze_cnt.clamp_(min=0)
        # zzy arm 0228
        #zzy arm 0228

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
        """
        This is to update some buffers like last_action, etc.
        """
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
        # zzy arm
        self.phase_length_buf[env_ids] = 0
        self.traj_phase[env_ids] = 0.0
        self.ref_action[env_ids] = 0.0
        self.ref_dof_pos[env_ids] = self.default_dof_pos[env_ids]
        self.arm_freeze_cnt[env_ids] = self.arm_freeze_steps
        # zzy arm

    def _reward_termination(self):
        return self.reset_buf * ~self.time_out_buf

    def _runtime_log_step(self):
        if not hasattr(self, "csv_logger"):
            import importlib
            import neobot.env.beta.beta_logger as beta_logger_module

            # Force reload
            importlib.reload(beta_logger_module)
            from .beta_21dof_logger import CsvLogger

            self.csv_logger = CsvLogger(self)
        self.csv_logger.log()

    def _runtime_plot_step(self):
        if not hasattr(self, "plotter"):
            import importlib
            import neobot.env.beta.beta_logger as beta_plotter_module

            # Force reload
            importlib.reload(beta_plotter_module)
            from .beta_21dof_logger import Plotter

            self.plotter = Plotter(self)

        self.plotter.update()

    def _save_runtime_log(self):
        if hasattr(self, "csv_logger"):
            self.csv_logger.close()
            print("Saving runtime log to", self.cfg.debug.debug_log_path)
            delattr(self, "csv_logger")

    def _plot_runtime_data(self):
        if hasattr(self, "plotter"):
            self.plotter.close()
            # print("Closing plotter")
            delattr(self, "plotter")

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
        
        # zzy arm 0228
        self.traj_phase[self.stand_command] = 0
        # zzy arm 0228
        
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
            self.ref_action[
                self.stance_mask[:, 0],
                self.cfg.asset.left_leg_idx_range[
                    0
                ] : self.cfg.asset.left_leg_idx_range[1],
            ] = 0.0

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
            self.ref_action[
                self.stance_mask[:, 1],
                self.cfg.asset.right_leg_idx_range[
                    0
                ] : self.cfg.asset.right_leg_idx_range[1],
            ] = 0.0

            #zzy arm 
            cmd_xy = torch.norm(self.commands[:, 0:2], dim=1)
            cmd_yaw = torch.abs(self.commands[:, 2])
            speed_gate = torch.clamp(cmd_xy / 0.8, 0.0, 1.0)
            yaw_gate   = torch.clamp(cmd_yaw / 0.8, 0.0, 1.0)
            gate = torch.clamp(speed_gate + 0.3 * yaw_gate, 0.0, 1.0)

            arm_sin = self.sin_pos  # 直接用腿相位

            A_sh = 0.35 * gate
            A_el = 0.20 * gate
            A_roll = 0.10 * gate

            # 对侧摆臂：左臂=-sin，右臂=+sin（避免顺拐）
            self.ref_action[:, self.l_shoulder_pitch_idx] = -A_sh * arm_sin
            self.ref_action[:, self.r_shoulder_pitch_idx] =  A_sh * arm_sin

            # roll 给一点反向（更自然）
            self.ref_action[:, self.l_shoulder_roll_idx]  =  A_roll * arm_sin
            self.ref_action[:, self.r_shoulder_roll_idx]  = -A_roll * arm_sin

            # 肘：随动弯曲
            self.ref_action[:, self.l_elbow_idx] = A_el * torch.abs(arm_sin)
            self.ref_action[:, self.r_elbow_idx] = A_el * torch.abs(arm_sin)

            #zzy arm 

            self.ref_dof_pos[:] = self.ref_action + self.default_dof_pos
            self.ref_action /= self.cfg.control.action_scale

            self.target_feet_height[:, 0] = (
                phase_value * self.cfg.gait.target_feet_height
            )
            self.target_feet_height[:, 1] = (
                phase_value * self.cfg.gait.target_feet_height
            )
            self.target_feet_height *= ~self.stance_mask

        # print("cmd:", self.commands[0])
        # print("freeze_cnt:", self.arm_freeze_cnt[0])
        # print("ref_diff:",
        #     self.ref_dof_pos[0, self.arm_dof_idx]
        #     - self.default_dof_pos[0, self.arm_dof_idx])
            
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

    def _reward_waist(self):
        roll_diff = (
            self.dof_pos[:, self.waist_idx] - self.default_dof_pos[:, self.waist_idx]
        )
        roll_norm = torch.abs(roll_diff)
        return torch.exp(-roll_norm * 100) - 1.0 * roll_norm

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
