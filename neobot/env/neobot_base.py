import sys
import random
import os
import torch
import numpy as np
from isaacgym import gymapi, gymutil, torch_utils, gymtorch
from typing import Tuple, Union

from neobot.env.vec_env import VecEnv
from neobot import utils
from .alpha.alpha_config import AlphaEnvConfig


class NeobotBase(VecEnv):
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
        self._init_viewer()
        self._prepare_rewards()
        self._reset_idx(all_envs=True)
        self._compute_observations()

    def step(
        self, actions: torch.Tensor
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict
    ]:
        # Clip actions
        self.action[:] = torch.clip(actions, -self.clip_actions, self.clip_actions).to(
            self.device
        )
        self._render()

        # Run simulation
        for _ in range(self.cfg.control.decimation):
            self.pd_target = (
                self.action * self.cfg.control.action_scale + self.default_dof_pos
            )
            self.torque = torch.clip(
                (
                    self.p_gain * (self.pd_target - self.dof_pos)
                    - self.d_gain * self.dof_vel
                ),
                -self.torque_limit,
                self.torque_limit,
            )

            self.gym.set_dof_actuation_force_tensor(
                self.sim, gymtorch.unwrap_tensor(self.torque)
            )

            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)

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

    def get_command(self) -> torch.Tensor:
        raise NotImplementedError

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

        # Domain randomization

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
        if self.cfg.domain_rand.enable_random_base_mass:
            rng = self.cfg.domain_rand.added_base_mass_range
            props[0].mass += np.random.uniform(rng[0], rng[1])
        self.body_mass[env_id] = props[0].mass

        # Random base com displacement
        if self.cfg.domain_rand.enable_random_base_com:
            comx_displacement, comy_displacement, comz_displacement = (
                self.cfg.domain_rand.base_com_displacement_range
            )
            props[0].com += gymapi.Vec3(
                np.random.uniform(comx_displacement[0], comx_displacement[1]),
                np.random.uniform(comy_displacement[0], comy_displacement[1]),
                np.random.uniform(comz_displacement[0], comz_displacement[1]),
            )
        self.com_displacements[env_id, :] = torch.tensor(
            [props[0].com.x, props[0].com.y, props[0].com.z],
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
        for i in range(1, 1 + 4):
            self.gym.set_rigid_body_color(
                env_handle,
                actor_handle,
                i,
                gymapi.MESH_VISUAL_AND_COLLISION,
                gymapi.Vec3(0.2, 0.8, 0.2),
            )
        for i in range(7, self.num_bodies - 2):
            self.gym.set_rigid_body_color(
                env_handle,
                actor_handle,
                i,
                gymapi.MESH_VISUAL_AND_COLLISION,
                gymapi.Vec3(0.2, 0.2, 0.8),
            )
        for i in [5, 6]:
            self.gym.set_rigid_body_color(
                env_handle,
                actor_handle,
                i,
                gymapi.MESH_VISUAL_AND_COLLISION,
                gymapi.Vec3(0.8, 0.2, 0.8),
            )
        for i in [11, 12]:
            self.gym.set_rigid_body_color(
                env_handle,
                actor_handle,
                i,
                gymapi.MESH_VISUAL_AND_COLLISION,
                gymapi.Vec3(0.2, 0.8, 0.99),
            )

    def _get_noise_scale_vec(self):
        raise NotImplementedError

    def _update_terrain_curriculum(self, env_ids):
        raise NotImplementedError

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
        raise NotImplementedError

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
        raise NotImplementedError

    def _buffer_update_callback(self):
        """
        This is to update some buffers like last_action, etc.
        """
        raise NotImplementedError

    def _reset_callback(self, env_ids):
        raise NotImplementedError

    def _reward_termination(self):
        return self.reset_buf * ~self.time_out_buf

    def _runtime_log_step(self):
        raise NotImplementedError

    def _runtime_plot_step(self):
        raise NotImplementedError

    def _save_runtime_log(self):
        raise NotImplementedError

    def _plot_runtime_data(self):
        raise NotImplementedError
