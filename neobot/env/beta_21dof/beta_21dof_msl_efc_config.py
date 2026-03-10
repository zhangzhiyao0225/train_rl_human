from neobot import NEOBOT_ROOT_DIR
from isaacgym import gymapi
from neobot.utils import init_member_classes
import numpy as np

# BetaEnvConfig
    # 定义：
    # 环境状态维度（obs / action）
    # 机器人结构假设（DoF、关节索引）
    # 控制方式（PD、scale）
    # 奖励函数权重

# domain randomization
class BetaEnvConfig:
    def __init__(self):
        init_member_classes(self)

    class env:
        num_proprioceptive_observations = 74  #actor 网络输入
        num_exteroceptive_observations = 0
        num_privileged_observations = 110   #critic 输入
        num_envs = 4096  # 8192 # 4096
        num_actions = 21 #policy 输出维度 = DoF 数
        episode_length_sec = 24   #reset 时间

        env_spacing = 3.0  # m
        send_timeouts = True

    class reward:
        only_positive_rewards = True
        tracking_sigma = 5.0
        base_height_target = 0.706
        max_contact_force = 800.0

        class scales:
            # reference motion tracking
            ref_joint_pos = 5.6  # [2.6, 5.6]  #强制跟随参考步态（腿）
            # feet_clearance = 1.0  # [0.3, 1.0]
            # feet_height = 2.0
            feet_height_mse = -2.0
            feet_contact_number = 5.0  # [2.0, 5.0]
            # gait
            # feet_air_time = 5.0  # [2.0, 5.0]
            foot_slip = -0.1
            feet_distance = 0.2
            knee_distance = 0.2
            stand_still = 1.5  # [2.5, 1.5]
            # double_fly = -5.0
            # contacttarget_feet_height
            feet_contact_force = -0.01
            contact_low_vel = 1.0  # [5.0, 1.0]
            # feet_vel_rate = -0.5
            # vel tracking
            tracking_lin_vel = 1.8
            tracking_ang_vel = 1.1
            vel_mismatch_exp = 0.5
            low_speed = 0.8
            track_vel_hard = 0.5
            # base pos
            default_joint_pos = 0.5  # 1.0
            hip_yaw_roll = 1.0
            waist = 2.0
            orientation = 1.0  # [2.0, 1.0]
            base_height = 0.2  # 0.2
            base_acc = 0.2
            # feet_rotation = 0.3
            # energy
            action_smoothness = -0.01  # [-1.5, -0.2, -0.01]
            action_rate = -0.01  # [1.0, -0.2, -0.01]
            torques = -1e-6  # [-1e-5, -1e-6]
            ankle_torques = -1e-5  # [-1e-5, 0.0]
            dof_vel = -5e-4  # [-1e-3, -5e-4]
            dof_acc = -1e-7  # [-1e-6, -1e-7]
            collision = -1.0

    class gait:
        double_support_ratio = 0.08
        gait_cycle_time = 0.9  # 0.8  # seconds
        ref_trajectory_type = "sin2"  # "sin", "sin2"
        traj_scale = 0.20  # rad
        traj_scale_ratio = [
            -1.0,
            0.0,
            0.0,
            2.0,
            -1.0,
            0.0,
            -1.0,
            0.0,
            0.0,
            2.0,
            -1.0,
            0.0,
            0.0,
            0.25, 0.0, 0.0, 0.0,
            -0.25, 0.0, 0.0, 0.0,
        ]
        target_feet_height = 0.056
        ankle_to_ground_distance = 0.042
        min_ankle_dist = 0.25
        max_ankle_dist = 1.0
        stand_threshold = 0.05

    class command:
        num_commands = 3
        resampling_time = 8.0
        stand_ratio = 0.2

        class ranges:
            lin_vel_x = [-0.3, 1]
            lin_vel_y = [-0.3, 0.3]
            ang_vel_yaw = [-0.3, 0.3]

    class init_state:
        pos = [0.0, 0.0, 0.80]
        rot = [0.0, 0.0, 0.0, 1.0]
        lin_vel = [0.0, 0.0, 0.0]
        ang_vel = [0.0, 0.0, 0.0]
        init_joint_bias_scale = 0.1
        default_joint_angles = {
            "left_hip_pitch_joint": -0.3,
            "left_hip_roll_joint": 0.0,
            "left_hip_yaw_joint": 0.0,
            "left_knee_joint": 0.6,
            "left_ankle_pitch_joint": -0.3,
            "left_ankle_roll_joint": 0.0,
            "right_hip_pitch_joint": -0.3,
            "right_hip_roll_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "right_knee_joint": 0.6,
            "right_ankle_pitch_joint": -0.3,
            "right_ankle_roll_joint": 0.0,
            "waist_joint": 0.0,
            "left_shoulder_pitch_joint": 0.0,
            "left_shoulder_roll_joint": 0.0,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_pitch_joint": 0.0,
            "right_shoulder_pitch_joint": 0.0,
            "right_shoulder_roll_joint": 0.0,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_pitch_joint": 0.0
        }

    class control:
        decimation = 10

        action_scale = 0.5
        stiffness = {
            "left_hip_pitch_joint": 150,
            "left_hip_roll_joint": 150,
            "left_hip_yaw_joint": 100,
            "left_knee_joint": 150,
            "left_ankle_pitch_joint": 30,
            "left_ankle_roll_joint": 30,
            "right_hip_pitch_joint": 150,
            "right_hip_roll_joint": 150,
            "right_hip_yaw_joint": 100,
            "right_knee_joint": 150,
            "right_ankle_pitch_joint": 30,
            "right_ankle_roll_joint": 30,
            "waist_joint": 200,
            "left_shoulder_pitch_joint": 30,
            "left_shoulder_roll_joint": 20,
            "left_shoulder_yaw_joint": 10,
            "left_elbow_pitch_joint": 10,
            "right_shoulder_pitch_joint": 30,
            "right_shoulder_roll_joint": 20,
            "right_shoulder_yaw_joint": 10,
            "right_elbow_pitch_joint": 10
        }
        damping = {
            "left_hip_pitch_joint": 1.5,
            "left_hip_roll_joint": 1.5,
            "left_hip_yaw_joint": 1.0,
            "left_knee_joint": 1.5,
            "left_ankle_pitch_joint": 1.0,
            "left_ankle_roll_joint": 1.0,
            "right_hip_pitch_joint": 1.5,
            "right_hip_roll_joint": 1.5,
            "right_hip_yaw_joint": 1.0,
            "right_knee_joint": 1.5,
            "right_ankle_pitch_joint": 1.0,
            "right_ankle_roll_joint": 1.0,
            "waist_joint": 2.0,
            "left_shoulder_pitch_joint": 1.0,
            "left_shoulder_roll_joint": 1.0,
            "left_shoulder_yaw_joint": 1.0,
            "left_elbow_pitch_joint": 1.0,
            "right_shoulder_pitch_joint": 1.0,
            "right_shoulder_roll_joint": 1.0,
            "right_shoulder_yaw_joint": 1.0,
            "right_elbow_pitch_joint": 1.0
        }

    class normalization:
        class obs_scales:
            lin_vel = 2.0
            ang_vel = 1.0
            dof_pos = 1.0
            dof_vel = 0.05
            gravity = 1.0
            body_mass = 0.03333  # 1/30
            height_measurements = 5.0

        clip_observations = 18.0
        clip_actions = 18.0

    class asset:
        file = f"{NEOBOT_ROOT_DIR}/resources/robots/efc/urdf/efc_21dof_fake_lim.urdf"
        name = "efc"
        foot_name = "ankle_r"
        knee_name = "knee"

        terminate_after_contact_on = ["waist_link"]
        penalize_contacts_on = ["waist_link"]
        self_collisions = 0  # 0 to enable, 1 to disable
        flip_visual_attachments = False
        replace_cylinder_with_capsule = False
        fix_base_link = False
        disable_gravity = False
        collapse_fixed_joints = True
        default_dof_drive_mode = 3  # 0: none, 1: position, 2: velocity, 3: torque

        density = 0.001
        angular_damping = 0.0
        linear_damping = 0.0
        max_angular_velocity = 1000.0
        max_linear_velocity = 1000.0
        armature = 0.0
        thickness = 0.01

        waist_idx = 12
        hip_p_idx = [0, 6]
        hip_r_idx = [1, 7]
        hip_y_idx = [2, 8]
        knee_idx = [3, 9]
        ankle_p_idx = [4, 10]
        ankle_r_idx = [5, 11]
        left_leg_idx_range = [0, 6]
        right_leg_idx_range = [6, 12]

    class domain_rand:
        # Robot dynamics
        enable_random_friction = True
        # friction_range = [0.4, 0.8]
        friction_range = [0.6, 1.2]

        base_name = "waist_link"
        enable_random_base_mass = True
        added_base_mass_range = [-5.0, 5.0]

        enable_random_base_com = True
        base_com_displacement_range = [[-0.05, 0.05], [-0.05, 0.05], [-0.05, 0.05]]

        # Observer noise
        enable_observer_noise = True
        noise_level = 0.6

        class noise_scales:
            dof_pos = 0.05
            dof_vel = 0.5
            ang_vel = 0.1
            lin_vel = 0.05
            gravity = 0.03
            height_measurements = 0.1

        # Controller noise
        enable_action_delay = True
        action_delay_factor = 0.5

        enable_action_noise = True
        action_noise_std = 0.02

        enable_random_pd = True
        random_p_ratio_range = [0.9, 1.1]
        random_d_ratio_range = [0.9, 1.1]

        # Disturbances
        enable_push_robots = True
        push_intervel_sec = 4.0  # 4.0
        max_push_lin_vel = [0.2, 0.2, 0.1]
        max_push_ang_vel = [0.4, 0.4, 0.4]
        # max_push_lin_vel = [1.0, 1.0, 0.2]
        # max_push_ang_vel = [1.2, 1.2, 1.2]

    class curriculum:
        # TODO: If resume or fine tune is on, turn this off
        # If curriculum is disabled, the last value in the range should be used
        # For instance, if we have 4 curriculum stages, the 5th value can be used as the default value

        enable_terrain_curriculum = True  # False

        class cur_terrain:
            max_init_terrain_level = 0

        # TODO
        enable_command_curriculum = False

        # TODO
        enable_reward_curriculum = False

        class cur_reward:
            reward_curriculum_itrs = [20000, 40000, 15000, 20000]
            curriculum_reward_names = [
                "ref_joint_pos",
            ]

    class viewer:
        ref_env = 0
        pos = [10, 0, 6]
        lookat = [0.0, 0, 0.5]

    class sim:
        """
        This will be passed to IsaacGym
        """

        dt = 0.001
        substeps = 1
        gravity = [0.0, 0.0, -9.81]  # [m/s^2]
        up_axis = 1  # 0 is y, 1 is z

        class physx:
            num_threads = 4  # 10
            solver_type = 1  # 0: pgs, 1: tgs
            num_subscenes = 4
            num_position_iterations = 4
            num_velocity_iterations = 1
            contact_offset = 0.02  # [m]
            rest_offset = 0.0  # [m]
            bounce_threshold_velocity = 0.2  # 0.5 [m/s]
            max_depenetration_velocity = 100.0  # 1.0
            max_gpu_contact_pairs = 2**23  # 2**24 -> needed for 8000 envs and more
            default_buffer_size_multiplier = 5
            contact_collection = (
                1  # 0: never, 1: last sub-step, 2: all sub-steps (default=2)
            )
            # num_threads = 10
            # solver_type = 1  # 0: pgs, 1: tgs
            # num_subscenes = 0
            # num_position_iterations = 4
            # num_velocity_iterations = 1
            # contact_offset = 0.01  # [m]
            # rest_offset = 0.0  # [m]
            # bounce_threshold_velocity = 0.1  # 0.5 [m/s]
            # max_depenetration_velocity = 1.0
            # max_gpu_contact_pairs = 2**23  # 2**24 -> needed for 8000 envs and more
            # default_buffer_size_multiplier = 5
            # contact_collection = (
            #     2  # 0: never, 1: last sub-step, 2: all sub-steps (default=2)
            # )

    class args:
        """
        CLI arguments
        """

        physics_engine = gymapi.SIM_PHYSX
        device = "cuda:0"
        headless = False
        subscenes = 1
        use_gpu = True
        use_gpu_pipeline = True
        seed = -1

    class safety:
        pos_limit = 1.0
        vel_limit = 1.0
        torque_limit = 0.85

    class terrain:
        mesh_type = "plane"  # "plane", "trimesh", "heightfield"
        static_friction = 0.0  # 0.6
        dynamic_friction = 0.0  # 0.6
        restitution = 0.0

        num_rows = 10
        num_cols = 10
        horizontal_scale = 0.1  # m
        vertical_scale = 0.005  # m
        border_size = 25  # m
        slope_threshold = 0.75

        terrain_length = 10.0
        terrain_width = 10.0
        platform_size = 2.5

        terrain_dict = {
            "flat": 0.2,
            "rough flat": 0.2,
            "slope up": 0.2,
            "slope down": 0.2,
            "rough slope up": 0.0,
            "rough slope down": 0.0,
            "stairs up": 0.0,
            "stairs down": 0.0,
            "discrete": 0.2,
            "wave": 0.0,
            "gap": 0.0,
            "pit": 0.0,
        }
        terrain_proportions = list(terrain_dict.values())

        rough_flat_range = [0.005, 0.05]  # meter
        slope_range = [0.01, 0.4]  # rad
        rough_slope_range = [0.005, 0.02]
        stair_width_range = [0.40, 0.40]
        stair_height_range = [0.01, 0.20]
        discrete_height_range = [0.01, 0.05]

        measure_heights = False
        measured_points_x = [i * 0.1 for i in range(-8, 9)]
        measured_points_y = [i * 0.1 for i in range(-5, 6)]
        measured_base_points_x = [i * 0.1 for i in range(-8, 9)]
        measured_base_points_y = [i * 0.1 for i in range(-5, 6)]
        measured_feet_points_x = [i * 0.1 for i in range(-8, 9)]
        measured_feet_points_y = [i * 0.1 for i in range(-5, 6)]

    class debug:
        debug_log_path = f"{NEOBOT_ROOT_DIR}/logs/debug_plot/"

# BetaAlgoConfig
    # 定义：
    # Policy 网络结构
    # PPO 算法参数
    # mirror（左右对称数据增强）
    # runner（训练流程）

class BetaAlgoConfig:
    def __init__(self):
        init_member_classes(self)

    class policy:
        actor_frame_stack = 15  # 15
        actor_input_dim = actor_frame_stack * (
            BetaEnvConfig.env.num_proprioceptive_observations
        )
        actor_hidden_dims = [512, 256, 128]
        actor_activation = "ELU"
        actor_output_dim = BetaEnvConfig.env.num_actions

        critic_frame_stack = 3  # 3
        critic_input_dim = critic_frame_stack * (
            BetaEnvConfig.env.num_privileged_observations
        )
        critic_hidden_dims = [768, 256, 128]
        critic_activation = "ELU"

        init_noise_std = 1.0

    class algorithm:
        # entropy_coef = 0.001
        # learning_rate = 1e-5
        # num_learning_epochs = 2
        # gamma = 0.994
        # lam = 0.9
        # num_mini_batches = 4

        # entropy_coef = 0.005  # 0.001
        entropy_coef = 0.001  # 0.005
        learning_rate = 1e-5  # 1e-5
        num_learning_epochs = 5  # 2
        gamma = 0.995  # 0.994
        lam = 0.95  # 0.9
        num_mini_batches = 4
        min_noise_std = 0.05  # 0.1

        value_loss_coef = 1.0
        use_clipped_value_loss = True
        clip_param = 0.2
        desired_kl = 0.01
        max_grad_norm = 1.0

    # class mirror:
    #     enable = False
    #     obs_signs = np.array(
    #         [1.0 for _ in range(BetaEnvConfig.env.num_proprioceptive_observations)]
    #     )
    #     obs_signs[[0, 1]] = -1.0  # clock
    #     obs_signs[[3, 4]] = -1.0  # command y, yaw
    #     obs_signs[[6, 7, 10, 12, 13, 16, 17]] = -1.0  # q roll, yaw
    #     obs_signs[[19, 20, 23, 25, 26, 29, 30]] = -1.0  # dq roll, yaw
    #     obs_signs[[32, 33, 36, 38, 39, 42, 43]] = -1.0  # last action roll, yaw
    #     obs_signs[[44, 46]] = -1.0  # ang vel x, z
    #     obs_signs[[48]] = -1.0  # projected gravity y

    #     obs_exchange = np.array(
    #         [
    #             *[(5 + i, 11 + i) for i in range(6)],  # q left and right
    #             *[(18 + i, 24 + i) for i in range(6)],  # dq left and right
    #             *[(31 + i, 37 + i) for i in range(6)],  # last action left and right
    #         ]
    #     )

    #     action_signs = np.array([1.0 for _ in range(BetaEnvConfig.env.num_actions)])
    #     action_signs[[1, 2, 5, 7, 8, 11, 12]] = -1.0  # roll, yaw

    #     action_exchange = np.array(
    #         [(0 + i, i + 6) for i in range(6)],  # left and right
    #     )
    class mirror:
        enable = False  # ✅ 先关着，等 21DOF 稳定后再开

        # ===============================
        # Observation sign flip
        # ===============================
        obs_signs = np.ones(
            BetaEnvConfig.env.num_proprioceptive_observations, dtype=np.float32
        )

        # ---- clock / command ----
        obs_signs[[0, 1]] = -1.0              # sin / cos clock
        obs_signs[[3, 4]] = -1.0              # command y, yaw

        # ---- q (dof_pos), 只翻转腿的 roll / yaw ----
        # 左腿: hip_roll(1), hip_yaw(2), ankle_roll(5)
        # 右腿: hip_roll(7), hip_yaw(8), ankle_roll(11)
        obs_signs[[6 + i for i in [1, 2, 5, 7, 8, 11]]] = -1.0
        # ---- dq (dof_vel) ----
        obs_signs[[27 + i for i in [1, 2, 5, 7, 8, 11]]] = -1.0
        # ---- last action ----
        obs_signs[[48 + i for i in [1, 2, 5, 7, 8, 11]]] = -1.0
        # ---- base angular velocity ----
        obs_signs[[68, 70]] = -1.0             # ang vel x, z
        # ---- projected gravity ----
        obs_signs[[72]] = -1.0                 # gravity y
        
        obs_exchange = np.array(
            [
                # q
                *[(5 + i, 11 + i) for i in range(6)],
                # dq
                *[(26 + i, 32 + i) for i in range(6)],
                # last action
                *[(47 + i, 53 + i) for i in range(6)],
            ],
            dtype=np.int32,
        )

        action_signs = np.ones(
            BetaEnvConfig.env.num_actions, dtype=np.float32
        )

        # 只翻转腿的 roll / yaw
        action_signs[[1, 2, 5, 7, 8, 11]] = -1.0

        # 腿左右互换（只 0–11）
        action_exchange = np.array(
            [(0 + i, 6 + i) for i in range(6)],
            dtype=np.int32,
        )

    class env:
        num_envs = BetaEnvConfig.env.num_envs
        device = BetaEnvConfig.args.device

        num_proprioceptive_observations = (
            BetaEnvConfig.env.num_proprioceptive_observations
        )
        num_exteroceptive_observations = (
            BetaEnvConfig.env.num_exteroceptive_observations
        )
        num_privileged_observations = BetaEnvConfig.env.num_privileged_observations
        num_actions = BetaEnvConfig.env.num_actions

    class runner:
        experiment_name = "beta_21dof_msl_efc"
        run_name = ""
        num_steps_per_env = 24
        max_iterations = 20000  # This should be changed via CLI args

        temp_save_interval = 500
        # real_save_interval = 1000

        resume = False

        finetune = False
        finetune_std = 0.15  # 0.3

        load_path = None
        load_run = -1
        checkpoint = -1

        log_dir = f"{NEOBOT_ROOT_DIR}/logs/test"
