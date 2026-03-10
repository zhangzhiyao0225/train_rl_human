from .ppo.runner import OnPolicyRunner as PPORunner
from .msl.runner import OnPolicyRunner as MSLRunner

from neobot.env.vec_env import VecEnv
import neobot.env as env
from neobot import NEOBOT_ROOT_DIR

from neobot.utils.task_manager import task_manager

task_manager.register_task(
    name="alpha",
    env=env.NeobotAlpha,
    env_cfg=env.AlphaEnvConfig,
    algo_cfg=env.AlphaAlgoConfig,
    runner=PPORunner,
    save_files=[
        f"{NEOBOT_ROOT_DIR}/neobot/env/neobot_base.py",
        f"{NEOBOT_ROOT_DIR}/neobot/env/alpha/alpha_env.py",
        f"{NEOBOT_ROOT_DIR}/neobot/env/alpha/alpha_config.py",
    ],
)

task_manager.register_task(
    name="alpha_msl",
    env=env.NeobotAlpha,
    env_cfg=env.AlphaMslEnvConfig,
    algo_cfg=env.AlphaMslAlgoConfig,
    runner=MSLRunner,
    save_files=[
        f"{NEOBOT_ROOT_DIR}/neobot/env/neobot_base.py",
        f"{NEOBOT_ROOT_DIR}/neobot/env/alpha/alpha_env.py",
        f"{NEOBOT_ROOT_DIR}/neobot/env/alpha/alpha_msl_config.py",
    ],
)

task_manager.register_task(
    name="alpha_msl_efc",
    env=env.NeobotAlpha,
    env_cfg=env.AlphaMslEfcEnvConfig,
    algo_cfg=env.AlphaMslEfcAlgoConfig,
    runner=MSLRunner,
    save_files=[
        f"{NEOBOT_ROOT_DIR}/neobot/env/neobot_base.py",
        f"{NEOBOT_ROOT_DIR}/neobot/env/alpha/alpha_env.py",
        f"{NEOBOT_ROOT_DIR}/neobot/env/alpha/alpha_msl_efc_config.py",
    ],
)

task_manager.register_task(
    name="beta",
    env=env.NeobotBeta,
    env_cfg=env.BetaEnvConfig,
    algo_cfg=env.BetaAlgoConfig,
    runner=PPORunner,
    save_files=[
        f"{NEOBOT_ROOT_DIR}/neobot/env/neobot_base.py",
        f"{NEOBOT_ROOT_DIR}/neobot/env/beta/beta_env.py",
        f"{NEOBOT_ROOT_DIR}/neobot/env/beta/beta_config.py",
    ],
)


task_manager.register_task(
    name="beta_msl",
    env=env.NeobotBeta,
    env_cfg=env.BetaMslEnvConfig,
    algo_cfg=env.BetaMslAlgoConfig,
    runner=MSLRunner,
    save_files=[
        f"{NEOBOT_ROOT_DIR}/neobot/env/neobot_base.py",
        f"{NEOBOT_ROOT_DIR}/neobot/env/beta/beta_env.py",
        f"{NEOBOT_ROOT_DIR}/neobot/env/beta/beta_msl_config.py",
    ],
)

task_manager.register_task(
    name="beta_msl_efc",
    env=env.NeobotBeta,
    env_cfg=env.BetaMslEfcEnvConfig,
    algo_cfg=env.BetaMslEfcAlgoConfig,
    runner=MSLRunner,
    save_files=[
        f"{NEOBOT_ROOT_DIR}/neobot/env/neobot_base.py",
        f"{NEOBOT_ROOT_DIR}/neobot/env/beta/beta_env.py",
        f"{NEOBOT_ROOT_DIR}/neobot/env/beta/beta_msl_efc_config.py",
    ],
)

task_manager.register_task(
    name="beta_13dof_msl_efc",
    env=env.NeobotBeta13Dof,
    env_cfg=env.Beta13DofMslEfcEnvConfig,
    algo_cfg=env.Beta13DofMslEfcAlgoConfig,
    runner=MSLRunner,
    save_files=[
        f"{NEOBOT_ROOT_DIR}/neobot/env/beta_13dof/beta_13dof_env.py",
        f"{NEOBOT_ROOT_DIR}/neobot/env/beta_13dof/beta_13dof_msl_efc_config.py",
    ],
)

task_manager.register_task(
    name="beta_21dof_msl_efc",
    env=env.NeobotBeta21Dof,   
    env_cfg=env.Beta21DofMslEfcEnvConfig,
    algo_cfg=env.Beta21DofMslEfcAlgoConfig,
    runner=MSLRunner,
    save_files=[
        f"{NEOBOT_ROOT_DIR}/neobot/env/beta_21dof/beta_21dof_env.py",
        f"{NEOBOT_ROOT_DIR}/neobot/env/beta_21dof/beta_21dof_msl_efc_config.py",
    ],
)
