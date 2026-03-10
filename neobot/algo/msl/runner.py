import time
import statistics
import os
from typing import Tuple
import torch
from torch.utils.tensorboard.writer import SummaryWriter
from .algo import PPO
from .policy import ActorCritic, Exporter
from neobot.env.vec_env import VecEnv
from neobot.env import BetaMslAlgoConfig
from collections import deque


class ACObserver:
    def __init__(self, cfg: BetaMslAlgoConfig):
        self.cfg = cfg
        self.device = cfg.env.device

        # Observation history
        self.proprioceptive_obs_history = deque(maxlen=cfg.policy.actor_frame_stack)
        for _ in range(cfg.policy.actor_frame_stack):
            self.proprioceptive_obs_history.append(
                torch.zeros(
                    (cfg.env.num_envs, cfg.env.num_proprioceptive_observations),
                    device=self.device,
                    dtype=torch.float,
                    requires_grad=False,
                )
            )
        self.privileged_obs_history = deque(maxlen=cfg.policy.critic_frame_stack)
        for _ in range(cfg.policy.critic_frame_stack):
            self.privileged_obs_history.append(
                torch.zeros(
                    (cfg.env.num_envs, cfg.env.num_privileged_observations),
                    device=self.device,
                    dtype=torch.float,
                    requires_grad=False,
                )
            )
        self.prop_obs_all = torch.zeros(
            (
                cfg.env.num_envs,
                cfg.policy.actor_frame_stack,
                cfg.env.num_proprioceptive_observations,
            ),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )
        self.priv_obs_all = torch.zeros(
            (
                cfg.env.num_envs,
                cfg.policy.critic_frame_stack,
                cfg.env.num_privileged_observations,
            ),
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )

    def __call__(
        self, proprioceptive_obs, exteroceptive_obs, privileged_obs, commands
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Handle observation
        self.proprioceptive_obs_history.append((proprioceptive_obs.clone()))
        self.privileged_obs_history.append(privileged_obs.clone())
        for i, hist_obs in enumerate(self.proprioceptive_obs_history):
            self.prop_obs_all[:, i] = hist_obs
        for i, hist_obs in enumerate(self.privileged_obs_history):
            self.priv_obs_all[:, i] = hist_obs
        actor_obs_all = self.prop_obs_all.view(self.cfg.env.num_envs, -1)
        critic_obs_all = self.priv_obs_all.view(self.cfg.env.num_envs, -1)
        return actor_obs_all, critic_obs_all

    def reset(self, reset_mask):
        for i in range(self.cfg.policy.actor_frame_stack):
            self.proprioceptive_obs_history[i][reset_mask > 0.0] = 0.0
        for i in range(self.cfg.policy.critic_frame_stack):
            self.privileged_obs_history[i][reset_mask > 0.0] = 0.0


class OnPolicyRunner:
    def __init__(self, cfg: BetaMslAlgoConfig, env: VecEnv):
        self.device = cfg.env.device
        self.env = env
        self.policy = ActorCritic(cfg).to(self.device)
        self.algo = PPO(cfg, self.policy)
        self.num_steps_per_env = cfg.runner.num_steps_per_env
        self.temp_save_interval = cfg.runner.temp_save_interval
        # self.real_save_interval = cfg.runner.real_save_interval
        self.num_learning_iterations = cfg.runner.max_iterations

        self.log_dir = cfg.runner.log_dir
        self.total_timesteps = 0
        self.total_time = 0
        self.current_learning_iteration = 0

        self.env.reset([], all_envs=True)
        self.actor_critic_observer = ACObserver(cfg)

    @staticmethod
    def export_onnx(cfg: BetaMslAlgoConfig, load_path: str, target_path: str):
        policy = ActorCritic(cfg).cpu()
        policy.load_state_dict(
            torch.load(load_path, weights_only=True, map_location="cpu")[
                "model_state_dict"
            ]
        )
        exporter = Exporter(policy, export_path=target_path)
        exporter.export()

    def training_loop(self):
        self.tensorboard_writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        # Randomly initialize episode lengths.
        # This should be done here. If we do it in init_buffer of env, resume will be unstable.
        self.env.episode_length_buf[:] = torch.randint_like(
            self.env.episode_length_buf,
            high=int(self.env.max_episode_length_steps),
        )
        proprioceptive_obs = self.env.get_proprioceptive_observations()
        exteroceptive_obs = self.env.get_exteroceptive_observations()
        privileged_obs = self.env.get_privileged_observations()
        commands = self.env.get_commands()
        # This obs is used to generate first actions
        actor_obs, critic_obs = self.actor_critic_observer(
            proprioceptive_obs, exteroceptive_obs, privileged_obs, commands
        )

        self.algo.policy.train()

        episode_extras = []
        rew_buffer = deque(maxlen=100)
        len_buffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(
            self.env.num_envs, dtype=torch.float, device=self.device
        )
        cur_episode_length = torch.zeros(
            self.env.num_envs, dtype=torch.int, device=self.device
        )
        total_iterations = (
            self.current_learning_iteration + self.num_learning_iterations
        )
        self.start_iteration = self.current_learning_iteration
        for it in range(self.start_iteration, total_iterations):
            start_time = time.time()
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    actions = self.algo.act(actor_obs, critic_obs)
                    (
                        proprioceptive_obs,
                        exteroceptive_obs,
                        privileged_obs,
                        rewards,
                        dones,
                        extras,
                    ) = self.env.step(actions.clone())
                    commands = self.env.get_commands()

                    self.actor_critic_observer.reset(dones)
                    actor_obs, critic_obs = self.actor_critic_observer(
                        proprioceptive_obs, exteroceptive_obs, privileged_obs, commands
                    )

                    self.algo.process_env_step(rewards, dones, extras)

                    if "episode" in extras:
                        episode_extras.append(extras["episode"])
                        # print(episode_extras[-1])
                    cur_reward_sum += rewards
                    cur_episode_length += 1
                    new_ids = (dones > 0).nonzero(as_tuple=False)
                    rew_buffer.extend(
                        cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist()
                    )
                    len_buffer.extend(
                        cur_episode_length[new_ids][:, 0].cpu().numpy().tolist()
                    )
                    cur_reward_sum[new_ids] = 0
                    cur_episode_length[new_ids] = 0
                stop_time = time.time()
                collection_time = stop_time - start_time

                start_time = time.time()
                self.algo.compute_returns(critic_obs)
            mean_value_loss, mean_surrogate_loss, mean_mirror_loss = self.algo.update()
            stop_time = time.time()
            learning_time = stop_time - start_time

            self.current_learning_iteration += 1
            self.log_data(locals())
            if it == self.start_iteration or it % self.temp_save_interval == 0:
                self.save_model(
                    os.path.join(
                        self.log_dir,
                        f"model_{it}.pt",
                    ),
                    iter=it,
                )
            episode_extras.clear()
        self.save_model(
            os.path.join(self.log_dir, f"model_final_{total_iterations}.pt"),
            iter=total_iterations,
        )

    def testing_loop(self):
        proprioceptive_obs = self.env.get_proprioceptive_observations()
        exteroceptive_obs = self.env.get_exteroceptive_observations()
        privileged_obs = self.env.get_privileged_observations()
        commands = self.env.get_commands()
        # This obs is used to generate first actions
        actor_obs, critic_obs = self.actor_critic_observer(
            proprioceptive_obs, exteroceptive_obs, privileged_obs, commands
        )

        self.algo.policy.eval()

        self.start_iteration = self.current_learning_iteration
        while True:
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    actions = self.algo.act(actor_obs, critic_obs)
                    (
                        proprioceptive_obs,
                        exteroceptive_obs,
                        privileged_obs,
                        rewards,
                        dones,
                        extras,
                    ) = self.env.step(actions.clone())
                    commands = self.env.get_commands()

                    self.actor_critic_observer.reset(dones)
                    actor_obs, critic_obs = self.actor_critic_observer(
                        proprioceptive_obs, exteroceptive_obs, privileged_obs, commands
                    )

    def log_data(self, locs, width=80, pad=35):
        self.total_timesteps += self.num_steps_per_env * self.env.num_envs
        self.total_time += locs["collection_time"] + locs["learning_time"]
        iteration_time = locs["collection_time"] + locs["learning_time"]

        ep_string = f""
        if locs["episode_extras"]:
            for key in locs["episode_extras"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["episode_extras"]:
                    # handle scalar and zero dimensional tensor infos
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                # Log mean ep length, detailed rewards to tensorboard and console
                self.tensorboard_writer.add_scalar("Episode/" + key, value, locs["it"])
                ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""
        mean_std = self.algo.policy.std.mean()
        fps = int(
            self.num_steps_per_env
            * self.env.num_envs
            / (locs["collection_time"] + locs["learning_time"])
        )

        self.tensorboard_writer.add_scalar(
            "Loss/value_function", locs["mean_value_loss"], locs["it"]
        )
        self.tensorboard_writer.add_scalar(
            "Loss/surrogate", locs["mean_surrogate_loss"], locs["it"]
        )
        self.tensorboard_writer.add_scalar(
            "Loss/mirror_loss", locs["mean_mirror_loss"], locs["it"]
        )

        self.tensorboard_writer.add_scalar(
            "Loss/learning_rate", self.algo.learning_rate, locs["it"]
        )
        self.tensorboard_writer.add_scalar(
            "Policy/mean_noise_std", mean_std.item(), locs["it"]
        )
        self.tensorboard_writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.tensorboard_writer.add_scalar(
            "Perf/collection time", locs["collection_time"], locs["it"]
        )
        self.tensorboard_writer.add_scalar(
            "Perf/learning_time", locs["learning_time"], locs["it"]
        )
        if len(locs["rew_buffer"]) > 0:
            self.tensorboard_writer.add_scalar(
                "Train/mean_reward", statistics.mean(locs["rew_buffer"]), locs["it"]
            )
            self.tensorboard_writer.add_scalar(
                "Train/mean_episode_length",
                statistics.mean(locs["len_buffer"]),
                locs["it"],
            )
            self.tensorboard_writer.add_scalar(
                "Train/mean_reward/time",
                statistics.mean(locs["rew_buffer"]),
                self.total_time,
            )
            self.tensorboard_writer.add_scalar(
                "Train/mean_episode_length/time",
                statistics.mean(locs["len_buffer"]),
                self.total_time,
            )

        str = f" \033[1m Learning iteration {locs['it']}/{locs['total_iterations']} \033[0m "

        if len(locs["rew_buffer"]) > 0:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs['collection_time']:.3f}s, learning {locs['learning_time']:.3f}s)\n"""
                f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                f"""{'Mirror loss:':>{pad}} {locs['mean_mirror_loss']:.4f}\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
                f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rew_buffer']):.2f}\n"""
                f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['len_buffer']):.2f}\n"""
            )
        else:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs['collection_time']:.3f}s, learning {locs['learning_time']:.3f}s)\n"""
                f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                f"""{'Mirror loss:':>{pad}} {locs['mean_mirror_loss']:.4f}\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )

        log_string += ep_string
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.total_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Total time:':>{pad}} {self.total_time:.2f}s\n"""
            f"""{'ETA:':>{pad}} {self.total_time / (locs['it'] + 1) * (
                               self.num_learning_iterations - locs['it']):.1f}s\n"""
        )

        print(log_string)

    def save_model(self, path, iter, infos=None):
        torch.save(
            {
                "model_state_dict": self.policy.state_dict(),
                "optimizer_state_dict": self.algo.optimizer.state_dict(),
                "iter": iter,
                "infos": infos,
            },
            path,
        )

    def load_model(self, path, load_optimizer=True):
        loaded_dict = torch.load(path, weights_only=True, map_location=self.device)
        self.policy.load_state_dict(loaded_dict["model_state_dict"])

        if load_optimizer:
            self.algo.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
        self.current_learning_iteration = loaded_dict["iter"]
        return loaded_dict["infos"]

    def get_inference_policy(self, device=None):
        self.algo.policy.eval()
        if device is not None:
            self.algo.policy.to(device)
        return self.algo.policy.act_inference
