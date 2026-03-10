import torch
from neobot.env.alpha.alpha_config import AlphaAlgoConfig


class RolloutStorate:
    class Transition:
        def __init__(self, cfg: AlphaAlgoConfig):
            self.cfg = cfg
            self.actor_observations = torch.zeros(0)
            self.critic_observations = torch.zeros(0)
            self.actions = torch.zeros(0)
            self.rewards = torch.zeros(0)
            self.dones = torch.zeros(0)
            self.values = torch.zeros(0)
            self.action_log_probs = torch.zeros(0)
            self.action_mean = torch.zeros(0)
            self.action_std = torch.zeros(0)

        def clear(self):
            self.__init__(self.cfg)

    def __init__(self, cfg: AlphaAlgoConfig):
        # self.cfg = cfg

        # Parse config
        self.device = cfg.env.device
        self.num_envs = cfg.env.num_envs
        self.num_actor_obs = cfg.policy.actor_input_dim
        self.num_critic_obs = cfg.policy.critic_input_dim
        self.num_actions = cfg.env.num_actions
        self.num_steps_per_env = cfg.runner.num_steps_per_env

        # Environment variable buffers
        self.actor_obs = torch.zeros(
            (
                self.num_steps_per_env,
                self.num_envs,
                self.num_actor_obs,
            ),
            device=self.device,
        )
        self.critic_obs = torch.zeros(
            (
                self.num_steps_per_env,
                self.num_envs,
                self.num_critic_obs,
            ),
            device=self.device,
        )
        self.rewards = torch.zeros(
            (self.num_steps_per_env, self.num_envs, 1), device=self.device
        )
        self.actions = torch.zeros(
            (self.num_steps_per_env, self.num_envs, self.num_actions),
            device=self.device,
        )
        self.dones = torch.zeros(
            (self.num_steps_per_env, self.num_envs, 1), device=self.device
        ).byte()

        # PPO variable buffers
        self.actions_log_probs = torch.zeros(
            (self.num_steps_per_env, self.num_envs, 1), device=self.device
        )
        self.values = torch.zeros(
            (self.num_steps_per_env, self.num_envs, 1), device=self.device
        )
        self.returns = torch.zeros(
            (self.num_steps_per_env, self.num_envs, 1), device=self.device
        )
        self.advantages = torch.zeros(
            (self.num_steps_per_env, self.num_envs, 1), device=self.device
        )
        self.action_mean = torch.zeros(
            (self.num_steps_per_env, self.num_envs, self.num_actions),
            device=self.device,
        )
        self.action_std = torch.zeros(
            (self.num_steps_per_env, self.num_envs, self.num_actions),
            device=self.device,
        )

        self.step = 0

    def add_transition(self, transition: Transition):
        if self.step >= self.num_steps_per_env:
            raise ValueError

        self.actor_obs[self.step].copy_(transition.actor_observations)
        self.critic_obs[self.step].copy_(transition.critic_observations)
        self.actions[self.step].copy_(transition.actions)
        self.rewards[self.step].copy_(transition.rewards.view(-1, 1))
        self.dones[self.step].copy_(transition.dones.view(-1, 1))
        self.values[self.step].copy_(transition.values)
        self.actions_log_probs[self.step].copy_(transition.action_log_probs.view(-1, 1))
        self.action_mean[self.step].copy_(transition.action_mean)
        self.action_std[self.step].copy_(transition.action_std)
        self.step += 1

    def clear(self):
        self.step = 0

    def compute_returns(self, last_values, gamma, lam):
        advantage = 0
        for step in reversed(range(self.num_steps_per_env)):
            if step == self.num_steps_per_env - 1:
                next_values = last_values
            else:
                next_values = self.values[step + 1]
            next_is_not_terminal = 1.0 - self.dones[step].float()
            delta = (
                self.rewards[step]
                + next_is_not_terminal * gamma * next_values
                - self.values[step]
            )
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            self.returns[step] = advantage + self.values[step]
        # Compute the normalized advantages
        self.advantages = self.returns - self.values
        self.advantages = (self.advantages - self.advantages.mean()) / (
            self.advantages.std() + 1e-8
        )

    def mini_batch_generator(self, num_mini_batches: int, num_epochs: int):
        batch_size = self.num_envs * self.num_steps_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(
            num_mini_batches * mini_batch_size, device=self.device, requires_grad=False
        )
        actor_observations = self.actor_obs.flatten(0, 1)
        critic_observations = self.critic_obs.flatten(0, 1)
        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_action_log_probs = self.actions_log_probs.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_action_mean = self.action_mean.flatten(0, 1)
        old_action_std = self.action_std.flatten(0, 1)

        for epoch in range(num_epochs):
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                end = (i + 1) * mini_batch_size
                batch_idx = indices[start:end]

                actor_obs_bach = actor_observations[batch_idx]
                critic_obs_batch = critic_observations[batch_idx]
                actions_batch = actions[batch_idx]
                target_values_batch = values[batch_idx]
                returns_batch = returns[batch_idx]
                old_action_log_probs_batch = old_action_log_probs[batch_idx]
                advantages_batch = advantages[batch_idx]
                old_action_mean_batch = old_action_mean[batch_idx]
                old_action_std_batch = old_action_std[batch_idx]

                yield actor_obs_bach, critic_obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, old_action_log_probs_batch, old_action_mean_batch, old_action_std_batch
