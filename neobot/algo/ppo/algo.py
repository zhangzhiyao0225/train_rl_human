import torch
from torch import nn, optim

from .policy import ActorCritic
from .storage import RolloutStorate
from neobot.env.alpha.alpha_config import AlphaAlgoConfig


class PPO:
    def __init__(self, cfg: AlphaAlgoConfig, policy: ActorCritic):
        self.cfg = cfg
        self.device = cfg.env.device
        self.desired_kl = cfg.algorithm.desired_kl
        self.learning_rate = cfg.algorithm.learning_rate

        # Initialize policy and optimizer
        self.policy = policy.to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.learning_rate)
        self.storage = RolloutStorate(cfg)
        self.transition = RolloutStorate.Transition(cfg)

        # PPO parameters
        self.clip_param = cfg.algorithm.clip_param
        self.num_learning_epochs = cfg.algorithm.num_learning_epochs
        self.num_mini_batches = cfg.algorithm.num_mini_batches
        self.value_loss_coef = cfg.algorithm.value_loss_coef
        self.entropy_coef = cfg.algorithm.entropy_coef
        self.gamma = cfg.algorithm.gamma
        self.lam = cfg.algorithm.lam
        self.max_grad_norm = cfg.algorithm.max_grad_norm
        self.use_clipped_value_loss = cfg.algorithm.use_clipped_value_loss

    def act(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
    ):
        # Save transition
        # This detach is crucial
        self.transition.actor_observations = actor_obs.clone()
        self.transition.critic_observations = critic_obs.clone()

        self.transition.actions = self.policy.act_sample(actor_obs).detach()
        self.transition.values = self.policy.evaluate(critic_obs).detach()
        self.transition.action_log_probs = self.policy.compute_log_probs(
            self.transition.actions
        ).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_std = self.policy.action_std.detach()
        return self.transition.actions

    def process_env_step(
        self, rewards: torch.Tensor, dones: torch.Tensor, extras: dict
    ):
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones.clone()
        if "time_outs" in extras:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values
                * extras["time_outs"].unsqueeze(1).to(self.device),
                1,
            )
        self.storage.add_transition(self.transition)
        self.transition.clear()

    def compute_returns(self, critic_obs: torch.Tensor):
        last_values = self.policy.evaluate(critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update(self):
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        generator = self.storage.mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs
        )

        for (
            actor_obs_bach,
            critic_obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_action_log_probs_batch,
            old_action_mean_batch,
            old_action_std_batch,
        ) in generator:
            self.policy.act_sample(actor_obs_bach)
            actions_log_prob_batch = self.policy.compute_log_probs(actions_batch)
            value_batch = self.policy.evaluate(critic_obs_batch)
            action_mean_batch = self.policy.action_mean
            action_std_batch = self.policy.action_std
            entroy_batch = self.policy.entropy

            # Compute KL divergence, update learning rate
            with torch.inference_mode():
                kl = torch.sum(
                    torch.log(action_std_batch / old_action_std_batch + 1.0e-5)
                    + (
                        torch.square(old_action_std_batch)
                        + torch.square(old_action_mean_batch - action_mean_batch)
                    )
                    / (2.0 * torch.square(action_std_batch))
                    - 0.5,
                    dim=-1,
                )
                kl_mean = torch.mean(kl)
                if kl_mean > self.desired_kl * 2.0:
                    self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                    self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = self.learning_rate

            # Surrogate loss
            ratio = torch.exp(
                actions_log_prob_batch - torch.squeeze(old_action_log_probs_batch)
            )
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Clipped value loss
            value_clipped = target_values_batch + (
                value_batch - target_values_batch
            ).clamp(-self.clip_param, self.clip_param)
            value_losses = (value_batch - returns_batch).pow(2)
            value_losses_clipped = (value_clipped - returns_batch).pow(2)
            value_loss = torch.max(value_losses, value_losses_clipped).mean()

            # Optimization
            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entroy_batch.mean()
            )
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if hasattr(self.cfg.algorithm, "min_noise_std"):
                with torch.no_grad():
                    self.policy.std.data.clamp_(min=self.cfg.algorithm.min_noise_std)

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        self.storage.clear()

        return mean_value_loss, mean_surrogate_loss
