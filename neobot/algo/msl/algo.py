import torch
from torch import nn, numel, optim

from .policy import ActorCritic
from .storage import RolloutStorate
from neobot.env import BetaMslAlgoConfig


class Mirror:
    def __init__(self, cfg: BetaMslAlgoConfig):
        self.cfg = cfg
        self.device = cfg.env.device
        self.num_obs_stack = cfg.policy.actor_frame_stack
        self.num_single_obs = cfg.policy.actor_input_dim // self.num_obs_stack

        self.obs_signs = (
            torch.from_numpy(cfg.mirror.obs_signs)
            .to(self.device)
            .float()
            .repeat(self.num_obs_stack)
        )
        obs_exchange = (
            torch.from_numpy(cfg.mirror.obs_exchange)
            .to(self.device)
            .long()
            .repeat(self.num_obs_stack, 1)
        )
        num_exchanges = len(cfg.mirror.obs_exchange)
        for i in range(self.num_obs_stack):
            obs_exchange[i * num_exchanges : (i + 1) * num_exchanges, :] += (
                i * self.num_single_obs
            )
        self.obs_exchange_to = torch.cat(
            (obs_exchange[:, 0], obs_exchange[:, 1]), dim=0
        )
        self.obs_exchange_from = torch.cat(
            (obs_exchange[:, 1], obs_exchange[:, 0]), dim=0
        )

        self.action_signs = (
            torch.from_numpy(cfg.mirror.action_signs).to(self.device).float()
        )
        action_exchange = (
            torch.from_numpy(cfg.mirror.action_exchange).to(self.device).long()
        )
        self.action_exchange_to = torch.cat(
            (action_exchange[:, 0], action_exchange[:, 1]), dim=0
        )
        self.action_exchange_from = torch.cat(
            (action_exchange[:, 1], action_exchange[:, 0]), dim=0
        )

    def mirror_obs(self, obs: torch.Tensor):
        obs_signed = obs * self.obs_signs
        obs_exchanged = obs_signed.clone()
        obs_exchanged[:, self.obs_exchange_to] = obs_signed[:, self.obs_exchange_from]
        return obs_exchanged

    def mirror_action(self, action: torch.Tensor):
        action_signed = action * self.action_signs
        action_exchanged = action_signed.clone()
        action_exchanged[:, self.action_exchange_to] = action_signed[
            :, self.action_exchange_from
        ]
        return action_exchanged


class PPO:
    def __init__(self, cfg: BetaMslAlgoConfig, policy: ActorCritic):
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

        if hasattr(self.cfg.mirror, "enable"):
            if self.cfg.mirror.enable:
                self.mirror = Mirror(cfg)
            else:
                self.mirror = None
        else:
            self.mirror = Mirror(cfg)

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
        mean_mirror_loss = 0.0
        generator = self.storage.mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs
        )

        for (
            actor_obs_batch,
            critic_obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_action_log_probs_batch,
            old_action_mean_batch,
            old_action_std_batch,
        ) in generator:
            self.policy.act_sample(actor_obs_batch)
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

            # Mirror loss
            if self.mirror is not None:
                mirror_actor_obs_batch = self.mirror.mirror_obs(actor_obs_batch)
                mirror_action_batch = self.policy.act_inference(mirror_actor_obs_batch)
                target_action_batch = self.mirror.mirror_action(mirror_action_batch)
                mse_loss = nn.MSELoss()
                mirror_loss = mse_loss(action_mean_batch, target_action_batch)
            else:
                mirror_loss = torch.tensor(0.0, device=self.device)

            # Optimization
            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entroy_batch.mean()
                + mirror_loss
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
            mean_mirror_loss += mirror_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_mirror_loss /= num_updates
        self.storage.clear()

        return mean_value_loss, mean_surrogate_loss, mean_mirror_loss
