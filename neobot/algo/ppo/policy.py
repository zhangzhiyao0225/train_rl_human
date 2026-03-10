import torch
from torch import nn
from torch.distributions import Normal

from neobot.env.alpha.alpha_config import AlphaAlgoConfig


class Actor(nn.Module):
    def __init__(
        self, input_dim, output_dim, hidden_dims=[512, 256, 128], activation="ELU"
    ):
        super(Actor, self).__init__()
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dims[0]))
        layers.append(getattr(nn, activation)())

        for i in range(len(hidden_dims) - 1):
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            layers.append(getattr(nn, activation)())

        layers.append(nn.Linear(hidden_dims[-1], output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class Critic(nn.Module):

    def __init__(self, input_dim, hidden_dims=[768, 256, 128], activation="ELU"):
        super(Critic, self).__init__()
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dims[0]))
        layers.append(getattr(nn, activation)())

        for i in range(len(hidden_dims) - 1):
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            layers.append(getattr(nn, activation)())

        layers.append(nn.Linear(hidden_dims[-1], 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class ActorCritic(nn.Module):
    distribution: Normal

    def __init__(self, cfg: AlphaAlgoConfig):
        super(ActorCritic, self).__init__()
        self.actor = Actor(
            input_dim=cfg.policy.actor_input_dim,
            output_dim=cfg.policy.actor_output_dim,
            hidden_dims=cfg.policy.actor_hidden_dims,
            activation=cfg.policy.actor_activation,
        )

        self.critic = Critic(
            input_dim=cfg.policy.critic_input_dim,
            hidden_dims=cfg.policy.critic_hidden_dims,
            activation=cfg.policy.critic_activation,
        )

        self.std = nn.Parameter(
            cfg.policy.init_noise_std * torch.ones(cfg.policy.actor_output_dim)
        )

        Normal.set_default_validate_args(False)

        print(f"Actor: {self.actor}")
        print(f"Critic: {self.critic}")

    def act_sample(self, observations):
        mean = self.actor(observations)
        # print(f"Actor output mean: {mean.shape}, std: {self.std.shape}")
        self.distribution = Normal(mean, mean * 0.0 + self.std)
        return self.distribution.sample()

    def act_inference(self, observations):
        return self.actor(observations)

    def compute_log_probs(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def evaluate(self, critic_observations):
        return self.critic(critic_observations)

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)


class Exporter:
    def __init__(self, policy: ActorCritic, export_path: str = "./"):

        self.policy = policy
        self.export_path = export_path + "/policy_ppo.onnx"

    def export(self):
        import torch.onnx

        dummy_input = torch.randn(1, self.policy.actor.network[0].in_features)
        torch.onnx.export(
            self.policy.actor,
            dummy_input,
            self.export_path,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
        )
        print(f"ONNX policy exported to {self.export_path}")
