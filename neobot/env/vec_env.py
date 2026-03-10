import torch
from typing import Tuple, Union
from abc import ABC, abstractmethod


class VecEnv(ABC):
    num_envs: int
    num_proprioceptive_obs: int
    num_exteroceptive_obs: int
    num_privileged_obs: int
    num_actions: int
    max_episode_length_steps: int

    # privileged_obs_buf: torch.Tensor
    # proprioceptive_obs_buf: torch.Tensor
    # exteroceptive_obs_buf: torch.Tensor
    # rew_buf: torch.Tensor
    # reset_buf: torch.Tensor
    episode_length_buf: torch.Tensor
    # extra: dict
    # device: torch.device

    @abstractmethod
    def step(self, actions: torch.Tensor) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict,
    ]:
        """
        Environment step

        :param self: self
        :param actions: Actions (num_envs, num_actions)
        :return: [propr_obs, exter_obs, priv_obs, rewards, reset, extras]
        """
        raise NotImplementedError

    @abstractmethod
    def reset(self, env_ids: Union[list, torch.Tensor], all_envs=False) -> Tuple[
        torch.Tensor,
        Union[torch.Tensor, None],
        Union[torch.Tensor, None],
    ]:
        """
        Reset

        :param self: self
        :param env_ids: Env ids (reest_id,)
        """
        raise NotImplementedError

    @abstractmethod
    def get_proprioceptive_observations(self) -> torch.Tensor:
        """
        Get prop obs

        :param self: self
        :return: propr obs
        """
        raise NotImplementedError

    @abstractmethod
    def get_exteroceptive_observations(self) -> torch.Tensor:
        """
        Get exter obs

        :param self: self
        :return: exter obs
        """
        raise NotImplementedError

    @abstractmethod
    def get_privileged_observations(self) -> torch.Tensor:
        """
        Get priv obs

        :param self: self
        :return: priv obs
        """
        raise NotImplementedError

    @abstractmethod
    def get_domain_randomization_buffers(self) -> dict:
        """
        Get domain randomization buffers

        :param self: self
        :return: dict with domain randomization buffers
        """
        raise NotImplementedError

    @abstractmethod
    def get_commands(self) -> torch.Tensor:
        raise NotImplementedError
