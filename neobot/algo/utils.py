import torch
import numpy as np


# TODO: Update this to torch only implementation
class Normalizer:
    def __init__(self, input_dim, epsilon=1e-4, clip_obs=10.0):
        self.mean = np.zeros(input_dim, np.float64)
        self.var = np.ones(input_dim, np.float64)
        self.count = epsilon

        self.epsilon = epsilon
        self.clip_obs = clip_obs

    def update(self, arr: np.ndarray) -> None:
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        batch_count = arr.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(
        self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int
    ) -> None:
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = (
            m_a
            + m_b
            + np.square(delta) * self.count * batch_count / (self.count + batch_count)
        )
        new_var = m_2 / (self.count + batch_count)

        new_count = batch_count + self.count

        self.mean = new_mean
        self.var = new_var
        self.count = new_count

    def normalize(self, input):
        return np.clip(
            (input - self.mean) / np.sqrt(self.var + self.epsilon),
            -self.clip_obs,
            self.clip_obs,
        )

    def normalize_torch(self, input, device):
        mean_torch = torch.tensor(self.mean, device=device, dtype=torch.float32)
        std_torch = torch.sqrt(
            torch.tensor(self.var + self.epsilon, device=device, dtype=torch.float32)
        )
        return torch.clamp(
            (input - mean_torch) / std_torch, -self.clip_obs, self.clip_obs
        )

    def update_normalizer(self, rollouts, expert_loader):
        policy_data_generator = rollouts.feed_forward_generator_amp(
            None, mini_batch_size=expert_loader.batch_size
        )
        expert_data_generator = expert_loader.dataset.feed_forward_generator_amp(
            expert_loader.batch_size
        )

        for expert_batch, policy_batch in zip(
            expert_data_generator, policy_data_generator
        ):
            self.update(
                torch.vstack(tuple(policy_batch) + tuple(expert_batch)).cpu().numpy()
            )


## Functions used during RNN training


def split_and_pad_trajectories(tensor: torch.Tensor, dones: torch.Tensor):
    """
    This is only used for RNN
    Splits trajectories at done indices. Then concatenates them and padds with zeros up to the length og the longest trajectory.
    Returns masks corresponding to valid parts of the trajectories, padding up to the original steps_per_iteration.

    Example:
        Input observations:
            tensor([[ f1., f11., f21., f31.],
                    [ f2., f12., f22., f32.],
                    [ f3., f13., f23., f33.],
                    [ f4., f14., f24., f34.]])

        Input dones:
             tensor([[0, 0, 0, 0],
                     [0, 1, 0, 0],
                     [1, 0, 1, 1],
                     [0, 0, 0, 0]])

        Output trajectories:
             tensor([[ f1.,  f4., f11., f13., f21., f24., f31., f34.],
                     [ f2.,   0., f12., f14., f22.,   0., f32.,   0.],
                     [ f3.,   0.,   0.,   0., f23.,   0., f33.,   0.]])

        Output masks:
             tensor([[ T, T, T, T, T, T, T, T],
                     [ T, F, T, T, T, F, T, F],
                     [ T, F, F, F, T, F, T, F],
                     [ F, F, F, F, F, F, F, F]])

    Assumes that the input has the following dimension order: [itr_steps, num_envs, feature_dim]
    The out put has the following dimension order: [num_traj_steps, num_trajectories, feature_dim]
    and the masks: [itr_steps, num_trajectories]
    """
    dones = dones.clone()
    dones[-1] = 1
    # Permute the buffers to have order (num_envs, num_transitions_per_env, ...), for correct reshaping
    flat_dones = dones.transpose(1, 0).reshape(-1, 1)

    # Get length of trajectory by counting the number of successive not done elements
    done_indices = torch.cat(
        (flat_dones.new_tensor([-1], dtype=torch.int64), flat_dones.nonzero()[:, 0])
    )
    trajectory_lengths = done_indices[1:] - done_indices[:-1]
    trajectory_lengths_list = trajectory_lengths.tolist()
    # Extract the individual trajectories
    trajectories = torch.split(
        tensor.transpose(1, 0).flatten(0, 1), trajectory_lengths_list
    )
    # [num_traj_steps, num_trajectories, feature_dim]
    padded_trajectories = torch.nn.utils.rnn.pad_sequence(trajectories)

    # Following the correct usage of PyTorch, trajectories should be packed
    # by pack_padded_sequence before inputting in RNN.

    trajectory_masks = trajectory_lengths > torch.arange(
        0, tensor.shape[0], device=tensor.device
    ).unsqueeze(1)
    return padded_trajectories, trajectory_masks


def unpad_trajectories(trajectories: torch.Tensor, masks: torch.Tensor):
    """Does the inverse operation of split_and_pad_trajectories()"""
    if trajectories.shape[0] != masks.shape[0]:
        # Generally, this should not happen.
        print(
            "traj shape: ",
            trajectories.shape,
            " mask shape: ",
            masks.shape,
            " steps_per_iteration: ",
            24,
        )
        print("Trajectory and mask shapes do not match in unpad_trajectories()")
        print("Check termination conditions")

    # Need to transpose before and after the masking to have proper reshaping
    if trajectories.shape[0] != masks.shape[0]:
        return (
            trajectories.transpose(1, 0)[masks[: trajectories.shape[0]].transpose(1, 0)]
            .view(-1, masks.shape[0], trajectories.shape[-1])
            .transpose(1, 0)
        )
    else:
        return (
            trajectories.transpose(1, 0)[masks.transpose(1, 0)]
            .view(-1, trajectories.shape[0], trajectories.shape[-1])
            .transpose(1, 0)
        )
