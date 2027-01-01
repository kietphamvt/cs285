"""Model definitions for Push-T imitation policies."""

from __future__ import annotations

import abc
from typing import Literal, TypeAlias

import torch
from torch import nn, randn_like


class BasePolicy(nn.Module, metaclass=abc.ABCMeta):
    """Base class for action chunking policies."""

    def __init__(self, state_dim: int, action_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.net = None

    @abc.abstractmethod
    def compute_loss(
        self, state: torch.Tensor, action_chunk: torch.Tensor
    ) -> torch.Tensor:
        """Compute training loss for a batch."""

    @abc.abstractmethod
    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,  # only applicable for flow policy
    ) -> torch.Tensor:
        """Generate a chunk of actions with shape (batch, chunk_size, action_dim)."""


class MSEPolicy(BasePolicy):
    """Predicts action chunks with an MSE loss."""

    ### TODO: IMPLEMENT MSEPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)
        
        # Construct neural network
        layers = []
        dims = (state_dim, *hidden_dims)
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
          layers.append(nn.Linear(in_dim, out_dim))
          layers.append(nn.ReLU())

        layers.append(nn.Linear(dims[-1], chunk_size * action_dim))
        layers.append(nn.Unflatten(-1, (chunk_size, action_dim)))

        self.net = nn.Sequential(*layers)

    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        predicted_action_chunk = self.net(state)
        loss = nn.functional.mse_loss(
          predicted_action_chunk,
          action_chunk,
          reduction="mean"
        )
        return loss

    @torch.no_grad()
    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        return self.net(state)


class FlowMatchingPolicy(BasePolicy):
    """Predicts action chunks with a flow matching loss."""

    ### TODO: IMPLEMENT FlowMatchingPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)

        # Construct neural network
        layers = []
        dims = (state_dim + 1 + action_dim * chunk_size, *hidden_dims)
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
          layers.append(nn.Linear(in_dim, out_dim))
          layers.append(nn.ReLU())

        layers.append(nn.Linear(dims[-1], chunk_size * action_dim))
        layers.append(nn.Unflatten(-1, (chunk_size, action_dim)))

        self.net = nn.Sequential(*layers)

    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        noise = randn_like(action_chunk)
        diff_noise = action_chunk - noise
        ## Construct input
        batch_size = state.shape[0]
        tau = torch.rand(batch_size, 1, device=state.device)
        action_chunk_tau = (
            tau.unsqueeze(-1) * action_chunk + (1 - tau.unsqueeze(-1)) * noise
        )
        action_chunk_tau_flat = action_chunk_tau.reshape(batch_size, -1)
        input = torch.cat([state, tau, action_chunk_tau_flat], dim = -1)
        predicted_diff_noise = self.net(input)
        return nn.functional.mse_loss(
            predicted_diff_noise, 
            diff_noise, 
            reduction = "mean"
        )

    @torch.no_grad()
    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        batch_size = state.shape[0]
        action_chunk_noise = torch.randn_like(torch.Tensor(
            batch_size,
            self.chunk_size,
            self.action_dim))
        for tau in torch.linspace(0, 1, num_steps):
          tau_tensor = torch.ones(batch_size, 1, device=state.device) * tau
          input = torch.cat(
              [state, tau_tensor, action_chunk_noise.reshape(batch_size, -1)],
              dim = -1)
          velocity = self.net(input)
          action_chunk_noise += velocity * (1.0 / num_steps)
        return action_chunk_noise


PolicyType: TypeAlias = Literal["mse", "flow"]


def build_policy(
    policy_type: PolicyType,
    *,
    state_dim: int,
    action_dim: int,
    chunk_size: int,
    hidden_dims: tuple[int, ...] = (128, 128),
) -> BasePolicy:
    if policy_type == "mse":
        return MSEPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    if policy_type == "flow":
        return FlowMatchingPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    raise ValueError(f"Unknown policy type: {policy_type}")
