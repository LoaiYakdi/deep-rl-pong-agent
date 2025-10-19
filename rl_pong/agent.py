from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical


@dataclass
class TrainingConfig:
    """Hyperparameter container for REINFORCE training."""

    gamma: float = 0.99             # Diskontfaktor für zukünftige Rewards
    learning_rate: float = 1e-4     # Gewicht der Entropie      
    entropy_coef: float = 1e-3      
    normalize_returns: bool = True
    gradient_clip: float | None = 5.0
    device: str = "GPU"


class PolicyNetwork(nn.Module):
    """Simple CNN policy for Pong."""

    def __init__(self, input_shape: Tuple[int, int, int], num_actions: int) -> None:
        super().__init__()
        c, h, w = input_shape
        if (h, w) != (84, 84):
            raise ValueError(f"Expected observation shape (84,84), got {(h, w)}")

        self.features = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=8, stride=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
        ) # Feature-Extraktor

        with torch.no_grad():
            dummy = torch.zeros(1, c, h, w)
            conv_out = self.features(dummy).view(1, -1).shape[1]

        self.head = nn.Sequential(
            nn.Linear(conv_out, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_actions),
        ) # Entscheidungs-Kopf

        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=1.0)
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.Conv2d):
                nn.init.orthogonal_(layer.weight, gain=torch.nn.init.calculate_gain("relu"))
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(dtype=torch.float32)
        features = self.features(x)
        flattened = torch.flatten(features, 1)
        logits = self.head(flattened)
        return logits

    def act(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.forward(x)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), dist.entropy()


class ReinforceAgent:
    """Classic REINFORCE agent with entropy regularization."""

    def __init__(self, policy: PolicyNetwork, config: TrainingConfig) -> None:
        self.policy = policy.to(config.device)
        self.config = config
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config.learning_rate)

        self.episode_log_probs: List[torch.Tensor] = []
        self.episode_rewards: List[float] = []
        self.episode_entropies: List[torch.Tensor] = []

        self.baseline_momentum = 0.9
        self.running_return: float | None = None

    def reset_episode(self) -> None:
        self.episode_log_probs.clear()
        self.episode_rewards.clear()
        self.episode_entropies.clear()

    def select_action(self, obs: torch.Tensor) -> Tuple[int, torch.Tensor, torch.Tensor]:
        obs = obs.to(self.config.device)
        action, log_prob, entropy = self.policy.act(obs)
        return action.item(), log_prob, entropy

    def store_outcome(self, log_prob: torch.Tensor, entropy: torch.Tensor, reward: float) -> None:
        self.episode_log_probs.append(log_prob)
        self.episode_entropies.append(entropy)
        self.episode_rewards.append(reward)

    def _compute_returns(self) -> torch.Tensor:
        returns: List[float] = []
        discounted_return = 0.0
        for reward in reversed(self.episode_rewards):
            discounted_return = reward + self.config.gamma * discounted_return
            returns.insert(0, discounted_return)

        returns_tensor = torch.tensor(returns, dtype=torch.float32, device=self.config.device)

        if self.config.normalize_returns:
            returns_tensor = (returns_tensor - returns_tensor.mean()) / (returns_tensor.std(unbiased=False) + 1e-8)

        if self.running_return is None:
            self.running_return = returns_tensor.mean().item()
        else:
            self.running_return = (
                self.baseline_momentum * self.running_return
                + (1 - self.baseline_momentum) * returns_tensor.mean().item()
            )

        advantages = returns_tensor
        return advantages

    def finish_episode(self) -> Dict[str, float]:
        advantages = self._compute_returns()
        log_probs = torch.stack(self.episode_log_probs)
        entropies = torch.stack(self.episode_entropies)

        policy_loss = -(log_probs * advantages.detach()).sum()
        entropy_bonus = -self.config.entropy_coef * entropies.sum()
        total_loss = policy_loss + entropy_bonus

        self.optimizer.zero_grad()
        total_loss.backward()
        if self.config.gradient_clip is not None:
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.gradient_clip)
        self.optimizer.step()

        metrics = {
            "policy_loss": policy_loss.item(),
            "entropy": entropies.mean().item(),
            "total_loss": total_loss.item(),
            "running_return": self.running_return if self.running_return is not None else 0.0,
        }

        self.reset_episode()
        return metrics

    def save(self, path: str) -> None:
        torch.save(self.policy.state_dict(), path)

    def load(self, path: str, map_location: str | torch.device | None = None) -> None:
        checkpoint = torch.load(path, map_location=map_location)
        self.policy.load_state_dict(checkpoint)
