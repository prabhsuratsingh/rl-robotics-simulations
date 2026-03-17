import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions import Normal

from algorithms.registry import register
from algorithms.base_agent import BaseAgent
from networks.actor_critic import ActorCritic


@register("ppo")
class PPO(BaseAgent):

    def __init__(self, state_dim, action_dim, max_action=None):
        super().__init__()
        self.is_off_policy = False

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=3e-4)

        self.gamma = 0.99
        self.lam = 0.95
        self.eps_clip = 0.2
        self.k_epochs = 10

        self.entropy_coef = 0.01
        self.value_coef = 0.5

    def select_action(self, state):

        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        mean, std, value = self.policy(state)

        std = std.clamp(min=1e-3, max=1.0)
        dist = Normal(mean, std)

        raw_action = dist.rsample()
        action = torch.tanh(raw_action)

        log_prob = dist.log_prob(raw_action) - torch.log(
            1 - action.pow(2) + 1e-6
        )
        log_prob = log_prob.sum(dim=1)

        return (
            action.cpu().detach().numpy()[0],
            log_prob.detach(),
            value.detach()
        )

    def compute_gae(self, rewards, dones, values, next_value):

        advantages = []
        gae = 0

        values = values + [next_value]

        for t in reversed(range(len(rewards))):

            delta = rewards[t] + self.gamma * values[t+1] * (1 - dones[t]) - values[t]

            gae = delta + self.gamma * self.lam * (1 - dones[t]) * gae

            advantages.insert(0, gae)

        returns = [adv + val for adv, val in zip(advantages, values[:-1])]

        return advantages, returns

    def train(self, buffer):

        states = torch.FloatTensor(np.array(buffer.states)).to(self.device)
        actions = torch.FloatTensor(np.array(buffer.actions)).to(self.device)
        old_log_probs = torch.stack(buffer.log_probs).to(self.device)

        values = [v.item() for v in buffer.values]

        with torch.no_grad():
            next_value = 0  

        advantages, returns = self.compute_gae(
            buffer.rewards,
            buffer.dones,
            values,
            next_value
        )

        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(self.k_epochs):

            mean, std, value = self.policy(states)

            std = std.clamp(1e-3, 1.0)
            dist = Normal(mean, std)

            raw_action = torch.atanh(actions.clamp(-0.999, 0.999))

            log_probs = dist.log_prob(raw_action) - torch.log(
                1 - actions.pow(2) + 1e-6
            )
            log_probs = log_probs.sum(dim=1)

            entropy = dist.entropy().sum(dim=1)

            ratios = torch.exp(log_probs - old_log_probs)

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

            actor_loss = -torch.min(surr1, surr2).mean()

            critic_loss = F.mse_loss(value.squeeze(), returns)

            loss = (
                actor_loss
                + self.value_coef * critic_loss
                - self.entropy_coef * entropy.mean()
            )

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        return actor_loss.item(), critic_loss.item()

    def save(self, path):
        torch.save(self.policy.state_dict(), path)

    def load(self, path):
        self.policy.load_state_dict(torch.load(path))