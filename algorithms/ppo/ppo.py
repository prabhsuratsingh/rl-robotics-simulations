import torch
import torch.nn.functional as F
import numpy as np
from torch.distributions import Normal

from algorithms.base_agent import BaseAgent
from networks.actor_critic import ActorCritic


class PPO(BaseAgent):

    def __init__(self, state_dim, action_dim):

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy = ActorCritic(state_dim, action_dim).to(self.device)

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=3e-4)

        self.gamma = 0.99
        self.eps_clip = 0.2
        self.k_epochs = 10

    def select_action(self, state):

        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        mean, std, value = self.policy(state)

        dist = Normal(mean, std)

        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=1)

        return (
            action.cpu().detach().numpy()[0],
            log_prob.cpu().detach(),
            value.cpu().detach()
        )

    def compute_returns(self, rewards, dones, values):

        returns = []
        G = 0

        for r, d in zip(reversed(rewards), reversed(dones)):

            if d:
                G = 0

            G = r + self.gamma * G
            returns.insert(0, G)

        return returns

    def train(self, buffer):

        states = torch.FloatTensor(np.array(buffer.states)).to(self.device)
        actions = torch.FloatTensor(np.array(buffer.actions)).to(self.device)

        old_log_probs = torch.stack(buffer.log_probs).detach().to(self.device)

        returns = self.compute_returns(
            buffer.rewards,
            buffer.dones,
            buffer.values
        )

        returns = torch.FloatTensor(returns).to(self.device)

        values = torch.cat(buffer.values).detach().to(self.device)

        advantages = returns - values.squeeze()

        for _ in range(self.k_epochs):

            mean, std, value = self.policy(states)

            dist = Normal(mean, std)

            log_probs = dist.log_prob(actions).sum(dim=1)

            ratios = torch.exp(log_probs - old_log_probs)

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

            actor_loss = -torch.min(surr1, surr2).mean()

            critic_loss = F.mse_loss(value.squeeze(), returns)

            loss = actor_loss + 0.5 * critic_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        return actor_loss.item(), critic_loss.item()

    def save(self, path):

        torch.save(self.policy.state_dict(), path)

    def load(self, path):

        self.policy.load_state_dict(torch.load(path))