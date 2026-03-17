import torch
import torch.nn as nn


class ActorCritic(nn.Module):

    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
        )

        self.mean = nn.Linear(256, action_dim)
        self.value = nn.Linear(256, 1)

        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, state):

        x = self.net(state)

        mean = self.mean(x)
        value = self.value(x)

        std = torch.exp(self.log_std)

        return mean, std, value