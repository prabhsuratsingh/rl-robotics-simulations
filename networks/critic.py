import torch
import torch.nn as nn
from networks.mlp import mlp


class Critic(nn.Module):

    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.net = mlp(state_dim + action_dim, 1)

    def forward(self, state, action):

        x = torch.cat([state, action], dim=1)

        return self.net(x)