import torch
import torch.nn as nn
from networks.mlp import mlp


class Actor(nn.Module):

    def __init__(self, state_dim, action_dim, max_action):
        super().__init__()

        self.net = mlp(state_dim, action_dim)
        self.max_action = max_action

    def forward(self, state):

        return self.max_action * torch.tanh(self.net(state))