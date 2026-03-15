import torch.nn as nn


def mlp(input_dim, output_dim, hidden=[256,256]):

    layers = []
    prev = input_dim

    for h in hidden:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU())
        prev = h

    layers.append(nn.Linear(prev, output_dim))

    return nn.Sequential(*layers)