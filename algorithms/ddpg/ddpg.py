import torch
import torch.nn.functional as F

from algorithms.registry import register
from networks.actor import Actor
from networks.critic import Critic

@register("ddpg")
class DDPG:

    def __init__(self, state_dim, action_dim, max_action):
        self.is_off_policy = True

        self.actor = Actor(state_dim, action_dim, max_action)
        self.actor_target = Actor(state_dim, action_dim, max_action)

        self.critic = Critic(state_dim, action_dim)
        self.critic_target = Critic(state_dim, action_dim)

        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-4)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=1e-3)

        self.max_action = max_action
        self.gamma = 0.99
        self.tau = 0.005

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.actor.to(self.device)
        self.critic.to(self.device)
        self.actor_target.to(self.device)
        self.critic_target.to(self.device)

    def select_action(self, state):

        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)

        return self.actor(state).cpu().data.numpy().flatten()

    def train(self, replay_buffer, batch_size=256):

        state, action, reward, next_state, done = replay_buffer.sample(batch_size)

        state = torch.FloatTensor(state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        done = torch.FloatTensor(done).to(self.device)


        next_action = self.actor_target(next_state)

        target_Q = self.critic_target(next_state, next_action)

        target_Q = reward + (1 - done) * self.gamma * target_Q.detach()


        current_Q = self.critic(state, action)

        critic_loss = F.mse_loss(current_Q, target_Q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()


        actor_loss = -self.critic(state, self.actor(state)).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()


        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):

            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )

        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):

            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )

        return actor_loss.item(), critic_loss.item()

    def save(self, filename):

        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic_target": self.critic_target.state_dict(),
        }, filename)


    def load(self, filename):

        checkpoint = torch.load(filename)

        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.actor_target.load_state_dict(checkpoint["actor_target"])
        self.critic_target.load_state_dict(checkpoint["critic_target"])