import numpy as np
from tqdm import tqdm


class OffPolicyTrainer:

    def __init__(self, env, agent, buffer, logger):

        self.env = env
        self.agent = agent
        self.buffer = buffer
        self.logger = logger

    def train(self, episodes, batch_size):

        total_steps = 0

        for ep in tqdm(range(episodes)):

            state, _ = self.env.reset()
            done = False
            ep_reward = 0

            while not done:

                action = self.agent.select_action(state)

                next_state, reward, terminated, truncated, _ = self.env.step(action)

                done = terminated or truncated

                self.buffer.add(state, action, reward, next_state, done)

                state = next_state
                ep_reward += reward

                total_steps += 1

                if self.buffer.size > batch_size:
                    actor_loss, critic_loss = self.agent.train(self.buffer)

                    self.logger.log("loss/actor", actor_loss, total_steps)
                    self.logger.log("loss/critic", critic_loss, total_steps)

            self.logger.log("reward/episode", ep_reward, ep)