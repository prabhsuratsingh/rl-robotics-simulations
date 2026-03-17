from tqdm import tqdm
import numpy as  np

class OnPolicyTrainer:

    def __init__(self, env, agent, buffer, logger):

        self.env = env
        self.agent = agent
        self.buffer = buffer
        self.logger = logger

    def train(self, episodes):

        for ep in tqdm(range(episodes)):

            state, _ = self.env.reset()
            done = False
            ep_reward = 0

            while not done:

                action, log_prob, value = self.agent.select_action(state)
                action = np.clip(action, -1, 1)

                next_state, reward, terminated, truncated, _ = self.env.step(action)

                done = terminated or truncated

                self.buffer.add(
                    state,
                    action,
                    reward,
                    done,
                    log_prob,
                    value
                )

                state = next_state
                ep_reward += reward

            actor_loss, critic_loss = self.agent.train(self.buffer)

            self.buffer.clear()

            self.logger.log("reward/episode", ep_reward, ep)