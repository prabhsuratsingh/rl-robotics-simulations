from tqdm import tqdm
import numpy as  np

class OnPolicyTrainer:

    def __init__(self, env, agent, buffer, logger):

        self.env = env
        self.agent = agent
        self.buffer = buffer
        self.logger = logger

    # def train(self, episodes):

    #     for ep in tqdm(range(episodes)):

    #         state, _ = self.env.reset()
    #         done = False
    #         ep_reward = 0

    #         while not done:

    #             action, log_prob, value = self.agent.select_action(state)
    #             action = np.clip(action, -1, 1)

    #             next_state, reward, terminated, truncated, _ = self.env.step(action)

    #             done = terminated or truncated

    #             self.buffer.add(
    #                 state,
    #                 action,
    #                 reward,
    #                 done,
    #                 log_prob,
    #                 value
    #             )

    #             state = next_state
    #             ep_reward += reward

    #         actor_loss, critic_loss = self.agent.train(self.buffer)

    #         self.buffer.clear()

    #         self.logger.log("reward/episode", ep_reward, ep)

    def train(self, episodes):

        state, _ = self.env.reset()

        for ep in range(episodes):

            done = np.zeros(self.env.num_envs)
            ep_rewards = np.zeros(self.env.num_envs)

            while not done.all():

                actions = []
                log_probs = []
                values = []

                for s in state:
                    a, lp, v = self.agent.select_action(s)
                    actions.append(a)
                    log_probs.append(lp)
                    values.append(v)

                actions = np.array(actions)

                next_state, rewards, terminated, truncated, _ = self.env.step(actions)

                done = terminated | truncated

                for i in range(self.env.num_envs):
                    self.buffer.add(
                        state[i],
                        actions[i],
                        rewards[i],
                        done[i],
                        log_probs[i],
                        values[i]
                    )

                state = next_state
                ep_rewards += rewards

            actor_loss, critic_loss = self.agent.train(self.buffer)

            self.buffer.clear()

            print(f"Episode {ep}, reward: {ep_rewards.mean()}")
            self.logger.log("reward/episode", ep_rewards.mean(), ep)