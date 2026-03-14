import gymnasium as gym
import numpy as np
from tqdm import tqdm
import os

from algorithms.ddpg.agent import DDPG
from algorithms.ddpg.replay_buffer import ReplayBuffer
from utils.logger import Logger

os.makedirs("models", exist_ok=True)

env = gym.make("HalfCheetah-v5")

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
max_action = float(env.action_space.high[0])

agent = DDPG(state_dim, action_dim, max_action)

replay_buffer = ReplayBuffer(state_dim, action_dim)

logger = Logger()

episodes = 500
batch_size = 256

total_steps = 0

for episode in tqdm(range(episodes)):

    state, _ = env.reset()
    done = False
    episode_reward = 0

    while not done:

        action = agent.select_action(state)

        action = (
            action
            + np.random.normal(0, 0.1, size=action_dim)
        ).clip(-max_action, max_action)

        next_state, reward, terminated, truncated, _ = env.step(action)

        done = terminated or truncated

        replay_buffer.add(state, action, reward, next_state, float(done))

        state = next_state
        episode_reward += reward

        total_steps += 1

        if replay_buffer.size > batch_size:

            actor_loss, critic_loss = agent.train(replay_buffer, batch_size)

            logger.log("loss/actor", actor_loss, total_steps)
            logger.log("loss/critic", critic_loss, total_steps)
    
    logger.log("reward/episode", episode_reward, episode)
    if episode % 50 == 0:
        agent.save(f"models/ddpg_ep{episode}.pt")

print("Training Finished")