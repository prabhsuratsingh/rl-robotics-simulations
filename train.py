import argparse
import os
import gymnasium as gym
import numpy as np

from buffers.replay_buffer import ReplayBuffer
from trainers.off_policy_trainer import OffPolicyTrainer
from utils.logger import Logger


def make_agent(algo, state_dim, action_dim, max_action):

    if algo == "ddpg":
        from algorithms.ddpg.ddpg import DDPG
        return DDPG(state_dim, action_dim, max_action)

    elif algo == "td3":
        from algorithms.td3.td3 import TD3
        return TD3(state_dim, action_dim, max_action)

    else:
        raise ValueError(f"Algorithm {algo} not supported")


def parse_args():

    parser = argparse.ArgumentParser(description="RL Training")

    parser.add_argument("--algo", type=str, default="ddpg")
    parser.add_argument("--env", type=str, default="HalfCheetah-v5")

    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=256)

    parser.add_argument("--buffer_size", type=int, default=int(1e6))

    parser.add_argument("--save_freq", type=int, default=50)

    parser.add_argument("--seed", type=int, default=0)

    return parser.parse_args()


def main():

    args = parse_args()

    os.makedirs("models", exist_ok=True)

    env = gym.make(args.env)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    agent = make_agent(args.algo, state_dim, action_dim, max_action)

    buffer = ReplayBuffer(state_dim, action_dim, args.buffer_size)

    logger = Logger(log_dir=f"logs/{args.algo}_{args.env}")

    trainer = OffPolicyTrainer(env, agent, buffer, logger)

    trainer.train(
        episodes=args.episodes,
        batch_size=args.batch_size
    )

    logger.close()
    
    agent.save(f"models/{args.algo}_final.pt")

    print("Training finished")


if __name__ == "__main__":
    main()