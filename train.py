import argparse
import os
import gymnasium as gym

from buffers.replay_buffer import ReplayBuffer
from buffers.rollout_buffer import RolloutBuffer
from trainers.off_policy_trainer import OffPolicyTrainer
from trainers.on_policy_trainer import OnPolicyTrainer
from utils.logger import Logger
from algorithms.registry import make_agent
from envs.vector_env import make_vector_env



def parse_args():

    parser = argparse.ArgumentParser(description="RL Training")

    parser.add_argument("--algo", type=str, default="ddpg")
    parser.add_argument("--env", type=str, default="HalfCheetah-v5")

    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=256)

    parser.add_argument("--buffer_size", type=int, default=int(1e6))

    parser.add_argument("--save_freq", type=int, default=50)

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_envs", type=int, default=1)

    return parser.parse_args()


def main():

    args = parse_args()

    os.makedirs("models", exist_ok=True)

    # env = gym.make(args.env)

    if args.num_envs > 1:
        env = make_vector_env(args.env, args.num_envs)
    else:
        env = gym.make(args.env)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    agent = make_agent(args.algo, state_dim, action_dim, max_action)


    logger = Logger(log_dir=f"logs/{args.algo}_{args.env}")

    if agent.is_off_policy:
        buffer = ReplayBuffer(state_dim, action_dim, args.buffer_size)
        trainer = OffPolicyTrainer(env, agent, buffer, logger)
        trainer.train(episodes=args.episodes, batch_size=args.batch_size)
    else:
        buffer = RolloutBuffer()
        trainer = OnPolicyTrainer(env, agent, buffer, logger)
        trainer.train(episodes=args.episodes)


    logger.close()
    
    agent.save(f"models/{args.algo}_{args.env}_final.pt")

    print("Training finished")


if __name__ == "__main__":
    main()