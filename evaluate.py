import argparse
import gymnasium as gym

from utils.video import make_record_env


def make_agent(algo, state_dim, action_dim, max_action):

    if algo == "ddpg":
        from algorithms.ddpg.ddpg import DDPG
        return DDPG(state_dim, action_dim, max_action)

    # elif algo == "td3":
    #     from algorithms.td3.td3 import TD3
    #     return TD3(state_dim, action_dim, max_action)

    else:
        raise ValueError(f"{algo} not supported")


def parse_args():

    parser = argparse.ArgumentParser(description="RL Evaluation")

    parser.add_argument("--algo", type=str, default="ddpg")
    parser.add_argument("--env", type=str, default="HalfCheetah-v4")

    parser.add_argument("--model", type=str, required=True)

    parser.add_argument("--episodes", type=int, default=5)

    parser.add_argument("--record", action="store_true")

    return parser.parse_args()


def main():

    args = parse_args()

    if args.record:
        env = make_record_env(args.env)
    else:
        env = gym.make(args.env)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    agent = make_agent(args.algo, state_dim, action_dim, max_action)

    agent.load(args.model)

    for ep in range(args.episodes):

        state, _ = env.reset()
        done = False
        total_reward = 0

        while not done:

            action = agent.select_action(state)

            next_state, reward, terminated, truncated, _ = env.step(action)

            done = terminated or truncated

            state = next_state
            total_reward += reward

        print(f"Episode {ep} reward: {total_reward}")

    env.close()


if __name__ == "__main__":
    main()