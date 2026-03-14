from algorithms.ddpg.agent import DDPG
from utils.video import make_record_env


env_name = "HalfCheetah-v4"

env = make_record_env(env_name)

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
max_action = float(env.action_space.high[0])

agent = DDPG(state_dim, action_dim, max_action)

agent.load("models/ddpg_ep500.pt")

episodes = 5

for ep in range(episodes):

    state, _ = env.reset()
    done = False
    total_reward = 0

    while not done:

        action = agent.select_action(state)

        next_state, reward, terminated, truncated, _ = env.step(action)

        done = terminated or truncated

        state = next_state
        total_reward += reward

    print(f"Episode {ep} reward:", total_reward)

env.close()