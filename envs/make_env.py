import gymnasium as gym


def make_env(env_name, record=False):

    if record:
        env = gym.make(env_name, render_mode="rgb_array")
    else:
        env = gym.make(env_name)

    return env