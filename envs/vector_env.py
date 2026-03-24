import gymnasium as gym


def make_env(env_name, seed):

    def _init():
        env = gym.make(env_name)
        env.reset(seed=seed)
        return env

    return _init


def make_vector_env(env_name, num_envs, seed=0):

    return gym.vector.SyncVectorEnv(
        [make_env(env_name, seed + i) for i in range(num_envs)]
    )