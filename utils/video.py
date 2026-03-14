import gymnasium as gym
import os


def make_record_env(env_name, video_folder="videos"):

    os.makedirs(video_folder, exist_ok=True)

    env = gym.make(env_name, render_mode="rgb_array")

    env = gym.wrappers.RecordVideo(
        env,
        video_folder=video_folder,
        episode_trigger=lambda e: True
    )

    return env