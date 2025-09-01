import os, argparse
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from envs.hrc_env import HRCSortingEnv

def make_env(cfg_path, render, safety=True):
    return lambda: HRCSortingEnv(cfg_path, render_mode="human" if render else None, safety=safety)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/tokyo_summer.yml")
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--no-safety", action="store_true", help="Disable CBF shield for debugging")
    args = ap.parse_args()

    safety_enabled = not args.no_safety
    print(f"CBF Safety Shield: {'ENABLED' if safety_enabled else 'DISABLED'}")
    
    env = DummyVecEnv([make_env(args.cfg, args.render, safety_enabled)])
    model = PPO("MlpPolicy", env,
                n_steps=2048, batch_size=256, gamma=0.995,
                learning_rate=3e-4, ent_coef=0.01, verbose=1)
    model.learn(total_timesteps=args.steps)
    os.makedirs("checkpoints", exist_ok=True)
    model.save(f"checkpoints/ppo_hrc_{os.path.basename(args.cfg).split('.')[0]}")

    # quick rollout
    obs = env.reset()
    for _ in range(2000):
        action, _ = model.predict(obs, deterministic=False)
        obs, reward, done, info = env.step(action)
