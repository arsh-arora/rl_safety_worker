import numpy as np, argparse, time
from stable_baselines3 import PPO
from envs.hrc_env import HRCSortingEnv

def eval_once(env, model, steps=4000):
    obs, _ = env.reset()
    n_viols = 0; min_dist = 1e9
    total_r = 0
    for _ in range(steps):
        a, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        total_r += r
        min_dist = min(min_dist, info["dist_human"])
        # shield aims at zero, but record near-misses
        if info["dist_human"] < env.haz.d_min:
            n_viols += 1
    return dict(reward=total_r/steps, min_dist=min_dist, violations=n_viols)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/pune_monsoon.yml")
    ap.add_argument("--policy", required=True)
    args = ap.parse_args()

    env = HRCSortingEnv(args.cfg, render_mode=None)
    model = PPO.load(args.policy)
    stats = eval_once(env, model)
    print(stats)
