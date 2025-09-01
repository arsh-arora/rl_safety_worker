import time, numpy as np
from envs.hrc_env import HRCSortingEnv

env = HRCSortingEnv("configs/pune_monsoon.yml", render_mode="human")
obs, _ = env.reset()
for _ in range(2000):
    # sinusoidal joint velocities to stress the shield
    t = _ / 200.0
    a = np.array([np.sin(t), 0.5*np.cos(0.7*t), 0.3*np.sin(1.3*t)], dtype=np.float32)
    obs, rew, term, trunc, info = env.step(a)
    env.render()
    time.sleep(env.dt/2)
env.close()
