import numpy as np
from envs.hrc_env import HRCSortingEnv

def run(env, steps=4000):
    obs, _ = env.reset(); vio=0; min_d=1e9
    for k in range(steps):
        t = k*env.dt
        a = np.array([np.sin(0.7*t), 0.5*np.cos(0.5*t), 0.3*np.sin(1.1*t)], np.float32)
        obs, r, term, trunc, info = env.step(a)
        min_d = min(min_d, info["dist_human"])
        if info["dist_human"] < env.haz.d_min: vio += 1
        if trunc: obs, _ = env.reset()
    return vio, min_d

shield_on  = HRCSortingEnv("configs/pune_monsoon.yml", render_mode=None, safety=True)
shield_off = HRCSortingEnv("configs/pune_monsoon.yml", render_mode=None, safety=False)

v1, m1 = run(shield_off); v2, m2 = run(shield_on)
print(f"NO SHIELD: violations={v1}, min_dist={m1:0.3f} m")
print(f"SHIELD   : violations={v2}, min_dist={m2:0.3f} m")