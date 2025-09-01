import time, numpy as np
from envs.hrc_env import HRCSortingEnv

print("Running visualization - watch the green safety bubble around the end-effector!")
print("Red end-effector = within warning zone")
print("Press Ctrl+C to exit")

env = HRCSortingEnv("configs/pune_monsoon.yml", render_mode="human")
obs, _ = env.reset()

step_hz = int(1.0 / env.dt)
t = 0

try:
    while True:
        # Drive with a smooth test action; replace with policy later
        a = np.array([np.sin(0.6*t), 0.5*np.cos(0.4*t), 0.3*np.sin(0.9*t)], dtype=np.float32)
        obs, rew, term, trunc, info = env.step(a)

        # Print info to console instead of overlays for mjpython compatibility
        if env.steps % 50 == 0:  # Print every 50 steps
            du = float(np.linalg.norm(info["u_safe"] - info["u_rl"]))
            print(f"t={t:.2f}s | Human: {info['dist_human']:.3f}m | Gas: {info['dist_gas']:.3f}m | "
                  f"d_min: {env.haz.d_min:.3f}m | Shield Δu: {du:.3f} | Gas: {env._gas_active} | Wet: {env._wet_active}")

        env.render()
        t += env.dt
        if trunc: 
            obs, _ = env.reset()
            t = 0
        time.sleep(env.dt/2)
        
except KeyboardInterrupt:
    print("\nVisualization stopped.")
    env.close()