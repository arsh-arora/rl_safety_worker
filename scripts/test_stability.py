import numpy as np
from envs.hrc_env import HRCSortingEnv

print("Testing environment stability without safety shield...")

# Test without shield first
env = HRCSortingEnv("configs/pune_monsoon.yml", render_mode=None, safety=False)
obs, _ = env.reset()

for i in range(1000):
    # Simple sinusoidal action
    t = i * env.dt
    action = 0.1 * np.array([np.sin(t), np.cos(1.2*t), np.sin(1.5*t)], dtype=np.float32)
    obs, reward, term, trunc, info = env.step(action)
    
    if i % 100 == 0:
        print(f"Step {i}: obs_valid={not np.any(np.isnan(obs))}, reward={reward:.3f}")
    
    if np.any(np.isnan(obs)):
        print(f"NaN detected at step {i}")
        break
    
    if trunc:
        obs, _ = env.reset()

print("Basic stability test complete. Now testing with shield...")

# Test with shield
env = HRCSortingEnv("configs/pune_monsoon.yml", render_mode=None, safety=True)
obs, _ = env.reset()

for i in range(1000):
    # Simple sinusoidal action
    t = i * env.dt
    action = 0.1 * np.array([np.sin(t), np.cos(1.2*t), np.sin(1.5*t)], dtype=np.float32)
    obs, reward, term, trunc, info = env.step(action)
    
    if i % 100 == 0:
        print(f"Step {i}: obs_valid={not np.any(np.isnan(obs))}, reward={reward:.3f}")
    
    if np.any(np.isnan(obs)):
        print(f"NaN detected at step {i} with shield")
        break
    
    if trunc:
        obs, _ = env.reset()

print("Shield stability test complete.")