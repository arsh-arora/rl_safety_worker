import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from envs.hrc_env import HRCSortingEnv
import collections

# Create environment
env = HRCSortingEnv("configs/pune_monsoon.yml", render_mode=None)
obs, _ = env.reset()

# Data storage
max_points = 1000
times = collections.deque(maxlen=max_points)
dist_human = collections.deque(maxlen=max_points)
dist_gas = collections.deque(maxlen=max_points)
shield_delta = collections.deque(maxlen=max_points)

# Set up the plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
fig.suptitle('Safety Shield Performance Monitor')

# Plot 1: Distances
line_human, = ax1.plot([], [], 'r-', label=f'Human (d_min={env.haz.d_min:.2f}m)', linewidth=2)
line_gas, = ax1.plot([], [], 'orange', label='Gas Zone', linewidth=2)
ax1.axhline(y=env.haz.d_min, color='r', linestyle='--', alpha=0.7, label='Safety Threshold')
ax1.set_ylabel('Distance (m)')
ax1.set_title('Safety Distances Over Time')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Shield intervention
line_shield, = ax2.plot([], [], 'b-', label='Shield Correction ||Δu||', linewidth=2)
ax2.set_ylabel('Shield Correction Magnitude')
ax2.set_xlabel('Time (s)')
ax2.set_title('Control Barrier Function Intervention')
ax2.legend()
ax2.grid(True, alpha=0.3)

t = 0
step_count = 0

def update_plot(frame):
    global t, step_count
    
    # Generate smooth test action
    a = np.array([np.sin(0.7*t), 0.5*np.cos(0.5*t), 0.3*np.sin(1.1*t)], dtype=np.float32)
    obs, rew, term, trunc, info = env.step(a)
    
    # Store data
    times.append(t)
    dist_human.append(info["dist_human"])
    dist_gas.append(info["dist_gas"])
    du = float(np.linalg.norm(info["u_safe"] - info["u_rl"]))
    shield_delta.append(du)
    
    t += env.dt
    step_count += 1
    
    if trunc:
        obs, _ = env.reset()
        t = 0
    
    # Update plots
    if len(times) > 1:
        line_human.set_data(times, dist_human)
        line_gas.set_data(times, dist_gas)
        line_shield.set_data(times, shield_delta)
        
        # Update axes limits
        time_min, time_max = min(times), max(times)
        ax1.set_xlim(time_min, time_max)
        ax2.set_xlim(time_min, time_max)
        
        dist_min = min(min(dist_human), min(dist_gas), 0)
        dist_max = max(max(dist_human), max(dist_gas)) * 1.1
        ax1.set_ylim(dist_min, dist_max)
        
        shield_max = max(shield_delta) * 1.1 if max(shield_delta) > 0 else 0.1
        ax2.set_ylim(0, shield_max)
    
    return line_human, line_gas, line_shield

# Create animation
anim = FuncAnimation(fig, update_plot, interval=20, blit=True, cache_frame_data=False)
plt.tight_layout()
plt.show()