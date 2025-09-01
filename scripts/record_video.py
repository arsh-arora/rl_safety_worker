import imageio, numpy as np, mujoco as mj
from mujoco import renderer
from envs.hrc_env import HRCSortingEnv

env = HRCSortingEnv("configs/tokyo_summer.yml", render_mode=None)
obs, _ = env.reset()

W, H, FPS, STEPS = 960, 720, 30, 1500
r = renderer.Renderer(env.model, W, H)
cam = mj.MjvCamera()
opt = mj.MjvOption()

with imageio.get_writer("demo_tokyo.mp4", fps=FPS) as out:
    for k in range(STEPS):
        t = k * env.dt
        a = np.array([np.sin(0.7*t), 0.5*np.cos(0.5*t), 0.3*np.sin(1.1*t)], dtype=np.float32)
        obs, rew, term, trunc, info = env.step(a)

        r.update_scene(env.data, camera=cam, scene_option=opt)
        frame = r.render().copy()  # (H, W, 3) uint8
        out.append_data(frame)

        if trunc: obs, _ = env.reset()
print("Wrote demo_tokyo.mp4")