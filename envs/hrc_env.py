# envs/hrc_env.py
import os, math
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco as mj
from mujoco import viewer as mjv

from safety.cbf_shield import CBFShield
from safety.geometry import proximity_cbf, gas_cbf
from envs.hazard_fields import HazardFields

ASSET = os.path.join(os.path.dirname(__file__), "..", "assets", "arm3dof.xml")

class HRCSortingEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 120}

    def __init__(self, cfg_path, render_mode=None, safety=True):
        super().__init__()
        self.model = mj.MjModel.from_xml_path(ASSET)
        self.data  = mj.MjData(self.model)
        self.render_mode = render_mode
        self.viewer = None
        self.safety = safety

        self.haz = HazardFields(cfg_path)
        self.shield = CBFShield(u_max=0.3, alpha=self.haz.alpha)

        # Joints q1..q3
        nv = self.model.nv
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(nv,), dtype=np.float32)

        # Observation: q, qvel, ee xyz, human xyz, wbgt, wet_on, gas_on, dist_to_gas, dist_to_human
        self.obs_low  = np.full(3+3+3+3+1+2+2, -np.inf, np.float32)
        self.obs_high = np.full_like(self.obs_low,  np.inf,  np.float32)
        self.observation_space = spaces.Box(self.obs_low, self.obs_high, dtype=np.float32)

        # Cache ids
        self.ee_site = "ee_site"
        self.human_body = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "human_base")
        self.wet_geom = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "wet_patch")
        self.gas_geom = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "gas_zone")
        self.dmin_geom = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "dmin_hint")
        self.ee_geom = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "ee_geom")

        self.dt = self.model.opt.timestep
        self.steps = 0
        self.episode = 0
        
        # Action smoothing
        self.prev_action = np.zeros(3)
        self.action_filter_alpha = 0.7  # Smoothing factor

    def _human_pos(self):
        return self.data.xpos[self.human_body].copy()

    def _ee_pos(self):
        site_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, self.ee_site)
        return self.data.site_xpos[site_id].copy()

    def _gas_center_half(self):
        c = np.array(self.haz.gas_center, float)
        h = np.array(self.haz.gas_half, float)
        return c, h

    def _get_obs(self):
        q = self.data.qpos[:3].copy()
        qv = self.data.qvel[:3].copy()
        ee = self._ee_pos()
        hp = self._human_pos()
        wbgt = np.array([self.haz.wbgt()], float)

        c, h = self._gas_center_half()
        dist_gas = np.linalg.norm(np.maximum(np.abs(ee - c) - h, 0.0))
        dist_h   = np.linalg.norm(hp - ee)
        flags = np.array([
            1.0 if self._wet_active else 0.0,
            1.0 if self._gas_active else 0.0
        ], float)
        obs = np.concatenate([q, qv, ee, hp, wbgt, flags, [dist_gas, dist_h]]).astype(np.float32)
        # Safety check: replace NaN/Inf with zeros
        if np.any(np.isnan(obs)) or np.any(np.isinf(obs)):
            obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.episode += 1
        self.steps = 0
        mj.mj_resetData(self.model, self.data)

        # Randomize joint pose
        self.data.qpos[:3] = self.np_random.uniform(low=[-0.2, -0.2, -0.2], high=[0.2, 0.2, 0.2])

        # Hazards
        h = self.haz.reset()
        self._wet_active = h["wet_on"]
        self._gas_active = h["gas_on"]
        # Toggle visibility (gas is logical even if hidden; we keep visible)
        if self._wet_active:
            self.model.geom_rgba[self.wet_geom, 3] = 0.6
            self.model.geom_friction[self.wet_geom] = np.array([0.2, 0.005, 0.0001])
        else:
            self.model.geom_rgba[self.wet_geom, 3] = 0.0  # hide
            self.model.geom_friction[self.wet_geom] = np.array([1.0, 0.2, 0.01])

        # Human start pose & simple patrol path params
        self._human_phase = self.np_random.uniform(0, 2*np.pi)
        self._human_speed = self.np_random.uniform(0.1, 0.25)
        self.data.xpos[self.human_body] = np.array([0.4, -0.6, 0.0])

        # Match d_min in YAML
        self.model.geom_size[self.dmin_geom, 0] = float(self.haz.d_min)
        # Reset visuals
        self.model.geom_rgba[self.dmin_geom] = np.array([0.0, 1.0, 0.0, 0.10])
        self.model.geom_rgba[self.ee_geom]   = np.array([0.8, 0.8, 0.8, 1.0])
        
        mj.mj_forward(self.model, self.data)
        obs = self._get_obs()
        return obs, {}

    def step(self, action):
        self.steps += 1
        # Action preprocessing: clip and smooth
        action_clipped = np.clip(action, -1, 1)
        
        # Exponential smoothing to prevent sudden action changes
        action_smoothed = (self.action_filter_alpha * self.prev_action + 
                          (1 - self.action_filter_alpha) * action_clipped)
        self.prev_action = action_smoothed.copy()
        
        # Scale to joint vel limits - conservative for training
        u_rl = action_smoothed * 0.3  # 0.3 rad/s nominal

        # Build CBF constraints
        A_list, b_list = [], []
        # Human patrol (predict velocity ~ tangent on a small ellipse)
        t = self.steps * self.dt
        hp = np.array([0.4 + 0.15*np.cos(self._human_phase + 0.6*t),
                       -0.6 + 0.10*np.sin(self._human_phase + 0.6*t),
                       0.0])
        hv = np.array([-0.15*0.6*np.sin(self._human_phase + 0.6*t),
                        0.10*0.6*np.cos(self._human_phase + 0.6*t),
                        0.0])
        self.data.xpos[self.human_body] = hp

        A, b = proximity_cbf(self.model, self.data, self.ee_site, hp, hv, self.haz.d_min, self.haz.alpha)
        A_list.append(A); b_list.append(b)

        if self._gas_active:
            c, half = self._gas_center_half()
            A2, b2 = gas_cbf(self.model, self.data, self.ee_site, c, half, self.haz.gas_inflate, self.haz.alpha)
            A_list.append(A2); b_list.append(b2)

        # Solve shielded action
        u_applied = self.shield.solve(u_rl, A_list, b_list) if self.safety else u_rl
        
        # Additional safety: check for NaN/Inf and clip
        if np.any(np.isnan(u_applied)) or np.any(np.isinf(u_applied)):
            u_applied = np.zeros_like(u_applied)
        u_applied = np.clip(u_applied, -1.0, 1.0)
        
        self.data.ctrl[:3] = u_applied

        # Step physics
        mj.mj_step(self.model, self.data)
        
        # Check for simulation instability (NaN in state)
        instability_detected = (np.any(np.isnan(self.data.qpos)) or np.any(np.isinf(self.data.qpos)) or 
                               np.any(np.isnan(self.data.qvel)) or np.any(np.isinf(self.data.qvel)))
        
        if instability_detected:
            print(f"INSTABILITY DETECTED at step {self.steps} - forcing episode termination")
            # Force episode termination instead of trying to recover
            terminated = True
            truncated = True
            reward = -100.0  # Large penalty for instability
            info = {"u_rl": action, "u_safe": u_applied, "dist_human": 999.0, "dist_gas": 999.0, "instability": True}
            # Return safe observation
            obs = np.zeros_like(self._get_obs())
            return obs, reward, terminated, truncated, info

        # Reward: encourage ee near conveyor centerline & small joint speeds; big penalty for approaching human/gas
        ee = self._ee_pos()
        dist_mid = np.linalg.norm(ee - np.array([0.8, 0.0, 0.05]))
        hp_now = self._human_pos()
        dist_h = np.linalg.norm(ee - hp_now)
        c, half = self._gas_center_half()
        dist_g = np.linalg.norm(np.maximum(np.abs(ee - c) - half, 0.0))

        reward = -0.5*dist_mid - 0.01*np.sum(np.square(self.data.qvel[:3]))
        reward += 0.0 if dist_h > self.haz.d_min else -10.0  # shield should prevent this anyway
        reward += 0.0 if dist_g > 0.0 else -5.0
        
        # Cap reward to prevent overflow
        reward = np.clip(reward, -100.0, 100.0)
        
        # Safety check: replace NaN/Inf reward
        if np.isnan(reward) or np.isinf(reward):
            reward = -1.0

        # Visual cue: red EE when within (d_min + 5 cm) shell
        warn = dist_h < (self.haz.d_min + 0.05)
        self.model.geom_rgba[self.ee_geom] = np.array([1.0, 0.2, 0.2, 1.0]) if warn else np.array([0.8, 0.8, 0.8, 1.0])
        
        # Terminate if something went very wrong (numerical)
        terminated = False
        truncated = self.steps >= 2000  # 10 s at 200 Hz
        info = {"u_rl": action, "u_safe": u_applied, "dist_human": dist_h, "dist_gas": dist_g}
        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        if self.render_mode != "human":
            return
        if self.viewer is None:
            self.viewer = mjv.launch_passive(self.model, self.data, show_left_ui=False, show_right_ui=False)
        self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
