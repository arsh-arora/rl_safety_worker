# envs/curriculum_env.py
"""
Curriculum learning wrapper that progressively increases difficulty
"""
import numpy as np
from envs.hrc_env import HRCSortingEnv

class CurriculumHRCEnv(HRCSortingEnv):
    def __init__(self, cfg_path, render_mode=None, safety=True):
        super().__init__(cfg_path, render_mode, safety)
        
        # Curriculum parameters
        self.curriculum_stage = 0
        self.episodes_in_stage = 0
        self.successful_episodes = 0
        self.stage_switch_threshold = 20  # episodes before considering stage change
        self.success_threshold = 0.7      # success rate to advance stage
        
        # Store original parameters
        self.original_d_min = self.haz.d_min
        self.original_episode_length = 2000
        
        self.reset_curriculum()
    
    def reset_curriculum(self):
        """Reset to curriculum stage 0 - easiest settings"""
        self.curriculum_stage = 0
        self.episodes_in_stage = 0
        self.successful_episodes = 0
        self.update_curriculum_params()
    
    def update_curriculum_params(self):
        """Update environment parameters based on current curriculum stage"""
        if self.curriculum_stage == 0:
            # Stage 0: No human, no gas, long episodes, large safety margins
            self.haz.d_min = self.original_d_min * 1.5  # 50% larger safety margin
            self.max_episode_steps = self.original_episode_length * 2
            self.human_active = False
            self.gas_active_prob = 0.0
            print("📚 Curriculum Stage 0: No hazards, large safety margins")
            
        elif self.curriculum_stage == 1:
            # Stage 1: Stationary human, no gas
            self.haz.d_min = self.original_d_min * 1.2  # 20% larger
            self.max_episode_steps = self.original_episode_length * 1.5
            self.human_active = True
            self.gas_active_prob = 0.0
            print("📚 Curriculum Stage 1: Stationary human, no gas")
            
        elif self.curriculum_stage == 2:
            # Stage 2: Moving human, no gas
            self.haz.d_min = self.original_d_min * 1.1
            self.max_episode_steps = self.original_episode_length
            self.human_active = True
            self.gas_active_prob = 0.0
            print("📚 Curriculum Stage 2: Moving human, no gas")
            
        elif self.curriculum_stage == 3:
            # Stage 3: Moving human, occasional gas
            self.haz.d_min = self.original_d_min
            self.max_episode_steps = self.original_episode_length
            self.human_active = True
            self.gas_active_prob = 0.3
            print("📚 Curriculum Stage 3: Moving human, occasional gas")
            
        else:
            # Stage 4+: Full difficulty
            self.haz.d_min = self.original_d_min
            self.max_episode_steps = self.original_episode_length
            self.human_active = True
            self.gas_active_prob = 0.5
            print("📚 Curriculum Stage 4+: Full difficulty")
    
    def reset(self, seed=None, options=None):
        """Reset with curriculum considerations"""
        obs, info = super().reset(seed, options)
        
        # Override human/gas settings based on curriculum
        if not self.human_active:
            # Move human far away
            self.data.xpos[self.human_body] = np.array([10.0, 10.0, 0.0])
        
        if np.random.random() > self.gas_active_prob:
            self._gas_active = False
        
        # Update safety bubble size for new d_min
        self.model.geom_size[self.dmin_geom, 0] = float(self.haz.d_min)
        
        return obs, info
    
    def step(self, action):
        """Step with curriculum-aware rewards and stage progression"""
        obs, reward, terminated, truncated, info = super().step(action)
        
        # Dense reward shaping for better learning
        reward = self.shape_reward(obs, reward, info)
        
        # Check for episode end
        if terminated or truncated or self.steps >= self.max_episode_steps:
            # Track episode success (survived without major penalties)
            episode_success = (self.steps >= 100 and reward > -50)
            if episode_success:
                self.successful_episodes += 1
            
            self.episodes_in_stage += 1
            
            # Check for curriculum advancement
            if self.episodes_in_stage >= self.stage_switch_threshold:
                success_rate = self.successful_episodes / self.episodes_in_stage
                print(f"📊 Stage {self.curriculum_stage}: {success_rate:.2f} success rate ({self.successful_episodes}/{self.episodes_in_stage})")
                
                if success_rate >= self.success_threshold and self.curriculum_stage < 4:
                    self.curriculum_stage += 1
                    self.episodes_in_stage = 0
                    self.successful_episodes = 0
                    self.update_curriculum_params()
                elif self.episodes_in_stage >= self.stage_switch_threshold * 2:
                    # Reset stage counters but don't advance if struggling
                    self.episodes_in_stage = 0
                    self.successful_episodes = 0
            
            # Override truncated for curriculum
            truncated = (self.steps >= self.max_episode_steps)
        
        return obs, reward, terminated, truncated, info
    
    def shape_reward(self, obs, base_reward, info):
        """Add dense reward shaping to help learning"""
        shaped_reward = base_reward
        
        # Survival bonus (encourage longer episodes)
        shaped_reward += 0.01
        
        # Progress toward conveyor reward (dense)
        ee_pos = obs[6:9]  # End-effector position in observation
        conveyor_pos = np.array([0.8, 0.0, 0.05])
        dist_to_target = np.linalg.norm(ee_pos - conveyor_pos)
        shaped_reward += 0.1 / (1.0 + dist_to_target)  # Inverse distance reward
        
        # Safety margin bonus (reward staying away from human)
        if self.human_active:
            safety_margin = info["dist_human"] - self.haz.d_min
            if safety_margin > 0:
                shaped_reward += 0.05 * min(safety_margin, 0.2)  # Bonus for safety margin
        
        # Smooth action bonus (encourage smooth control)
        if hasattr(self, 'prev_action'):
            action_smoothness = 1.0 - np.linalg.norm(self.prev_action)
            shaped_reward += 0.01 * action_smoothness
        
        return shaped_reward
    
    def get_expert_action_hint(self, obs):
        """Provide action guidance to help exploration (optional use)"""
        ee_pos = obs[6:9]
        conveyor_pos = np.array([0.8, 0.0, 0.05])
        
        # Simple gradient-based guidance toward conveyor
        direction = conveyor_pos - ee_pos
        direction = direction / (np.linalg.norm(direction) + 1e-6)
        
        # Convert 3D direction to joint space (very approximate)
        # This is just a hint, not optimal control
        hint_action = np.array([
            direction[1] * 0.5,  # Base rotation toward target
            direction[0] * 0.3,  # Shoulder toward target  
            -direction[2] * 0.2  # Elbow adjustment
        ])
        
        return np.clip(hint_action, -0.5, 0.5)  # Conservative hints