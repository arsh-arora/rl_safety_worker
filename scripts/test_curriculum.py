#!/usr/bin/env python3
"""
Quick test of curriculum learning system
"""
from envs.curriculum_env import CurriculumHRCEnv
import numpy as np

def test_curriculum_progression():
    print("🧪 Testing Curriculum System")
    
    env = CurriculumHRCEnv("configs/tokyo_summer.yml", render_mode=None, safety=False)
    
    # Test each curriculum stage
    for stage in range(5):
        env.curriculum_stage = stage
        env.update_curriculum_params()
        
        obs, _ = env.reset()
        print(f"\n📚 Stage {stage} Test:")
        print(f"  d_min: {env.haz.d_min:.3f}")
        print(f"  max_steps: {env.max_episode_steps}")
        print(f"  human_active: {env.human_active}")
        print(f"  gas_prob: {env.gas_active_prob}")
        
        # Run a few steps
        total_reward = 0
        for i in range(10):
            action = 0.1 * np.random.randn(3)  # Small random actions
            obs, reward, term, trunc, info = env.step(action)
            total_reward += reward
            
            if term or trunc:
                obs, _ = env.reset()
                break
        
        print(f"  avg_reward: {total_reward/10:.3f}")
        
        # Test expert hint
        hint = env.get_expert_action_hint(obs)
        print(f"  expert_hint: [{hint[0]:.2f}, {hint[1]:.2f}, {hint[2]:.2f}]")
    
    print("\n✅ Curriculum system test complete!")

if __name__ == "__main__":
    test_curriculum_progression()