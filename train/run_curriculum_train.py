import os, argparse
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from envs.curriculum_env import CurriculumHRCEnv

class CurriculumCallback(BaseCallback):
    """Callback to monitor curriculum progression"""
    
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_count = 0
        self.last_stage = 0
    
    def _on_step(self) -> bool:
        return True  # Required abstract method
    
    def _on_rollout_end(self) -> bool:
        # Get curriculum info from environment
        if hasattr(self.training_env.envs[0], 'curriculum_stage'):
            current_stage = self.training_env.envs[0].curriculum_stage
            if current_stage != self.last_stage:
                print(f"🎓 CURRICULUM ADVANCED TO STAGE {current_stage}")
                self.last_stage = current_stage
                
                # Log to tensorboard if available
                if hasattr(self, 'logger'):
                    self.logger.record("curriculum/stage", current_stage)
        return True

def make_curriculum_env(cfg_path, render, safety=True):
    return lambda: CurriculumHRCEnv(cfg_path, render_mode="human" if render else None, safety=safety)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/tokyo_summer.yml")
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--no-safety", action="store_true", help="Disable CBF shield")
    args = ap.parse_args()

    safety_enabled = not args.no_safety
    print(f"🚀 Starting Curriculum Training")
    print(f"Config: {args.cfg}")
    print(f"CBF Safety Shield: {'ENABLED' if safety_enabled else 'DISABLED'}")
    print(f"Total Steps: {args.steps:,}")
    
    # Create curriculum environment
    env = DummyVecEnv([make_curriculum_env(args.cfg, args.render, safety_enabled)])
    
    # More learning-friendly PPO parameters
    model = PPO(
        "MlpPolicy", 
        env,
        n_steps=2048,           # Standard rollout length
        batch_size=256,         # Reasonable batch size
        gamma=0.995,            # High discount for long-term learning
        learning_rate=5e-4,     # Slightly higher LR for faster learning
        ent_coef=0.02,          # Higher entropy for exploration
        clip_range=0.2,         # Standard clipping
        max_grad_norm=1.0,      # Gradient clipping
        gae_lambda=0.95,        # Standard GAE
        verbose=1,
        tensorboard_log="./tb_logs/curriculum"
    )
    
    # Setup callbacks
    curriculum_callback = CurriculumCallback(verbose=1)
    
    # Checkpointing
    os.makedirs("checkpoints", exist_ok=True)
    
    print(f"\n🎯 Training will progress through curriculum stages:")
    print(f"Stage 0: No hazards, large safety margins")
    print(f"Stage 1: Stationary human, no gas")
    print(f"Stage 2: Moving human, no gas") 
    print(f"Stage 3: Moving human, occasional gas")
    print(f"Stage 4+: Full difficulty")
    print(f"\nStarting training...")
    
    try:
        model.learn(
            total_timesteps=args.steps, 
            callback=curriculum_callback,
            progress_bar=True
        )
        
        # Save final model
        config_name = os.path.basename(args.cfg).split('.')[0]
        safety_suffix = "_safe" if safety_enabled else "_unsafe"
        model_name = f"checkpoints/ppo_curriculum_{config_name}{safety_suffix}"
        
        model.save(model_name)
        print(f"✅ Training completed! Model saved as {model_name}")
        
        # Final curriculum status
        final_stage = env.envs[0].curriculum_stage
        print(f"🎓 Final curriculum stage reached: {final_stage}")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        # Emergency save
        model.save("checkpoints/curriculum_emergency")
        raise e
    finally:
        env.close()