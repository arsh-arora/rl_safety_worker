#!/usr/bin/env python3
"""
Test script to validate training stability improvements.
Tests both with and without CBF shield to isolate instability sources.
"""

import numpy as np
import time
from envs.hrc_env import HRCSortingEnv

def test_environment_stability(config_path, safety_enabled, test_name, duration=30.0):
    """Test environment stability over a period of time with various actions."""
    print(f"\n{'='*60}")
    print(f"TESTING: {test_name}")
    print(f"Config: {config_path}")
    print(f"Safety Shield: {'ENABLED' if safety_enabled else 'DISABLED'}")
    print(f"Duration: {duration}s")
    print(f"{'='*60}")
    
    env = HRCSortingEnv(config_path, render_mode=None, safety=safety_enabled)
    obs, _ = env.reset()
    
    start_time = time.time()
    step_count = 0
    instability_count = 0
    episode_count = 1
    
    # Test different action patterns
    action_patterns = [
        ("Small Random", lambda t: 0.1 * np.random.randn(3)),
        ("Medium Sinusoidal", lambda t: 0.3 * np.array([np.sin(t), np.cos(1.2*t), np.sin(1.5*t)])),
        ("Large Random", lambda t: 0.8 * np.random.randn(3)),
        ("Aggressive Sinusoidal", lambda t: 0.7 * np.array([np.sin(3*t), np.cos(2.5*t), np.sin(4*t)])),
    ]
    
    pattern_idx = 0
    pattern_switch_time = duration / len(action_patterns)
    current_pattern_name, current_pattern = action_patterns[0]
    
    print(f"Starting with pattern: {current_pattern_name}")
    
    try:
        while time.time() - start_time < duration:
            elapsed = time.time() - start_time
            
            # Switch action patterns periodically
            new_pattern_idx = int(elapsed / pattern_switch_time)
            if new_pattern_idx != pattern_idx and new_pattern_idx < len(action_patterns):
                pattern_idx = new_pattern_idx
                current_pattern_name, current_pattern = action_patterns[pattern_idx]
                print(f"[{elapsed:.1f}s] Switching to pattern: {current_pattern_name}")
            
            # Generate action
            t = step_count * env.dt
            action = current_pattern(t)
            action = np.clip(action, -1, 1)  # Ensure bounds
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            step_count += 1
            
            # Check for instability
            if info.get("instability", False):
                instability_count += 1
                print(f"[{elapsed:.1f}s] INSTABILITY #{instability_count} detected at step {step_count}")
            
            # Handle episode reset
            if terminated or truncated:
                if not info.get("instability", False):
                    print(f"[{elapsed:.1f}s] Episode {episode_count} completed normally ({step_count} steps)")
                
                obs, _ = env.reset()
                episode_count += 1
                step_count = 0
                
                if episode_count > 20:  # Prevent runaway resets
                    print("Too many episode resets - stopping test")
                    break
            
            # Progress update
            if step_count > 0 and step_count % 1000 == 0:
                print(f"[{elapsed:.1f}s] {step_count} steps completed, pattern: {current_pattern_name}")
                
    except KeyboardInterrupt:
        print("\nTest interrupted by user")
    except Exception as e:
        print(f"\nTest failed with exception: {e}")
        instability_count += 1
    finally:
        env.close()
    
    # Results
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"TEST RESULTS: {test_name}")
    print(f"{'='*60}")
    print(f"Duration: {total_time:.2f}s")
    print(f"Total Steps: {step_count}")
    print(f"Episodes: {episode_count}")
    print(f"Instabilities: {instability_count}")
    print(f"Steps/Second: {step_count/total_time:.1f}")
    
    if instability_count == 0:
        print("✅ STABLE - No instabilities detected")
    else:
        print(f"⚠️  UNSTABLE - {instability_count} instabilities detected")
    
    return instability_count == 0

def main():
    configs = [
        "configs/tokyo_summer.yml",
        "configs/pune_monsoon.yml"
    ]
    
    results = {}
    
    for config in configs:
        config_name = config.split('/')[-1].replace('.yml', '')
        results[config_name] = {}
        
        # Test without safety shield first
        results[config_name]['no_shield'] = test_environment_stability(
            config, False, f"{config_name.upper()} - No Shield", duration=20.0
        )
        
        # Test with safety shield
        results[config_name]['with_shield'] = test_environment_stability(
            config, True, f"{config_name.upper()} - With Shield", duration=20.0
        )
    
    # Summary
    print(f"\n{'='*80}")
    print("FINAL SUMMARY")
    print(f"{'='*80}")
    
    all_stable = True
    for config_name, config_results in results.items():
        print(f"\n{config_name.upper()}:")
        for test_type, is_stable in config_results.items():
            status = "✅ STABLE" if is_stable else "❌ UNSTABLE"
            print(f"  {test_type}: {status}")
            if not is_stable:
                all_stable = False
    
    print(f"\nOVERALL: {'✅ ALL TESTS PASSED' if all_stable else '❌ SOME TESTS FAILED'}")
    
    if all_stable:
        print("\n🎉 Environment is stable! Ready for training.")
        print("Run: python -m train.run_train --cfg configs/pune_monsoon.yml --steps 50000")
    else:
        print("\n🔧 Further debugging needed. Check instability patterns above.")

if __name__ == "__main__":
    main()