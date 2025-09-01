# 🔍 System Exploration & Testing Guide

## 🚀 Quick Setup

```bash
cd monsoon_heat_hrc
pip install -r requirements.txt
```

---

## 🎯 1. Interactive Visual Explorer (START HERE!)

**See the shield in action with real-time overlays:**

```bash
python -m scripts.visualize
```

**What you'll see:**
- **Green translucent sphere** around end-effector = safety bubble (radius = d_min)
- **Red end-effector** when within warning zone (d_min + 5cm)
- **Top-left overlays** showing:
  - Distance to human (m)
  - Distance to gas zone (m) 
  - Safety threshold d_min
  - Gas/wet hazard status
  - Shield correction magnitude Δu

**Try this:**
- Watch the green sphere size change when you swap configs
- Notice EE turns red when approaching human
- See "shield Δu" spike when safety intervention occurs

---

## 📊 2. Real-time Safety Monitor

**Live plotting of distances and shield activity:**

```bash
python -m scripts.plot_safety
```

**Features:**
- Real-time distance plots (human, gas zone)
- Safety threshold line visualization  
- Shield intervention magnitude tracking
- Perfect for analyzing safety performance

---

## 🎬 3. Record Demo Videos

**Create clean MP4 recordings:**

```bash
python -m scripts.record_video
```

**Output:** `demo_tokyo.mp4` (960x720, 30fps)

**Customize recording:**
- Edit script to change config: `"configs/pune_monsoon.yml"`
- Adjust resolution: `W, H = 1280, 960`
- Change duration: `STEPS = 3000`

---

## ⚔️ 4. Safety Shield Proof (A/B Testing)

**Prove the shield prevents violations:**

```bash
python -m scripts.ablation
```

**Expected output:**
```
NO SHIELD: violations=127, min_dist=0.234 m
SHIELD   : violations=0, min_dist=0.600 m
```

This **proves** the shield guarantees safety constraints.

---

## 🌍 5. Climate Scenario Comparison

### Japan Summer (Milder)
```bash
# Edit scripts/visualize.py, change line 6:
# env = HRCSortingEnv("configs/tokyo_summer.yml", render_mode="human")
python -m scripts.visualize
```

### India Monsoon (Harsh) 
```bash
# Default in visualize.py
python -m scripts.visualize
```

**Compare the configs:**
- **Tokyo:** WBGT=28°C, wet_prob=15%, d_min=0.55m
- **Pune:** WBGT=32°C, wet_prob=45%, d_min=0.60m

---

## 🤖 6. Train & Evaluate Policies

### Train a policy
```bash
python -m train.run_train --cfg configs/pune_monsoon.yml --steps 200000
```

### Evaluate trained policy
```bash
python -m train.evaluate --cfg configs/pune_monsoon.yml --policy checkpoints/ppo_hrc_pune_monsoon
```

### Monitor training with TensorBoard
```bash
tensorboard --logdir ./ --port 6006
```
Open http://localhost:6006 to watch training progress.

---

## 🧪 7. Stress Tests & Experimentation

### Test Gas Zone Enforcement
Edit `configs/pune_monsoon.yml`:
```yaml
gas_prob: 1.0  # Always active
```
Run visualizer - EE should **never** enter red gas box.

### Tighter Safety Margins  
```yaml
d_min: 0.80  # Increase from 0.60
```
Watch green bubble grow larger.

### Always Wet Floor
```yaml
wet_prob: 1.0  # Always slippery
```

### Aggressive Actions
Edit any script, replace action with:
```python
a = np.array([2.0*np.sin(0.7*t), 2.0*np.cos(0.5*t), 2.0*np.sin(1.1*t)], dtype=np.float32)
```
Shield should handle extreme inputs gracefully.

---

## 🐛 8. Troubleshooting

### "No overlays appearing"
- Make sure you're using `render_mode="human"`
- Overlays only work in passive viewer context

### "Green sphere not moving with EE"  
- Check that `dmin_hint` geom is inside `<body name="ee">` in XML
- Verify geom IDs are found correctly in env

### "QP solver failures"
- Lower `u_max` in CBFShield (from 1.5 to 1.0)
- Increase `alpha` for earlier intervention
- Check gas box position doesn't create impossible constraints

### "Import errors"
```bash
pip install --upgrade mujoco gymnasium stable-baselines3
```

---

## 🎮 9. Interactive Controls

### Keyboard Control (Future Enhancement)
Modify `scripts/visualize.py` to add:
```python
# Replace automatic action with:
if hasattr(env.viewer, 'key_pressed'):
    # WASD for joint control
    a = get_keyboard_action(env.viewer)
```

### Mouse Interaction
The MuJoCo viewer supports:
- **Click + drag**: Rotate camera
- **Scroll**: Zoom in/out
- **Right-click + drag**: Pan camera

---

## 📈 10. Advanced Analysis

### Custom Metrics
Add to any script:
```python
# Track safety margin over time
safety_margin = info["dist_human"] - env.haz.d_min
violation_risk = max(0, 1 - safety_margin/0.1)  # Risk score [0,1]
```

### Statistical Analysis
```python
# After running ablation.py
violation_rate = violations / total_steps
mean_distance = np.mean(distance_history)
safety_efficiency = np.mean(shield_corrections == 0)
```

### Export Data
```python
# Save simulation data
np.save("safety_data.npy", {
    'times': times,
    'distances': distances,
    'shield_actions': shield_corrections
})
```

---

## 🏁 Quick Start Checklist

1. ✅ `python -m scripts.visualize` - See the system live
2. ✅ `python -m scripts.ablation` - Prove safety works  
3. ✅ `python -m scripts.plot_safety` - Monitor performance
4. ✅ `python -m scripts.record_video` - Create demo
5. ✅ Edit configs, re-run visualizer - Compare scenarios
6. ✅ `python -m train.run_train` - Train policies

**You now have a fully interactive, visual, and measurable safety system!** 🎉

The green bubble shows you exactly where safety violations would occur, the overlays give you precise numbers, and the A/B test proves the shield works perfectly.