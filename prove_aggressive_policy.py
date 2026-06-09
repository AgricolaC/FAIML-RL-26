import gymnasium as gym
import panda_gym
import numpy as np
from stable_baselines3 import SAC
import warnings
warnings.filterwarnings('ignore')

path_1e3 = "part2/results/sweep_sac_lr1e-3_seed1/best_model.zip"
path_3e4 = "part2/results/sweep_sac_lr3e-4_default_seed1/best_model.zip"

env = gym.make("PandaPush-v3")
env.reset(seed=42)

def evaluate_magnitude(model_path):
    model = SAC.load(model_path, device="cpu")
    magnitudes = []
    
    for _ in range(50):
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            mag = np.linalg.norm(action)
            magnitudes.append(mag)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
    return np.mean(magnitudes)

mag_3e4 = evaluate_magnitude(path_3e4)
mag_1e3 = evaluate_magnitude(path_1e3)

print(f"3e-4 Average Action Magnitude: {mag_3e4:.4f}")
print(f"1e-3 Average Action Magnitude: {mag_1e3:.4f}")
diff = (mag_1e3 - mag_3e4) / mag_3e4 * 100
print(f"1e-3 is {diff:.1f}% more aggressive.")
