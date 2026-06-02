import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def load_summary(path):
    with open(path, 'r') as f:
        return json.load(f)

d_post = load_summary('results/summary_post.json')

variants = {
    'reinforce': 'REINFORCE (vanilla)',
    'reinforce_fixed': '$\;+$ constant baseline',
    'reinforce_batch': '$\;+$ batch baseline',
    'reinforce_ema': '$\;+$ EMA baseline',
    'ac_mc': 'Actor--Critic (MC)',
    'ac_td': 'Actor--Critic (TD)'
}

def draw_grid_and_labels(ax):
    ax.axhline(100, color='lightgray', linestyle='--')
    ax.axhline(500, color='lightgray', linestyle='--')
    ax.axvline(1.3, color='lightgray', linestyle='--')
    ax.text(2.65, 850, 'sustained-hopper', color='gray', fontsize=10, ha='center', va='center')
    ax.text(0.15, 850, 'stander', color='gray', fontsize=10, ha='center', va='center')
    ax.text(2.65, 300, 'hopper-faller', color='gray', fontsize=10, ha='center', va='center')
    ax.text(0.15, 300, 'stutterer', color='gray', fontsize=10, ha='center', va='center')
    ax.text(2.65, -50, 'leap-crasher', color='gray', fontsize=10, ha='center', va='center')
    ax.text(0.15, -50, 'collapsed', color='gray', fontsize=10, ha='center', va='center')

algo_colors = {
    'reinforce': '#E6194B',
    'reinforce_fixed': '#3CB44B',
    'reinforce_batch': '#42D4F4',
    'reinforce_ema': '#4363D8',
    'ac_mc': '#F58231',
    'ac_td': '#911EB4'
}

fig, axes = plt.subplots(2, 1, figsize=(8, 10), sharex=True)

for i, stage in enumerate(['best', 'final']):
    ax = axes[i]
    draw_grid_and_labels(ax)
    
    for algo_key, color in algo_colors.items():
        algo_runs = [r for r in d_post['per_run'] if r['algorithm'] == algo_key]
        scatter_alpha = 0.4
        scatter_size = 20
        edge_lw = 0.3
                     
        if stage == 'final':
            x_vals = [r['final_velocity'] for r in algo_runs]
            y_vals = [r['final_survival'] for r in algo_runs]
        else:
            x_vals = [r['peak_velocity'] for r in algo_runs]
            y_vals = [r['peak_survival'] for r in algo_runs]
        
        if np.std(x_vals) > 1e-3 and np.std(y_vals) > 1e-3:
            try:
                sns.kdeplot(x=x_vals, y=y_vals, ax=ax, fill=True, color=color, alpha=0.1, levels=3, warn_singular=False, zorder=1)
            except Exception:
                pass
        
        label = variants[algo_key] if i == 0 else None
        ax.scatter(x_vals, y_vals, alpha=scatter_alpha, color=color, s=scatter_size, edgecolor='white', linewidth=edge_lw, zorder=3, label=label)

    ax.set_xlim(-1, 4)
    ax.set_ylim(-200, 1200)
    ax.set_yticks([0, 200, 400, 600, 800, 1000])
    
    # Label Y axis for both since they are stacked
    ax.set_ylabel("Survival (episode length)")
    
    if i == 1:
        ax.set_xlabel("Velocity (return/step - 1)")

handles, labels = axes[0].get_legend_handles_labels()

# Add margin to the top for the legend
plt.tight_layout()
fig.subplots_adjust(top=0.92)

# Add the legend at the top horizontally
fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.95), ncol=3, fontsize=11)

os.makedirs('results', exist_ok=True)
plt.savefig('results/behavior_plane_combined.png', dpi=300, bbox_inches='tight')
plt.close()
