import json
import numpy as np

with open("part1/results/summary_post.json") as f:
    d = json.load(f)

# Find top config for each algo
best_configs = {}
for c in d['per_config']:
    algo = c['algorithm']
    if algo not in best_configs or c['iqm_return'] > best_configs[algo]['iqm_return']:
        best_configs[algo] = c

print("Best configs:")
for algo, c in best_configs.items():
    print(f"{algo}: lr={c['lr']}, update={c['update_every']}")
    
    # get the seeds for this config
    seeds = [r for r in d['per_run'] if r['algorithm'] == algo and r['lr'] == c['lr'] and r['update_every'] == c['update_every']]
    
    peak_evals = [s['peak_eval_mean'] for s in seeds if s['peak_eval_mean'] is not None]
    if len(peak_evals) >= 3:
        peak_evals = sorted(peak_evals)
        # IQM for 5 seeds: drop 1st and 5th
        iqm = np.mean(peak_evals[1:-1])
        print(f"  Peak IQM: {iqm:.2f} (from {peak_evals})")
