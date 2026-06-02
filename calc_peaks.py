import json
import numpy as np

with open('part1/results/summary_post.json') as f:
    d = json.load(f)

configs = [
    ("reinforce", 0.001, 5),
    ("reinforce_fixed", 0.001, 5),
    ("reinforce_batch", 0.0001, 1),
    ("reinforce_ema", 0.0001, 1),
    ("ac_mc", 0.001, 5),
    ("ac_td", 0.0001, 1)
]

for algo, lr, upd in configs:
    # Get peak returns for the 5 seeds
    best_returns = []
    final_returns = []
    drawdowns = []
    
    for run in d['per_run']:
        if run['algorithm'] == algo and run['lr'] == lr and run['update_every'] == upd:
            best_returns.append(run['peak_eval_mean'])
            final_returns.append(run['final_eval_mean'])
            drawdowns.append(run['drawdown'])
            
    best_returns.sort()
    final_returns.sort()
    drawdowns.sort()
    
    peak_iqm = np.mean(best_returns[1:-1])
    final_iqm = np.mean(final_returns[1:-1])
    draw_iqm = np.mean(drawdowns[1:-1])
    
    print(f"{algo}: Peak IQM={peak_iqm:.1f}, Final IQM={final_iqm:.1f}, Drawdown={draw_iqm:.3f}")

