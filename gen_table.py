import json
import numpy as np

with open("part2/results/summary_per_config.json") as f:
    d = json.load(f)

def get_row(strategy, train_env, n_seeds=None):
    res = {}
    for c in d:
        if c['algorithm'] == 'sac' and c['train_env'] == train_env and c['strategy'] == strategy:
            if n_seeds is None or c.get('n_seeds') == n_seeds:
                mean_suc = c['target_eval']['success_rate']['mean']
                med_suc = c['target_eval']['success_rate']['median']
                mean_ret = c['target_eval']['return']['mean']
                std_ret = c['target_eval']['return']['std']
                res[c['lr']] = f"${mean_suc:.2f}$ (${med_suc:.2f}$) & ${mean_ret:.2f}\\pm{std_ret:.2f}$"
    return res

lower = get_row('none', 'source', 6)
lower_1e3 = get_row('none', 'source', 3)
upper = get_row('none', 'target')
udr_narrow = get_row('udr_0.5-2.0', 'source')
udr_bracket = get_row('udr_0.5-5.5', 'source')
udr_wide = get_row('udr_0.1-15.0', 'source')
adr = get_row('adr_0.1-15.0', 'source')

# The lower bound has n=6 for 3e-4, but n=3 for 1e-3
print(f"Source\\rightarrowtarget (lower bound) & {lower_1e3['1e-3']} & {lower['3e-4']} \\\\")
print(f"Target\\rightarrowtarget (upper bound) & {upper['1e-3']} & {upper['3e-4']} \\\\")
print("\\midrule")
print(f"UDR $[0.5,2.0]$ (neg.\\ control)        & {udr_narrow['1e-3']} & {udr_narrow['3e-4']} \\\\")
print(f"UDR $[0.5,5.5]$ (brackets target)      & {udr_bracket['1e-3']} & {udr_bracket['3e-4']} \\\\")
print(f"UDR $[0.1,15.0]$ (over-wide)           & {udr_wide['1e-3']} & {udr_wide['3e-4']} \\\\")
print(f"ADR $[0.1,15.0]$                       & {adr['1e-3']} & {adr['3e-4']} \\\\")
