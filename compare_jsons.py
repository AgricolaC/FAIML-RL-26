import json

with open("part2/results/summary_per_config_v1.json") as f:
    v1 = json.load(f)
with open("part2/results/summary_per_config_v2.json") as f:
    v2 = json.load(f)

def get_target_success(data, algo, env, strat, lr, n_seeds=None):
    for c in data:
        if c['algorithm'] == algo and c['train_env'] == env and c['strategy'] == strat and c['lr'] == lr:
            if n_seeds is None or c.get('n_seeds') == n_seeds:
                return c['target_eval']['success_rate']['mean']
    return None

configs_to_check = [
    ("sac", "source", "none", "3e-4", 6),
    ("sac", "target", "none", "3e-4", 3),
    ("sac", "source", "none", "1e-3", 3),
    ("sac", "target", "none", "1e-3", 3),
    ("sac", "source", "udr_0.5-2.0", "3e-4", 3),
    ("sac", "source", "udr_0.5-5.5", "3e-4", 3),
    ("sac", "source", "udr_0.1-15.0", "3e-4", 3),
    ("sac", "source", "udr_0.5-2.0", "1e-3", 3),
    ("sac", "source", "udr_0.5-5.5", "1e-3", 3),
    ("sac", "source", "udr_0.1-15.0", "1e-3", 3),
    ("sac", "source", "adr_0.1-15.0", "3e-4", 3),
    ("sac", "source", "adr_0.1-15.0", "1e-3", 3),
]

print(f"{'Config':<50} | {'V1 Success':<12} | {'V2 Success':<12} | {'Diff':<10}")
print("-" * 90)

for algo, env, strat, lr, n in configs_to_check:
    name = f"{algo} {env} {strat} {lr} (n={n})"
    s1 = get_target_success(v1, algo, env, strat, lr, n)
    s2 = get_target_success(v2, algo, env, strat, lr, n)
    
    if s1 is None or s2 is None:
        print(f"{name:<50} | {'N/A':<12} | {'N/A':<12} | {'N/A':<10}")
        continue
        
    diff = s2 - s1
    print(f"{name:<50} | {s1:<12.4f} | {s2:<12.4f} | {diff:>+8.4f}")

