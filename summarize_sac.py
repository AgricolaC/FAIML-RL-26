import json

with open("part2/results/summary_per_config.json") as f:
    d = json.load(f)

print("=== SAC LOWER BOUNDS (Source-trained, Target-evaluated) ===")
for c in d:
    if c['algorithm'] == 'sac' and c['train_env'] == 'source' and c['strategy'] == 'none':
        print(f"LR: {c['lr']}, Seeds: {c['n_seeds']}, Success Mean: {c['target_eval']['success_rate']['mean']:.2f}, Median: {c['target_eval']['success_rate']['median']:.2f}")

print("\n=== SAC UPPER BOUNDS (Target-trained, Target-evaluated) ===")
for c in d:
    if c['algorithm'] == 'sac' and c['train_env'] == 'target' and c['strategy'] == 'none':
        # Skip the PPO ones which might be named weirdly if we aren't careful, but we filtered by algorithm='sac'
        print(f"LR: {c['lr']}, Seeds: {c['n_seeds']}, Success Mean: {c['target_eval']['success_rate']['mean']:.2f}, Median: {c['target_eval']['success_rate']['median']:.2f}")

print("\n=== UDR PERFORMANCE (Source-trained, Target-evaluated) ===")
for c in d:
    if c['algorithm'] == 'sac' and c['train_env'] == 'source' and c['strategy'].startswith('udr'):
        print(f"Strategy: {c['strategy']}, LR: {c['lr']}, Seeds: {c['n_seeds']}, Success Mean: {c['target_eval']['success_rate']['mean']:.2f}, Median: {c['target_eval']['success_rate']['median']:.2f}")

print("\n=== ADR PERFORMANCE (Source-trained, Target-evaluated) ===")
for c in d:
    if c['algorithm'] == 'sac' and c['train_env'] == 'source' and c['strategy'].startswith('adr'):
        print(f"Strategy: {c['strategy']}, LR: {c['lr']}, Seeds: {c['n_seeds']}, Success Mean: {c['target_eval']['success_rate']['mean']:.2f}, Median: {c['target_eval']['success_rate']['median']:.2f}")

