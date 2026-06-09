import json
with open("part2/results/summary.json") as f:
    d = json.load(f)["per_run"]

print("Target-trained, evaluated on target:")
for r in d:
    if r['algorithm'] == 'sac' and r['train_env'] == 'target' and r['strategy'] == 'none':
        print(f"LR: {r['lr']}, Seed: {r['seed']}, Success: {r['evaluations']['target']['success_rate']}")
