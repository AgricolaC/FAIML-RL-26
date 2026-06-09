import json

with open("part2/results/summary_per_config.json") as f:
    d = json.load(f)

for c in d:
    if c['algorithm'] == 'sac' and c['train_env'] == 'target':
        print(f"Target->target lr={c['lr']}: mean={c['target_eval']['success_rate']['mean']}, med={c['target_eval']['success_rate']['median']}")
        
    if c['algorithm'] == 'sac' and c['train_env'] == 'source':
        if c['strategy'] == 'none' and c.get('n_seeds') == 6:
            print(f"Source->target (lower) lr={c['lr']}: mean={c['target_eval']['success_rate']['mean']}, med={c['target_eval']['success_rate']['median']}")
            
        if c['strategy'] == 'udr_0.1-15.0':
            print(f"UDR wide lr={c['lr']}: mean={c['target_eval']['success_rate']['mean']}, med={c['target_eval']['success_rate']['median']}")
            
        if c['strategy'] == 'adr_0.1-15.0':
            print(f"ADR lr={c['lr']}: mean={c['target_eval']['success_rate']['mean']}, med={c['target_eval']['success_rate']['median']}")
            
