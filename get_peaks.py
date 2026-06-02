import json
with open("part1/results/summary_post.json") as f:
    d = json.load(f)
print("Detailed per config peaks:")
for data in d['per_config']:
    if 'best' in data and 'final' in data:
        cfg = f"{data['algorithm']} lr={data['lr']} upd={data['update_every']}"
        peak_iqm = data['best']['return']['iqm']
        final_iqm = data['final']['return']['iqm']
        print(f"{cfg}: Peak={peak_iqm:.1f}, Final={final_iqm:.1f}")
