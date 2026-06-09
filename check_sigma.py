import json

with open("part1/results/summary_post.json") as f:
    d = json.load(f)

for c in d["findings"]["variance_reduction_ladder"]:
    algo = c["algorithm"]
    lr = c["lr"]
    upd = c["update_every"]
    
    seeds = [r for r in d["per_run"] if r["algorithm"] == algo and r["lr"] == lr and r["update_every"] == upd]
    sigmas = [s["sigma_final"] for s in seeds if s.get("sigma_final") is not None]
    
    if sigmas:
        print(f"Algo: {algo}, min sigma_final: {min(sigmas):.2f}, mean sigma_final: {sum(sigmas)/len(sigmas):.2f}, all: {sigmas}")

