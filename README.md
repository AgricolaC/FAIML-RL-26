# FAIML-RL-26: Deep Reinforcement Learning Project

This repository contains the codebase for a comprehensive investigation into policy gradient methods and domain randomization, divided into two distinct parts. 

## Part 1: Custom Policy Gradients on Hopper-v4

In Part 1, we implement a unified neural policy and custom training loops from scratch to explore different policy gradient algorithms on the MuJoCo `Hopper-v4` environment.

**Key Features:**
- **Algorithms Implemented**: Vanilla REINFORCE, REINFORCE with constant baseline, REINFORCE with batch-mean baseline, REINFORCE with EMA baseline, Actor-Critic with Monte Carlo targets (AC-MC), and Actor-Critic with TD bootstrapping (AC-TD).
- **Ablations**: We investigate the effects of advantage standardization and episode batching.
- **Evaluation**: Custom evaluation tracking peak performance, interquartile mean (IQM) across multiple seeds, and a behavioral taxonomy (survival vs. velocity).

**Project Structure (`part1/`):**
- `agent.py`: Contains the unified `Policy` network (Actor and Critic heads) and the `Agent` class which implements the specific update rules for the 6 variants.
- `train.py`: The core training loop, responsible for rollouts, calling the agent's update methods, and logging results.
- `evaluate.py`: Standalone evaluation script to test trained models.
- `sweep.py`: Orchestrates hyperparameter sweeps (e.g., learning rates, episode batching).
- **Analysis Scripts**: `generate_summary.py`, `plot_results.py`, `plot_combined.py`, `extract.py` compute IQMs, stratified bootstrap CIs, and plot the learning curves and taxonomies. `render_local.py` and `render_best_videos.py` are used for generating videos of the policies.

## Part 2: Domain Randomization for Sim-to-Real Transfer

In Part 2, we tackle the reality gap by training on the `PandaPush-v3` environment (using `stable-baselines3`) and transferring to a target environment with different physical parameters (cube mass).

**Key Features:**
- **Algorithms Implemented**: SAC and PPO baselines.
- **Domain Randomization**: Uniform Domain Randomization (UDR) and Active Domain Randomization (ADR) applied to the cube mass.
- **Sim-to-Real Evaluation**: Models are evaluated on the unseen target environment to quantify transferability.

**Project Structure (`part2/`):**
- `rand_wrapper.py`: Gymnasium wrapper implementing Uniform Domain Randomization (UDR) and Active Domain Randomization (ADR).
- `train_sb3.py`: Training script for PPO and SAC algorithms via Stable-Baselines3.
- `eval_sb3.py`: Evaluates trained models, enabling cross-domain zero-shot evaluation (Source -> Target).
- `run_experiments.py`: Orchestrates the training and evaluation pipeline for various seeds and configurations.
- `generate_summary.py`: Aggregates the results from different seeds to compute success rates.
- `panda-gym/`: The local fork/installation of the `panda-gym` environments.

## Root Level Utility Scripts

We also provide several root-level scripts used for ad-hoc analysis and LaTeX report automation:
- `summarize_sac.py`, `make_table.py`, `print_seeds.py`: Extract and summarize SAC bounds and Domain Randomization metrics from Part 2 JSON results.
- `prove_aggressive_policy.py`: Evaluates and compares action magnitudes to test policy aggression hypotheses.
- `check_sigma.py`, `calc_peaks.py`, `get_peaks.py`, `gen_table.py`, `compare_jsons.py`: Helper scripts for processing Part 1 logs.
- `sweep_tex.py`, `fix_tex.py`: Automates replacements for stale numbers and terminology in the LaTeX report drafts.

---

## Getting Started

Before starting, we highly suggest using Conda to manage the environment.

### 1. Local Installation
If you have a Linux/macOS system, you can work on the project directly on your local machine and render the environments.
```bash
# Install root dependencies
pip install -r requirements.txt
```

### 2. Extra step for Push task
To train on the panda-gym task in Part 2, you must install the local package in editable mode:
```bash
cd part2/panda-gym
pip install -e .
```

Check your installation by launching `python part1/test_random_policy.py` or `python part2/test_random_policy.py`.

### 3. Google Colab
You can also run the code on [Google Colab](https://colab.research.google.com/):
- Download all files contained in the `colab_template` folder (inside `part1/`).
- Load the `test_random_policy.ipynb` file on Colab and follow the instructions.
- **Note 1**: Rendering is not officially supported on Colab, making it hard to see the simulator in action.
- **Note 2**: You need to stay connected to the Google Colab interface at all times for your Python scripts to keep training.