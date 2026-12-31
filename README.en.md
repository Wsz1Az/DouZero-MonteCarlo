# DouZero-MonteCarlo

[简体中文](README.md)　·　`python`  ·  `pytorch`  ·  `douzero`  ·  `monte-carlo`  ·  `game-ai`

An experiment in imperfect-information play. Sample hidden hands and compare simulated rewards with the move proposed by DouZero.

<img src="media/demo.gif" alt="Benchmark output replay · module test" width="820">

*Benchmark output replay · module test* · [Still frame](media/run.png)

## Quick start

The first command needs only Python. For play supply [DouZero](https://github.com/kwai/DouZero) under `data/douzero`, PyTorch and platform JSON. Place `landlord.ckpt`, `landlord_up.ckpt` and `resnet_landlord_down.ckpt` in `data/baseline/resnet`.

```shell
python benchmark.py

python bot.py < turn.json
```

Source entry　[`bot.py`](bot.py)　·　[中文使用说明](GUIDE.zh-CN.md)

## Architecture

```mermaid
flowchart LR
H[History] --> S[Hand sampler] --> M[Rollouts]
H --> D[DouZero agent]
D --> F[Action fusion]
M --> F
```

## Workflow

```mermaid
flowchart TD
A[Legal moves] --> B{Single move?}
B -->|Yes| C[Return move]
B -->|No| D{Confident and close?}
D -->|Yes| E[Keep model choice]
D -->|No| F{Reward gap above 0.2?}
F -->|Yes| G[Best rollout]
F -->|No| H[Weighted score]
```

## Experiment and scope

Fix confidence at 0.9 and vary the synthetic reward. Time the large-gap case 20,000 times per batch. Only fusion was tested. No inference or win rate measurement.

**0.40 vs 0.45 → 3 · 0.40 vs 0.85 → 7 · 0.778 µs/op**

[benchmark.py](benchmark.py) ran on Windows with Python 3.13. Timing is the median of seven batch means. The animation reveals the captured results in order.


## Project background

I built this bot independently for the Fall 2025 Python Programming course competition at Beijing University of Posts and Telecommunications (BUPT). My overall course grade was 96/100. I used a pretrained DouZero model and designed and implemented a strategy that combines its predictions with rewards from Monte Carlo simulations.

I kept early versions locally. The commit history begins in December 2026, when I organised the code and documentation and published them on GitHub.
