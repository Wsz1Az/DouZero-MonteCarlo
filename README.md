# DouZero-MonteCarlo

[English](README.en.md)　·　`python`  ·  `pytorch`  ·  `douzero`  ·  `monte-carlo`  ·  `game-ai`

在 DouZero 出牌建议上加入未知手牌采样和模拟收益，研究何时保留模型决策、何时改选其他合法动作。

<img src="media/demo.gif" alt="实测输出回放 · 模块测试" width="820">

*实测输出回放 · 模块测试* · [静态截图](media/run.png)

## 快速开始

首条命令仅需 Python。完整对局使用 [DouZero](https://github.com/kwai/DouZero)、PyTorch、兼容权重及平台输入。目录见中文说明，仓库不分发模型。

```shell
python benchmark.py

python bot.py < turn.json
```

代码入口　[`bot.py`](bot.py)　·　[中文使用说明](GUIDE.zh-CN.md)

## 架构

```mermaid
flowchart LR
H[History] --> S[Hand sampler] --> M[Rollouts]
H --> D[DouZero agent]
D --> F[Action fusion]
M --> F
```

## 业务流程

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

## 实验与边界

固定置信度 0.9，改变另一动作的构造收益。每批执行 20,000 次大差距分支。只测融合函数，未测推理或胜率。

**0.40 vs 0.45 → 3 · 0.40 vs 0.85 → 7 · 0.778 µs/op**

在 Windows、Python 3.13 下运行 [benchmark.py](benchmark.py)，取 7 批平均单次耗时的中位数。GIF 依次展示同一次实验的输出。
