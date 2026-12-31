# DouZero-MonteCarlo

基于 [DouZero](https://github.com/kwai/DouZero) 的斗地主决策实验。入口 `bot.py` 根据出牌历史采样未知手牌，模拟候选动作并融合模型评分。

仓库只包含决策脚本。需另行准备 PyTorch、兼容的 DouZero 代码（放在 `data/douzero/`）及可信的模型权重。在 `data/baseline/resnet/` 放置 landlord.ckpt、landlord_up.ckpt、resnet_landlord_down.ckpt。运行 `python bot.py`，通过标准输入传入平台对局 JSON。
