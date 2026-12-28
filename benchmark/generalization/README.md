# WordNet 神经元全量筛查

英文 WordNet 3.0 的 117,659 个 synset 构成概念索引。模型按 148,730 个去重词条扫描，每个词条共用一个固定句框。多义词的不同词义共享同一条激活记录。结果可用于查找候选神经元，尚未做词义消歧、选择性验证或跨语境鲁棒性评测。

## 数据和结果

- [wordnet.sqlite](wordnet.sqlite) 中 senses 记录词义、词性、类别与释义，lemmas 通过 id 将词条关联到词义。[词表统计](wordnet_summary.json) 中 simple 限小写英文字母，词对按每个 synset 内的无序组合计数。
- [wordnet_screen.npz](wordnet_screen.npz) 保存原始词条 words、输入 token 数 lengths、神经元编号 ids 和激活 scores。后两者形状为 (148730, 10)。每行按有符号激活从大到小排列。
- [频次报告](screen_summary.json) 列出最常出现在第一名和前十名的神经元。通用高响应可能影响排名。

在本目录查询一个词条，输出层号、层内编号和激活。编号从 0 开始。

```python
import numpy as np
with np.load("wordnet_screen.npz") as data:
    i = data["words"].tolist().index("cat")
    for idx, score in zip(data["ids"][i], data["scores"][i]):
        layer, neuron = divmod(int(idx), int(data["width"]))
        print(layer, neuron, float(score))
```

## 复现

按[项目说明](../../README.md)准备环境和本地缓存后，在本目录运行。重建索引和模型扫描会覆盖对应数据。只核查已有结果时，运行最后一条命令即可。

```bash
python index_wordnet.py
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python screen.py
python audit.py
```

输入由 `The term`、空格和保留大小写的词条组成，下划线替换为空格。取最后一个有效 token 在全部 32 层 MLP 的 down_proj 输入，跨层比较 458,752 个通道。模型版本固定在 inference.py 的 REV 中。

## 指定神经元

在项目根目录运行 `python Method/evaluate.py 17 1234`。脚本沿用扫描文件的词表、前缀和模型版本，重新计算指定通道在每个词条上的激活。这样即使该通道未进入前十，也能得到实际分数。

结果写入 `Method/wordnet_17_1234.npz`（words 和 scores）与同名 JSON 摘要。加上 `--label` 会将 10 个绝对激活最强的样本和 5 个接近零的样本发送给标注 API，另存为 .label.json。
