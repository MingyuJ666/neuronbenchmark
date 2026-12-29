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

## 第二阶段试验集

在本目录运行以下命令。需要已有的 SQLite 索引、NLTK WordNet 和固定版本的 Llama 分词器。生成与审计均在 CPU 上完成，无需模型权重。

```bash
python build_pairs.py
python audit_pairs.py
```

生成器会覆盖本地 `pilot/` 下的三个文件。

- `pairs.jsonl` 按 (synset, target) 排序，保留全部词义与词条组合。选取 `status == "matched"` 的行进行三选项比较。每条输入由 `prefix + " " + word` 拼接，分别替换为 target、peer.word 和 cross_category.word。synonyms 列出可替换的同义词及其 token 数，长度可能与目标不同。other_senses 给出同一拼写、不同前缀的其他词义 ID，按 (ID, target) 回查前缀，可跨词性。
- `coverage.csv` 按 WordNet 词性、语义类别、全词性义项数（1、2–4、5+）和目标 token 数统计。0 表示未对非简单词条分词。synonyms 和 other_senses 两列分别统计至少有一个相应变体的完整配对行，可重叠。
- `summary.json` 记录版本、排除数和覆盖数。WordNet 3.0 本次结果如下。

| 状态 | 组合数 | 判定顺序 |
|---|---:|---|
| non_simple | 92,338 | 仅保留 a–z 小写单词 |
| gloss_overlap | 6,147 | 目标出现在释义或其词形还原结果中 |
| no_peer | 80 | 缺少同类干扰词 |
| no_cross_category | 21,355 | 找到同类词后缺少跨类对照 |
| matched | 87,058 | 两类对照齐全 |

完整配对覆盖 58,617 个 synset，其中按行统计有 46,300 行带同义词，53,428 行带同形异义候选。完整配对的名词、动词、普通形容词分别为 62,097、17,075、7,886 行。副词和卫星形容词各自只有一个语义类别，无法满足跨类条件。

以 cat.n.01 为例，三个输入共用以下前缀，末尾分别追加空格和 cat、scale、bound。

```text
Definition: feline mammal usually having thick soft fur and no ability to roar
Word:
```

释义截取到首个后接空白的分号或冒号，用 WordNet 形态分析过滤直接出现的候选词及其常见屈折形式。两个对照与目标匹配 WordNet 词性代码、义项数分桶和带前导空格的 token 数，且与目标及保留的同义词均无共同 synset。先按稳定哈希确定遍历起点，选取首个合格同类词，再找与目标所有类别均无交集的跨类词。对照之间也不能共享 synset。审计逐行核对索引、配对条件及完整输入分词边界。

跨类仅是语义距离的近似，短释义可能不足以消歧。当前没有匹配词频、具体性或语法数，也未逐条人工核验。每个词义只有一个释义句框，尚未划分发现、验证和测试集，不能据此报告跨语境泛化率。

## WordNet 与 ConceptNet 联合试验集

先生成并审计上面的 WordNet 试验集，再在本目录运行以下命令。准备脚本从 [ConceptNet 官方下载页对应的 5.7.0 快照](https://github.com/commonsense/conceptnet5/wiki/Downloads)下载约 475 MiB 压缩文件，校验 SHA-256 后提取英文边。重跑可复用压缩文件。

```bash
bash prepare_conceptnet.sh
python build_joint.py
python audit_joint.py
```

`joint/probes.jsonl` 中每行表示一个目标词义和一条出边。将 `definition_prefix`、`prefix` 或非空的 `cloze_prefix` 分别拼接一个空格和 target、peer.word、cross_category.word，测量相同词组在不同线索下的末 token 响应。例子来自 cat.n.01 的 CapableOf 边。

```text
Can do: meow
Word: cat

Fill in the blank: An activity ___ can do is meow
Word: cat
```

- 仅提取起点为英文小写单词的 9 类出边。终点取 URI 中的英文词组，限 1 至 6 个单词，保留完整 URI 供复核。终点没有进一步做 WordNet 消歧。
- 起点从全部 WordNet 词义中匹配，包括大小写变体和未配齐对照的词义。按可用信息依次检查拼写、词性及 wn 类别。只有候选唯一才自动采用。另有 7 条具体边在 SEEDS 中显式指定词义。alignment 区分 spelling、pos、category 和 seed。未知标签跳过，歧义边写入 `joint/ambiguous.tsv`。
- 排除线索泄漏以及图中已知满足相同关系和终点的对照。RelatedTo 和 Synonym 也检查反向边。按目标、词义、关系、终点词组去重，保留最高权重。图谱不完备，未记录的对照也可能成立。
- `joint/cloze.jsonl` 是主文件的子集。仅使用 /d/conceptnet/4/en 中可识别主语的双跨度原句，遮住整个主语，再检查词形泄漏。原句可能有语法问题或多种合理答案。比较不同线索时应使用同一批样本，避免把同一条边的两种表达分到训练和测试中。
- 保留 ConceptNet 的 assertion、dataset、license 和 weight。原始出处可通过 assertion 回查本地 `joint/english.tsv` 的 sources。请参阅 [ConceptNet 署名说明](https://conceptnet.io/credits) 和逐条许可。来自 /d/wordnet/3.1 的 47,897 行与 WordNet 存在来源重叠，评估独立常识证据时应排除并按来源分层。

本次从 1,652,619 条候选边生成 213,678 行，覆盖 38,118 个 synset。填空子集为 11,509 行，覆盖 2,046 个 synset。详细来源和排除数见 `joint/summary.json`。这是自动对齐的候选数据，尚未逐条验证语义或建立独立的发现、验证和测试集。

| 关系 | 行数 |
|---|---:|
| RelatedTo | 134,336 |
| IsA | 37,477 |
| Synonym | 29,676 |
| UsedFor | 4,204 |
| AtLocation | 2,864 |
| CapableOf | 2,339 |
| PartOf | 1,934 |
| HasProperty | 531 |
| HasA | 317 |
