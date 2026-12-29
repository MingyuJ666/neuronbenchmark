# Neuron Benchmark

如果一个神经元对 `cat` 强烈响应，它对 `cats`、`kitty` 和描述猫的句子也会响应吗？本项目研究语言模型的 MLP 神经元在词形、词汇和语境变化下的选择性与稳定性。

[研究计划](PLAN.md) · [数据格式与查询示例](benchmark/generalization/README.md)

准备好 WordNet 和本地 Llama 分词器后，在仓库根目录运行一条命令构建联合数据集。已有索引和英文边会复用，结果写入 `benchmark/generalization/joint/probes.jsonl`。

```bash
bash benchmark/build.sh
```

## 当前进展

已实现英文 WordNet 全词表扫描和指定神经元复测。WordNet 3.0 索引有 117,659 个词义集合和 148,730 个去重词条。每个词条使用同一个前缀 `The term`。模型为 Llama 3.1 8B Instruct，扫描 32 层的 458,752 个 MLP 通道。

在这次扫描中，第 30 层 3382 号神经元对 147,866 个词条都进入了前十。如此普遍的响应说明，仅凭排名很难判断神经元对某个概念是否有选择性。当前结果也无法区分同一拼写的不同词义。

已生成[词义配对试验集](benchmark/generalization/README.md#第二阶段试验集)，覆盖 58,617 个词义，包含 87,058 组目标词、同类干扰词和跨类别对照。该阶段已完成数据和分词审计，尚未在这些语境中测量激活。

[WordNet 与 ConceptNet 联合试验集](benchmark/generalization/README.md#wordnet-与-conceptnet-联合试验集)已接入 9 类关系，生成 213,678 条候选样本，包含 11,509 条英文填空样本。

## 复现

以下命令在仓库根目录运行。开发环境为 Python 3.12、PyTorch 2.11 和 CUDA 12.8。完整扫描使用单张 96 GB GPU。单元测试可在 CPU 上运行，无需权重或语料。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m nltk.downloader wordnet
python benchmark/generalization/index_wordnet.py
```

模型加载仅使用本地缓存。请先获得 [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) 访问权限。如果尚未缓存固定版本，可以运行以下命令。

```bash
hf auth login
hf download meta-llama/Llama-3.1-8B-Instruct --revision 0e9e39f249a16976918f6564b8830bc894c89659
```

```bash
python benchmark/generalization/screen.py
python benchmark/generalization/audit.py
python Method/evaluate.py 17 1234
```

扫描按末 token 在 MLP 的 `down_proj` 输入处的有符号激活排序。审计检查词条顺序、通道编号、排名和数值。最后一条命令重新计算第 17 层 1234 号神经元在全部词条上的激活，包含未进入前十的响应。层号和通道编号从零开始。输出保存在本地，重跑会覆盖同名文件。

## 可选工具

运行 `python -m pip install -r requirements-optional.txt` 安装额外依赖。

- `python Method/neurons.py` 绘制示例文本的激活热图。
- `python download.py` 将 FineWeb 的 20,000 条样本保存到本地，供 `python Method/label.py 17 1234` 提取示例并调用标注服务。
- 标注使用环境变量 `TOGETHER_MODEL` 和 `TOGETHER_API_KEY`。`Method/label.py` 和带 `--label` 的单神经元复测会将选出的 15 个样本发送给 Together，可能产生费用。默认 WordNet 流程无需标注服务。
