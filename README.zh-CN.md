# GRACE-LM

**G**enerating with **R**estricted **A**ccess to **C**ontext at **E**ach Step

[英文主页](README.md) · [技术报告 PDF](paper/GRACE-LM-Part-I.pdf) · [完整复现说明](docs/experiments.md)

每一步只能读取少量历史位置，模型能否通过多次查询逐渐利用更长的上下文？GRACE-LM 延续了 [AnLLM](https://aclanthology.org/2024.findings-acl.295/) 的研究思路，在继续预训练时让模型适应受限的 KV 访问。

![每行代表一次查询，每次从 12 个远程位置中读取 3 个。](assets/access.svg)

每个 KV 头都能读取最近窗口，再从更早的历史中选择固定数量的位置。**RandomKV** 每次独立抽样，**RotateKV** 在一个周期内无放回抽样，Static 对照则反复读取第一次抽中的位置。当前查询跳过的 KV 仍可供后续查询使用。图中的历史池大小固定，实际推理时离开近期窗口的位置会加入历史池。

**欢迎合作**

如果你也在研究稀疏注意力、长上下文语言建模或事实检索，欢迎与我交流合作。我的邮箱是 [nlp2ct.pangjh3@gmail.com](mailto:nlp2ct.pangjh3@gmail.com)。

## 核心结果

以 SmolLM2-135M 为起点，四个继续预训练模型使用完全相同的 50,003,968 个训练词元。表中每行对应一个模型，两个 PPL 列分别采用不同推理策略。两项检索指标均使用 RotateKV-32。

| 模型 | RandomKV-32 PPL ↓ | RotateKV-32 PPL ↓ | 四选一准确率 ↑ | 自由生成 EM ↑ |
|---|---:|---:|---:|---:|
| Base | 123.190 | 122.001 | 29.96% | 0.00% |
| Dense-CPT | 124.866 | 123.403 | 30.00% | 0.00% |
| Static-CPT | 21.598 | 21.582 | 31.50% | 1.17% |
| GRACE-LM-Random | 20.547 | 20.519 | 31.25% | 1.42% |
| GRACE-LM-Rotate | 20.555 | 20.526 | 31.25% | 1.50% |

- **预测下文**。在 128 篇长度为 4,096 的文档上，我们只评估最后 512 个目标词元。两种动态训练策略都能适应另一种推理策略。完整注意力下，Base 的 PPL 为 12.720。
- **精确检索**。200 组问题各有两个仅改变关键事实的版本。两种动态模型仅使用近期窗口时 EM 均为 1.75%。增加 32 个轮换位置后，生成正确答案的能力没有明确改善。三组掩码随机种子重复评估同样的 400 个提示。
- **适用范围**。每种策略仅训练一次。参考实现保留完整历史，通过注意力掩码控制访问范围，实验没有验证显存或延迟收益。

## 本地运行

训练和评测代码需要 Python 3.11 或更高版本及 C++17 编译器。从仓库根目录执行以下命令，在 CPU 上就可以验证采样、缓存解码和断点恢复。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make native
python -m pytest -q
python -m grace_lm.schedule
python -m grace_lm.coverage --groups 4
```

最后一条命令无需下载权重。它使用 80 组问题的答案位置，重算图 8 的历史覆盖率和答案访问率。以下示例下载原始 Base 模型，并缩短前缀和窗口，让短提示也能进入稀疏访问区间。

```bash
python -m grace_lm.data base
python -m grace_lm.demo local/base \
  "The capital of Germany is Berlin. The capital of France is" \
  --policy rotate --prefix 8 --window 8 --budget 6 --tokens 2 \
  --native build/schedule.so
```

## 复现实验

以下命令读取两份公开语料分片和 SQuAD，按原始样本顺序重建输入，进行完整的单卡继续预训练，再切换到 RandomKV 做交叉评测。训练需要支持 BF16 的 CUDA GPU。

```bash
python -m grace_lm.data sources
python -m grace_lm.data prepare
python -m grace_lm.train --policy rotate --out runs/rotate
python -m grace_lm.evaluate runs/rotate/final --task a1 \
  --policy random --budget 32 --out runs/rotate-on-random.json
```

训练策略可选 `dense`、`static`、`random` 和 `rotate`。每个模型使用单独的输出目录。完整流程、断点恢复和配对统计见[实验指南](docs/experiments.md)。表 2 和表 4 的批量对比入口为 [matrix.sh](scripts/matrix.sh)。

本仓库提供核心实验的参考实现。A2 长文本、直接证据屏蔽和五项通用基准的结果见[技术报告](paper/GRACE-LM-Part-I.pdf)。模型权重、原始文本和逐条生成结果不随仓库分发。

## 引用与许可

引用请见 [CITATION.cff](CITATION.cff) 或[英文主页的 BibTeX](README.md#citation)。

- GRACE-LM 代码采用 [Apache-2.0](LICENSE) 许可。原作者署名和改编说明见 [NOTICE](NOTICE.md)。
- Jianhui Pang 撰写的[第一部分技术报告](paper/GRACE-LM-Part-I.pdf)采用[知识共享署名 4.0 国际许可协议（CC BY 4.0）](https://creativecommons.org/licenses/by/4.0/)。
