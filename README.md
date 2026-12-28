# 逐句译｜从 LSTM 到 Transformer 的英中短句翻译

用同一套英中句对研究固定向量、加性注意力和 Transformer 对短句翻译的影响。

## 组员与分工

| 成员 | 姓名 | 学号 | 负责模块 |
| --- | --- | --- | --- |
| A | 吴泽澔 | 241850003 | 数据预处理、BPE 分词、共享训练流程与固定向量 LSTM 基线 |
| B | 胡源鹏 | 241870045 | LSTM 加性注意力、源序列掩码与注意力权重导出 |
| C | 杨致远 | 241230039 | 小型 Transformer、注意力掩码、模型训练与自回归推理 |
| D | 李熙 | 241830165 | 三组统一评测、分句长结果与误差分析、README 复现验证 |

## 当前实现

- [数据与分词](nmt/data.py)已跑通 Tatoeba 清洗、繁简统一、按英文源句分组切分，以及仅用训练集拟合 4,000 词表的 BPE。切分与分词器哈希保存在 `manifest.json`。
- [固定向量 LSTM](nmt/model.py)已接入[训练和验证](nmt/train.py)。训练用 teacher forcing，并按验证集多参考 chrF 保存最佳 checkpoint。
- [单句推理](nmt/translate.py)已验证可从 checkpoint 读取权重和分词器，并用贪心解码输出中文。全量训练和独立测试结果见[基线运行记录](#基线运行记录)。

训练入口已支持按模型名选择实现，推理入口会从 checkpoint 读取模型名、构造参数和分词器。已提供固定向量 LSTM；B、C 可按[接入约定](#模型接入)加入各自的实现。D 的统一测试评测见[分工实施指南](#分工实施指南)。

## 环境

使用 Python 3.11 和 PyTorch 2.10。以下命令在仓库根目录执行。

```sh
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

有兼容 NVIDIA GPU 的 Windows 或 Linux 环境可以先安装 CUDA 12.8 构建。CPU 环境可使用下面的 CPU 命令。macOS 直接安装依赖即可。其他 CUDA 构建见 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)。

```sh
# NVIDIA CUDA 12.8
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
# Windows / Linux CPU（与上一条选其一）
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## 数据预处理与分词

从 [ManyThings 英中句对下载页](https://www.manythings.org/anki/) 下载 `cmn-eng.zip`，放到 `data/raw/`。已验证快照的 SHA-256 为 `d606361aa7312dcdfb15ef4fc51cb1e7ed8bc2dc608a7b192626cd36e8403106`。

```sh
python -m nmt.data --zip data/raw/cmn-eng.zip
```

脚本保留署名，归一化英文空白与字符，中文统一成简体，再按英文源句分组切分。分组键忽略大小写，模型输入保留大小写。同一英文的多条译文在同一 split 中，训练时展开为句对，验证时保留多参考。

| 划分 | 英文源句 | 去重后英中句对 |
| --- | ---: | ---: |
| 训练 | 24,155 | 25,535 |
| 验证 | 3,019 | 3,179 |
| 测试 | 3,019 | 3,183 |

仅使用训练集拟合 4,000 词表的共享 SentencePiece BPE。默认输出在 `data/processed/`，包含三个 JSONL、`tokenizer.model` 与记录切分种子和文件哈希的 `manifest.json`。可用 `--output` 指定独立的输出目录。

## 训练和推理

```sh
# 小规模验证流程
python -m nmt.train --run-dir runs/lstm-smoke --epochs 1 --train-limit 256 --valid-limit 64
# 完整数据训练
python -m nmt.train --run-dir runs/lstm --epochs 20
# 加载权重和其中保存的分词器进行推理
python -m nmt.translate --checkpoint runs/lstm/best.pt --text "Thank you very much."
```

训练自动选择 CUDA 或 CPU，也可通过 `--device cpu` 显式使用 CPU。每次训练使用新的 `--run-dir`。运行目录包含 `config.json`、每轮训练损失及验证集 chrF 的 `metrics.jsonl`，以及按验证集 chrF 选出的 `best.pt`。

### 直接使用已训练权重

安装依赖后，在仓库根目录运行以下命令即可用 CPU 推理。权重内包含分词器，推理可直接加载 checkpoint。

```sh
python -m nmt.translate --checkpoint artifacts/lstm-baseline/best.pt --text "Thank you very much." --device cpu
```

[基线权重 best.pt](artifacts/lstm-baseline/best.pt)与 [20 轮训练日志 metrics.jsonl](artifacts/lstm-baseline/metrics.jsonl)来自下方的基线运行。日志每行记录一轮训练交叉熵、验证集 chrF 和用时。

### 基线运行记录

种子 42，在 RTX 4070 Laptop GPU 上用 25,535 个训练句对训练 20 轮。以验证集 chrF 选择第 20 轮 checkpoint，再在 3,019 个独立测试源句上评估。指标使用 SacreBLEU 2.5.1 的多参考 chrF，解码使用贪心策略。

| 训练轮数 | 训练 token 交叉熵（第 1 → 20 轮） | 验证集 chrF | 测试集 chrF |
| ---: | ---: | ---: | ---: |
| 20 | 5.5328 → 2.8355 | 10.58 | 10.47 |

该次全量训练使用 Python 3.10.19 和 PyTorch 2.1.2（CUDA 12.1）。推荐环境 PyTorch 2.10.0（CUDA 12.8）另行验证了小样本训练、checkpoint 加载和推理。

## 统一测试评测与误差分析

完成数据预处理后，在仓库根目录运行[评测入口](nmt/evaluate.py)。第一条使用仓库自带的基线。第二条需要 B、C 按下文训练命令提供各自的最佳权重，且 C 的模型实现已合入。

```sh
python -m nmt.evaluate --checkpoint artifacts/lstm-baseline/best.pt --device cpu --output runs/baseline-eval
python -m nmt.evaluate --checkpoint artifacts/lstm-baseline/best.pt runs/lstm_attention/best.pt runs/transformer/best.pt --device cpu --output runs/comparison
```

每个模型对每个英文源句只做一次贪心解码，批大小 64，最多生成 64 个 token。程序按 manifest 校验测试集和权重内分词器的 SHA-256。保留同一英文对应的全部中文参考，缺少的参考列用 None 补齐，沿用验证阶段的 SacreBLEU 2.5.1 默认 CHRF。英文词数按空白切分，整体和各档分别计算 corpus chrF。整体分数由全部预测直接计算，不能用三档分数取平均代替。

| 英文词数 | 源句数 | A 固定向量 | B 加性注意力 | C Transformer |
|---|---:|---:|---:|---:|
| 全部 | 3,019 | 10.47 | — | — |
| 1–5 | 1,206 | 13.14 | — | — |
| 6–7 | 1,150 | 10.38 | — | — |
| ≥8 | 663 | 8.18 | — | — |

![固定向量 LSTM 在不同英文句长下的测试集 chrF](artifacts/evaluation/comparison.svg)

短句档到长句档下降了 4.96 分。长句需要保留更多修饰语和实体，单个固定向量可能损失细节。句长还会伴随词汇和句式变化，仅凭这组数据无法确认下降的原因。表中空位表示缺少完整训练权重。拿到权重后，逐档看 B 减 A 的分差，尤其检查长句中的信息遗漏是否减少。C 同时改变了编码和解码结构，单独作为架构对照。

输出目录下的 [summary.json](artifacts/evaluation/summary.json) 记录完整分数、指标签名、参数量和哈希。[scores.md](artifacts/evaluation/scores.md) 和 comparison.svg 随传入模型一起生成。[predictions.jsonl](artifacts/evaluation/predictions.jsonl) 每行保留源句、全部参考、原作者署名和各模型译文。按英文原句 UTF-8 的 SHA-256 升序，每档固定取前五句写入 [samples.jsonl](artifacts/evaluation/samples.jsonl)，抽样与模型输出无关。

### 固定样例核对

下表摘自上述 15 句，参考译文及 Tatoeba 原作者署名见样例文件。错误类型可重叠，样例用于定位问题，不据此估计全测试集的错误率。

| 词数档 | 英文 | 参考译文 | A 的输出 | 核对结果 |
|---|---|---|---|---|
| 1–5 | Where's the telephone book? | 电话簿在哪里？ | 电话号码? | 把电话簿译成电话号码，丢了地点疑问。 |
| 1–5 | The weather looks good today. | 今天天气好像不错。 | 太阳好。 | 漏了今天和语气词，天气缩成了太阳。 |
| 6–7 | Our teacher comes to school by car. | 我们老师开车来学校。 | 去年纪去学校去学校。 | 重复“去学校”，老师和交通方式都消失了。 |
| 6–7 | Tom doesn't even have a driver's license. | 汤姆甚至没有驾驶证。 | 汤姆没有钱不够了。 | 保留了否定词，却把驾驶证换成钱，还叠加了“不够”。 |
| ≥8 | There are only three girls in the class. | 这个班只有三个女生。 | 火车上有个人有很多人。 | 漏译 three 和 only，把班级换成火车，两个存在句拼接在一起。 |
| ≥8 | It is extremely hot and humid in Bali in December. | 12月份巴厘岛极其炎热和潮湿。 | 日本人在日本中受伤了很多人。 | 巴厘岛变成日本，月份和天气丢失，末尾又多出“很多人”。 |

### 干净检出复现记录

完成上文的数据预处理并激活虚拟环境后，在项目根目录运行 `python verify_evaluation.py` 即可[复核已有基线](verify_evaluation.py)。脚本在临时目录用 CPU 重跑评测，检查训练集、验证集与测试集之间是否有测试源句重叠，核对逐句参考和固定样例，再独立构造多参考输入重算各档 chrF。最后将五个输出文件与仓库记录逐一比较。全部显示 `PASS` 且退出码为 0 表示该快照的基线复现成功。这个检查仅覆盖 A 的正式权重。

从提交 `ee12892` 创建独立副本，加入本次评测入口，在 Windows CPU、Python 3.11.16、PyTorch 2.10.0 下执行。使用上文指定快照，切分源句数及句对数与表格一致。按上文小规模命令训练 A，另加 `--model lstm_attention` 并更换运行目录训练 B。两者均完成 1 轮，验证集 chrF 分别为 0.70 和 0.63，两个权重在同一次评测中均完成 3,019 句解码。该步骤仅检查流程。

正式评测加载已有的第 20 轮基线，测试 chrF 为 10.471455。单句推理输入 `Thank you very much.` 得到“非常感谢!”。本次未重训完整基线。当前检出缺少 B 的正式权重和 C 的实现及权重，尚不能给出三模型完整对照。

## 模型设计

编码器和解码器各用一层 LSTM，词嵌入维度 128，隐藏维度 192。编码器的最终隐藏状态和细胞状态用于初始化解码器。固定的编码摘要与每步的目标词嵌入拼接后送入解码器。训练用右移目标序列做 teacher forcing，交叉熵忽略 padding。推理从 BOS 开始做贪心解码，遇到 EOS 结束。

代码入口是 `nmt/data.py`（预处理与分词）、`nmt/model.py`（模型）、`nmt/train.py`（训练和验证）、`nmt/translate.py`（推理）。

## 模型接入

训练默认使用 `lstm`。B、C 分别加入下表中的文件和类，即可用同一套训练和推理命令。

| `--model` | 源文件 | 模型类 |
| --- | --- | --- |
| `lstm` | `nmt/model.py` | `LSTMTranslator` |
| `lstm_attention` | `nmt/lstm_attention.py` | `LSTMAttentionTranslator` |
| `transformer` | `nmt/transformer.py` | `TransformerTranslator` |

模型类继承 `torch.nn.Module`，构造函数接收 `vocab_size` 并为其他参数提供默认值。下面是 B、C 新增模型类后各自执行的命令。可选的 `--model-config` 接收 JSON 对象，用于覆盖构造参数。词表大小由分词器提供。

```sh
python -m nmt.train --model lstm_attention
python -m nmt.train --model transformer
python -m nmt.translate --checkpoint runs/lstm_attention/best.pt --text "Thank you very much."
```

训练默认写入 `runs/<model>/`。`best.pt` 记录所用架构和构造参数。D 可以调用 `nmt.runtime.load_translator(checkpoint_path, device)` 获取已处于评估模式的模型和对应分词器，复用相同的 checkpoint 加载流程。

## 分工实施指南

### 共用接口与实验设置

- 所有模型读取同一份 `data/processed/manifest.json` 和分词器。保留 `PAD=0`、`BOS=1`、`EOS=2`、`UNK=3`，用右移的目标序列训练，交叉熵忽略 PAD。
- 模型沿用 `forward(src_ids, tgt_input_ids)`，返回形状为 `[B, T, V]` 的 logits。输入为右侧用 PAD 补齐的整数 token 张量，源序列以 EOS 结束，目标输入以 BOS 开始。推理沿用 `generate(src_ids, max_new_tokens=64)`，返回生成的 token ID 和可选的注意力权重。每个样本遇 EOS 停止，批内已结束样本可用 PAD 补齐，生成的序列从第一个预测 token 开始。
- 在同一环境下比较三组。首轮沿用种子 42、batch size 64、学习率 3e-4、20 轮和贪心解码。每组先在小样本上检查训练和推理，再按验证集 chrF 选 checkpoint。保存各组的配置、数据清单、参数量和训练时长。

### A 吴泽澔 · 数据、基线与入口接入

1. 用[预处理命令](#数据预处理与分词)和[基线命令](#训练和推理)核对现有流程。把同一份数据和分词器哈希提供给 B、C、D，保证后续结果可以对应到同一切分。
2. 公共训练和推理入口已接入模型选择，并保留现有 LSTM checkpoint 的兼容性。协助 B、C 各自用共用入口完成一次训练和加载验证。
3. 对照实验开始时，用统一实验环境复跑 LSTM 基线。三种模型各自生成独立的运行目录和日志。

### B 胡源鹏 · LSTM 加性注意力

1. 在 `nmt/lstm_attention.py` 实现注意力版，沿用基线的嵌入维度 128、隐藏维度 192 与编码器最终状态初始化。保留编码器在每个源位置的隐藏状态。
2. 每个解码步用上一解码隐藏状态和各源位置状态计算加性注意力。softmax 前屏蔽源 PAD，随后用权重对源状态求和，将当前上下文与目标嵌入拼接输入解码器。
3. 用同一计算逻辑支持 teacher forcing 和贪心解码，推理时可返回 `[B, T, S]` 权重。验收检查 PAD 权重为 0、有效位置权重和接近 1，小样本训练后能加载 checkpoint 生成译文。

### C 杨致远 · 小型 Transformer

1. 在 `nmt/transformer.py` 实现编码器和解码器，先用各 2 层、`d_model=128`、4 个头、前馈维度 512、dropout 0.1。实现正弦位置编码、多头注意力、前馈层、残差和 LayerNorm。
2. 编码器自注意力屏蔽源 PAD。解码器自注意力屏蔽未来位置和目标 PAD，交叉注意力用解码器状态作查询并屏蔽源 PAD。按共用接口输出 logits 和生成的 token。
3. 验收时关闭 dropout，改动目标后缀后检查更早位置的 logits 保持一致。先让小样本训练损失明显下降，再跑全量训练并交付配置、日志和可加载 checkpoint。

### D 李熙 · 统一评测、结果与复现

1. 增加独立评测入口，例如 `nmt/evaluate.py`。先用现有 LSTM checkpoint 跑通 `test.jsonl`。每个英文源句只生成一次，把同组中文译文作为多参考，沿用 SacreBLEU 的 corpus chrF。
2. 三个模型统一输出整体和分句长结果。按英文空白分词数分为 1–5、6–7、8 词及以上三档，记录样本数和 chrF。以 A/B 比较加性注意力的影响，把 C 的结果用于架构对照。
3. 从每档固定抽取样例，核对时间、数字、地点、否定等信息是否漏译，并记录重复或语序错误。最终在 README 汇总指标、对照图和典型案例，从干净检出按 README 验证预处理、训练、评测与推理步骤。

## 数据署名与参考

- 语料来自 [Tatoeba](https://tatoeba.org/en/terms_of_use)，由 [ManyThings](https://www.manythings.org/anki/) 整理。使用快照中的句子按 CC BY 2.0 France 署名，原始句子作者信息在每条数据的第三列，预处理结果保留该信息。
- [SentencePiece](https://github.com/google/sentencepiece) 与 [SacreBLEU](https://github.com/mjpost/sacrebleu) 采用 Apache-2.0 许可证。中文繁简转换使用 [opencc-python-reimplemented](https://github.com/yichen0831/opencc-python)。
- [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
