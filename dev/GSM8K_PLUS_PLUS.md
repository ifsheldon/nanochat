# GSM8K++ 数据修订记录

[GSM8K++ 首版](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus/tree/5e28cf550044b55c2550723c36bd21ed9cee5b9d)于 2026 年 12 月 17 日发布，基于 [OpenAI GSM8K 的 main 配置](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866)。
两版采用相同的训练集和测试集划分，保留原始行序、`question` 和 `answer` 两列、`<<算式=结果>>` 计算器标记和独立的 `#### 数值` 末行。
修订遵循[最小改动原则](GSM8K_PLUS_PLUS_PRINCIPLES.md)，具体案例见[八类问题与实例](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus/blob/5e28cf550044b55c2550723c36bd21ed9cee5b9d/ISSUE_TYPES.md)。

## v1.1.0 训练指令

2026 年 12 月 18 日发布的 [v1.1.0](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus/tree/v1.1.0) 对应提交 `87f1d5415c28fe907aad9738d60cdb4c581b386a`。
新增的 `instructions` 配置只有 [`train.parquet`](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus/resolve/v1.1.0/instructions/train.parquet) 一个文件，默认配置仍为 `main`。
`main` 和 `diff` 的四个文件与首版逐字节一致。

每道训练题有 A、B、C、D 四条指令，共 29,892 行。
A 只指定答案格式，B 还允许按需使用计算器，C 和 D 为同一题提供两条意图和措辞各异的指令。
四版均要求单独一行输出 `#### 数值`，测试集没有配套指令。

用 `(split, row, version)` 唯一定位一条指令，`row` 是同一版本 `main/train` 打乱前从 0 开始的行号。
按 `placement` 将 `instruction` 放在题面之前或之后，中间用 `"\n\n"` 连接，原样保留 `answer`。
`intent` 只用于分析和筛选。
从公开文件按[加载示例](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus/blob/v1.1.0/README.md#assemble-a-training-example)重建的 29,892 条样本均与本地审校版一致。
生成和复核流程、意图分布及训练对照见 [SFT 数据计划](SFT_DATA_PLAN.md#frozen-instructions)。

## 首版修订结果

| 划分 | 总题数 | 复核题数 | 有修改 | 改题面 | 改推导 | 改末行 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 7,473 | 1,046 | 1,002 | 807 | 639 | 68 |
| test | 1,319 | 201 | 175 | 120 | 128 | 16 |

同一题可以改动多个字段，因此后三列的计数有重叠。
训练集有 44 道、测试集有 26 道复核后保留原文，其余未列入复核的题目也保持原样。
测试集保留全部 1,319 道题，包括 GSM8K-Platinum 移除的 110 道。
10 道 Platinum 改过终值的题均采纳了新数值，其中 4 道还修订了推导。

## train/7182

题目要求一个数的两倍加 5 等于该数的一半加 20。
原解从 `2x + 5 = x/2 + 20` 正确推得 `x = 10`，末行却写为 `#### 4`。
GSM8K++ 保留题目，将末行改为 `#### 10`，同时补充了等式两边同乘 2 以消去分母的说明。
最后一步的计算器调用由 `<<10=10>>` 改为 `<<30/3=10>>`，让计算器从 `3x = 30` 求出商。

`train/7182` 表示训练集 Parquet 文件中从 0 开始的第 7182 行。
[项目的 GSM8K 任务](../tasks/gsm8k.py)用种子 42 打乱后，同一题的任务索引为 870。

## 原版与现版的 Parquet 差异

以下差异以 `mapleL/GSM8KPlusPlus` 首版 `5e28cf550044b55c2550723c36bd21ed9cee5b9d` 为准。
`main` 配置包含修订后的完整数据，`diff` 配置的[训练集](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus/blob/5e28cf550044b55c2550723c36bd21ed9cee5b9d/diff/train.parquet)和[测试集](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus/blob/5e28cf550044b55c2550723c36bd21ed9cee5b9d/diff/test.parquet)仅收录有改动的题，按原始行号升序排列。
每题一行，可按 `split` 和 `row` 对照两版内容。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `split` | string | `train` 或 `test`。 |
| `row` | int32 | 原始行号，打乱前定位。 |
| `last_batch` | int16 | 最近一次实际修改该题的批次。 |
| `changed_fields` | list<string> | 逐字段精确比较得到的变化项，取自 `question`、`reasoning`、`final_answer`。 |
| `original` | struct | 原版完整的题面、推理和末行数值。 |
| `revised` | struct | 当前副本的相同三个字段，包括未变的内容。 |
| `interpretation` | string | 题意解读，包括采用的计量对象、时间范围、条件或计算关系。 |
| `rationale` | string | 修改理由，说明原来的矛盾、歧义或错误，以及选择这项修订的依据。 |

`original` 和 `revised` 的三个子字段都是字符串。
`question` 保留题面，`reasoning` 保留换行和计算器标记，`final_answer` 保留末行数值的原始格式，包括千位逗号。
用 `reasoning + "\n#### " + final_answer` 可精确恢复对应版本的 `answer`。
两个划分的全部 1,177 条差异均已逐字段核对。

下载上述 `diff` 文件并按原目录放入 `datasets/task_data/GSM8K++/` 后，可以从项目根目录查询第 7182 行。

```sh
uv run --no-sync python - <<'PY'
from pathlib import Path

import pyarrow.parquet as pq

path = Path("datasets/task_data/GSM8K++/diff/train.parquet")
row, = pq.read_table(path, filters=[("row", "=", 7182)]).to_pylist()
print(row["original"]["final_answer"], row["revised"]["final_answer"])
print(row["rationale"])
PY
```

## 训练和评测口径

[Base 和 RLM 共用的 SFT 配方](../tasks/sft.py) 从同一固定版本读取 `main/train` 和 `instructions/train`，在打乱前按物理行号关联，每题使用 A、B、C、D 各一次。
SFT 验证使用 GSM8K++ 测试集打乱后的前 420 道，已包含在完整的 1,319 道评测题内。
验证和评测都只在题后加一次 B 版指令。
比较模型时分别报告原版 GSM8K 和 GSM8K++ 的分数，并注明所用的训练数据版本、提示词和评分器。
题面有改动时，需要用对应版本的题面重新生成回复。

## 文件校验与许可

`diff` 的 Arrow schema 元数据中，`original_sha256` 和 `revised_sha256` 分别对应原版和发布版的 `00000.parquet`。
下表列出本机核对过的文件校验值。

| 划分 | 原版 SHA-256 | GSM8K++ 首版 SHA-256 |
| --- | --- | --- |
| train | `ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d` | `f4a6f1f375c194d1cbc86496d71ba4175d9614d3875f059db583daaffc7896fc` |
| test | `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59` | `ae6f1525cc3e0d6ef19d4f716c6b38ae3a13ef5da04312e82059095d06c72b86` |

v1.1.0 的 `instructions/train.parquet` 的 SHA-256 为 `18958d69d8597d6ec22cdddf93dc9dcc787ebb28900ebf4726838128bad2eef9`。

原版沿用 MIT 许可，新增修订、注释、训练指令和文档采用 CC BY-SA 4.0，详见[许可和署名](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus/blob/v1.1.0/LICENSE)。
