# HumanEval++ 修订原则与审查记录

2026-12-18，**[HumanEval++](https://huggingface.co/datasets/mapleL/HumanEvalPlusPlus) 已按[第二轮逐题复核](HUMANEVAL_PLUS_PLUS_OVERREVISION.md)修订 93 题，其余 71 题逐字段保留原文。** [首轮逐题记录](HUMANEVAL_PLUS_PLUS_REVIEW.md)保留外部版本对照、旧建议及当时的实测结果。

## 公开版本

[HumanEval++ v2.0.0](https://huggingface.co/datasets/mapleL/HumanEvalPlusPlus/tree/v2.0.0) 将[首版](https://huggingface.co/datasets/mapleL/HumanEvalPlusPlus/tree/f2d29596b0a8b543ba5b85f89bd191be179b8dfa)的默认配置从 `main` 改名为 `completion`，保留原有的测试题和差异表，新增 `conversation` 配置。
[训练和评测代码](../tasks/releases.py)按完整提交号读取同一版本。

| 配置与划分 | 条数 | 用途 |
| --- | ---: | --- |
| [`completion/test`](https://huggingface.co/datasets/mapleL/HumanEvalPlusPlus/tree/v2.0.0/completion/test) | 164 | 默认配置。评分时按 `task_id` 取出原始 Python 题面开头的导入语句、入口函数名和测试代码。 |
| [`conversation/train`](https://huggingface.co/datasets/mapleL/HumanEvalPlusPlus/tree/v2.0.0/conversation/train) | 512 | 从 SmolTalk 改编的函数补全对话，每条在数据集中只保存一份。 |
| [`conversation/test`](https://huggingface.co/datasets/mapleL/HumanEvalPlusPlus/tree/v2.0.0/conversation/test) | 164 | Base 和 RLM 的 ChatCORE 评测输入。直接使用已含指令的用户消息。 |
| [`diff/test`](https://huggingface.co/datasets/mapleL/HumanEvalPlusPlus/tree/v2.0.0/diff) | 93 | 首版修订的逐题对照和理由。 |

`conversation` 的两个划分都已在用户消息中写入完整的 [#43 指令](RLM-training/EVALUATION_AND_GENERATION.md#generative-prompts-for-base-and-rlm)，助手消息用单个 Python 代码块给出完整实现。
**评测时只把 `row["messages"][:1]` 送入模型，避免泄露参考答案。**
只有选择 OpenAI 原版 HumanEval 时，评测器才会在 Python 中添加该指令。
两个测试划分都不参加训练。

- [英文修订原则](https://huggingface.co/datasets/mapleL/HumanEvalPlusPlus/blob/main/REVISION_PRINCIPLES.md)与[中文版](https://huggingface.co/datasets/mapleL/HumanEvalPlusPlus/blob/main/REVISION_PRINCIPLES.zh-CN.md)记录适用范围、已确认的取舍和验证方法。
- [问题分类](https://huggingface.co/datasets/mapleL/HumanEvalPlusPlus/blob/main/ISSUE_TYPES.md)按八类问题举例，解释五种修改标签及各字段的交叉统计。
- [许可文件](https://huggingface.co/datasets/mapleL/HumanEvalPlusPlus/blob/v2.0.0/LICENSE)保留上游 MIT 声明。基准题目、参考解和测试均采用 MIT，包括差异表中的原版和修订版记录。训练对话采用 Apache 2.0，修订注释和文档采用 CC BY-SA 4.0。

## 修订产物与验证

三位 GPT-6.3 Astra 子代理按原始题号分组修订，0 至 51、52 至 103、104 至 163 三组分别改了 31、30、32 题。合并时按 `task_id` 匹配，核对原文、可修改的字段及第 22、75、102 题的确认稿。

| 修订产物 | 内容 |
| --- | --- |
| [`completion/test/00000.parquet`](https://huggingface.co/datasets/mapleL/HumanEvalPlusPlus/blob/v2.0.0/completion/test/00000.parquet) | 全部 164 道 Python 题，保留原始顺序、五个字段、入口名和参数。 |
| [`diff/test.parquet`](https://huggingface.co/datasets/mapleL/HumanEvalPlusPlus/blob/v2.0.0/diff/test.parquet) | 93 条改动，按原始题号排序。`row` 是从零开始的原行号，`original` 和 `revised` 各含五个字段，`interpretation` 和 `rationale` 分别记录题意和理由。 |
| `training_run/humaneval-audit-20261218/results/revision_checks.json` | 两套测试的逐题结果、可解析示例、独立检查、改动统计和文件哈希。 |

按 `changed_fields` 统计，36 题改了题面或示例，21 题改了参考解，62 题改了测试。每题可涉及多个字段。`change_types` 区分题面纠错、明确约定、修参考解、修测试和补测试。下表的首要行动每题只计一次。

从合并后的 Parquet 读取完整程序，在隔离容器中分别执行原版和修订版测试。两套测试均有 164 份修订版参考解通过。新版测试能识别 19 份原参考解的问题。另两份参考解改动分别是第 63 题去掉重复递归，以及第 94 题修正内部判素函数对 1 的判断。两者均保留原测试。

34 道仅补测试的题各验证了至少一种原测放过、新测能识别的错误实现。另核对了修订题中可自动提取的 207 个示例，并复跑首轮的 13,056 个独立样本和第二轮的 215,699 个数值与边界检查，均通过。这些检查包含复用的输入，未加入正式评分。第 21 题对归一化结果逐项使用 `1e-12` 绝对容差。第 157 题的参考解对整数精确比较，对浮点平方和使用 `1e-12` 相对容差。

首版发布目录为 `training_run/humaneval-plus-plus-release/HumanEvalPlusPlus/`。发布后匿名下载并核对全部 8 个文件，用 Datasets 加载两个配置，确认按差异表能够双向还原全部记录。本轮没有运行模型评测。
[Base 和 RLM 评测器](RLM-training/EVALUATION_AND_GENERATION.md#generative-prompts-for-base-and-rlm) 默认读取 HumanEval++ 的 164 道测试题，可用 `-a HumanEval` 选择 OpenAI 原版。
两套测试题均不进入 SFT。

## 当前结论

按原题考点和常规输入范围复查后，撤回 16 题的全部修改建议，缩小或替换 16 题的部分建议。第 71 题因普通小数反例新增修解建议。其余 131 题沿用首轮处理方向，其中第 116 题根据原例、测试和参考解确定保留负数。

| 当前首要行动 | 保留原题 | 仅补测试 | 修参考解 | 修测试或判分 | 改题面或示例 | 明确约定 | 待讨论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 题数 | 71 | 34 | 21 | 8 | 17 | 13 | 0 |

第 22 题排除布尔值，保留整数 0 和 1。第 75 题保留输入限制 `a < 100`，允许质因子重复，替换六条越界测试。第 102 题只将区间端点明确为正整数，保留原解和原测试。三题的验证细节见[第二轮报告](HUMANEVAL_PLUS_PLUS_OVERREVISION.md)。正式评分应遵守下文的清理原则，首轮的压力测试与第三方样本只作为核查材料。

<details>
<summary>查看首轮统计与当时的六项取舍</summary>

## 首轮结论（历史记录）

本轮建议保留 56 题，只补测试 33 题，修订 69 题，另有 6 题建议先选定题意。测试薄弱、题面不清和参考解确实算错是三类不同问题。不能据此说原版有 108 道错题。

| 首要行动 | 题数 | 判断依据 |
| --- | ---: | --- |
| 保留 | 56 | 现有含义、参考解与关键测试相符。保留措辞和难度。 |
| 仅补测试 | 33 | 有合理的错误实现可能过关，原版行为成立。如 [132](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval132) 的子序列。 |
| 修参考解 | 24 | 有反例、精度问题或明确的资源问题。如 [97](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval97) 的负数个位、[69](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval69) 的稀疏大整数。 |
| 修测试或判分 | 8 | 测试自比、混入非法输入、漏检副作用或锁定非唯一答案。如 [33](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval33)、[88](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval88)。 |
| 改题面或示例 | 16 | 示例、函数名、公式或约束存在具体冲突。如 [47](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval47)、[148](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval148)。 |
| 明确约定 | 21 | 补上改变输出的最小条件。如 [57](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval57) 的单调性允许相等。 |
| 先选定题意 | 6 | 存在有竞争力的读法，或不同修法会改变有效输入。下表给出我的选择。 |

每题只按首要行动统计一次。优先次序为题意取舍、参考解、测试或判分、题面或示例、约定、补测、保留。逐题记录同时保留所有修改点。按涉及的字段统计，有 27 题涉及参考解、11 题涉及测试或判分修正、19 题涉及题面或示例纠错、32 题涉及明确约定，允许交叉。参考解项含性能、健壮性及依赖题意选择的改动。

### 首轮提出的六项取舍（历史记录）

| 题号 | 分歧 | 我的建议 |
| --- | --- | --- |
| [22](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval22) | Python 的 `bool` 是 `int` 的子类。原解保留，EvalPlus 剔除。 | 保留原解，明写布尔值也保留。若采用严格整数类型，则同步改解和测试。Next 改成解析字符串会改变任务。 |
| [75](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval75) | 正文限制 `a < 100`，10 条原测却有 6 条越界。Next 把上限移到每个质因子。 | 保留原题范围，允许重复质因子。用范围内的 27、42、98 和 16、36、81 等样本覆盖三因子以及多于三因子的情形。原越界样本保留在审计记录里。 |
| [94](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval94) | 无质数时，返回什么未定义。原解还把 1 当质数。 | 至少有一个质数，明确排除 1 的素性。无须添加特殊返回值。 |
| [116](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval116) | 正文限非负数，示例和原测有负数。三组示例全部排错。 | 保留负数，按绝对值的二进制 1 个数排序，同分按原整数升序。改正三例，保留原测的期望。 |
| [134](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval134) | 单独成词的字母是否包括 `é`。 | 题目没指定 ASCII，采用 `str.isalpha()`。保留尾空格的影响。第 141 题明确写出 A 至 Z 和 a 至 z，遵守其限定。 |
| [162](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval162) | 文本转字节时选 ASCII 还是 UTF-8。 | 用 UTF-8，保留空串返回 `None`。已有 ASCII 样本结果完全相同，新增非 ASCII 样例固定约定。 |

建议优先处理已经有直接证据的冲突。例如 47 只改示例，97 需要修解并加负数测试，33 只换掉自比断言。分别验证这三种改动，后续才能区分改题和提高测试强度对分数的影响。

</details>

## 清理原则

### 正式评分的范围

**测试应当检验原题考点，难度与原版 HumanEval 相称。** 先看题面、示例和原测，再选能区分正确与错误实现的自然小例子。复核时把三个判断分开。

1. **输入是否成立。** 尊重题面范围、数学定义和通常的 Python 语义。零、负数、空输入、重复值和相等边界应逐题判断。第 97 题的整数包含负数，原例也有负因子。第 35 题求最大值，非空是自然前提，空表不参与评分，也不规定哨兵值或异常。
2. **输入是否适合评分。** 正常规模就会触发的错误应修。除非题目明确要求或考点需要，不额外考查任意精度、极端规模、特殊编码或资源上限。没有全库通用的 32 位或 64 位截断线。原有的合法大数样本也不能因规模而删除。
3. **是否需要改数据。** 如果问题只在额外的压力测试里出现，单列为健壮性观察，保留复现条件。可以用高精度算法独立核验，无须据此替换原解或把这些输入加入正式评分。若能缩成普通反例，按普通错误重新判断。

| 题目 | 正式评分 | 保留在审查记录中的观察 |
| --- | --- | --- |
| 77，完全立方 | 保留原解，补负立方和紧邻立方的非立方数。 | 原测最大绝对值为 1,729。用整数二分独立核算，原解通过 EP 的 157 个扩展输入。180 位二进制反例不作评分要求。 |
| 134，末尾独立字母 | 按英语字母 A 至 Z、a 至 z 理解，保留原题对空格位置的要求。 | 无须纳入非英语字母，也不要求候选程序在范围外主动拒绝这些字符。 |
| 97，个位相乘 | 检查负整数。例如 `18` 和 `-17` 的个位相乘应为 `56`。 | 原例中的 `-15` 碰巧不能区分绝对值取个位和直接取模。小例子已经足够。 |

**识别过度修订。** 逐项撤掉拟增加的条件、示例或测试，检查是否仍有正常输入会产生实质分歧，或让正确实现被误判。若原题已经回答、只是措辞偏好，或唯一动机是防御题外情形，就撤回。一个建议里既有可证实的错误又有额外限制时，只保留必要的部分。测试增强要说明能排除哪种合理的错误实现。对评测器的要求单列，避免通过改写题目补偿执行环境的问题。

### 继续沿用的 GSM8K++ 原则

1. **还原原意，改动最少。** 先由题面独立判断目标，再对照示例、原解、原测试和其他版本。清晰的题意优先，不用参考解给自身作证。能只改一处就消除冲突时，保留其余部分。
2. **保留有价值的推理和难度。** 数学定义、正常的 Python 语义和没有歧义的上下文可以留给读者理解。只补会影响有效实现或输出的条件，不新增解题提示，也不随意删掉题面已给的辅助函数。
3. **逐项复算，单独留证。** 保留原始测试划分、顺序、题号、入口和字段。每次修订记录原文、修改结果、理由、来源与最小反例。先确定题意，再看模型得分。
4. **外部修订仅作交叉证据。** 从另一版本借用一条测试前，独立核验其输入和期望。共享同一份参考解的衍生版本不重复计票。

### 需要调整或舍弃的原则

| [GSM8K++ 的出发点](GSM8K_PLUS_PLUS_PRINCIPLES.md) | 在 HumanEval 中的处理 |
| --- | --- |
| 在不影响考点时尽量凑整 | 不沿用。保留题意范围内的零、负数、非整除、浮点和取整边界。新增大整数样本要有考点依据。 |
| 由题意推导唯一的标准答案 | 要求验收规则明确。第 20 题允许任一最优数对，第 32 题允许任一满足残差的实根。不能强迫候选程序复刻原算法或遍历顺序。 |
| 让推理自然，避免突然出现步骤 | 保留可解释、可核验的要求。参考程序可以使用标准库、递推或数学恒等式。题面没有规定算法时，不要求候选者复述参考过程。 |
| 常识不必写进题面 | 可以自然推断的前提保留给读者。并列顺序、字符集、舍入等有多种合理约定，且在正式评分范围内会改变答案时，才补最少说明。 |
| 小改题面能保留原解时优先改题面 | 限于有证据的原意。不能为了适配有缺陷的代码，把第 97 题收窄成非负整数，也不能为了避免浮点误差只测整数边长。 |

### 编程题新增原则

- **先定义有效输入。** 分开合法输入、题面没有定义的情况和明确禁止的输入。域外崩溃能揭示歧义，不自动构成解错。新增限制要有独立理由，不能把某个参考算法的收敛条件强加给所有实现。
- **明确返回对象。** 题面有类型、顺序、稳定性、大小写、原地修改或副本要求时，就验证这些要求。Python 的 `False == 0` 和 `2 == 2.0` 会掩盖部分类型错误。题面没有要求时不额外限制。
- **数值按对象检查。** 整数、十进制字符串和有理数优先精确运算。近似数根据量纲、范围与误差来源设定容差。多根、并列最优解或多种等价输出采用独立性质判定，并先验证返回值是否满足类型和有效性要求。
- **独立验证测试。** 禁止拿候选实现跟自己比较。固定随机种子并复制可变输入。排除依赖未绑定变量的断言，`assert True` 不算覆盖。用最小反例区分看似合理的错误实现。
- **保护原接口和可比性。** 保留 `task_id`、函数名、参数名和题面给出的可用上下文。把题面、参考解、原测修复、扩展测试、评测器修复分开记录。原测和扩测分别报分，避免改题意或泄露测试。
- **分开报告资源限制。** 超时和内存耗尽单列。题目要求效率时评估实现是否满足要求。题目未规定规模时，不把短时限或刻意构造的巨型用例直接变成评分要求。

## 首轮对照了哪些版本

下面的数量均按本地固定版本计算。用 `task_id` 对齐，不能按打乱后的行号或只按函数名匹配。原题有六对重名入口，例如 45 和 71 都叫 `triangle_area`，题目却不同。TSA 的目录从 `task_001` 起，按编号减一匹配后再比对完整程序。

| 来源 | 实际覆盖 | 比较和取舍 |
| --- | --- | --- |
| [OpenAI HumanEval](https://huggingface.co/datasets/openai/openai_humaneval/tree/7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544) | 164 题，只有 test | 保留原来的五个字段。项目评测加载后会打乱顺序，本报告统一使用原编号 0 至 163。 |
| [EvalPlus HumanEval+ v0.1.10](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10) | 164 题，1,570 个基础输入、122,683 个扩展输入 | `prompt` 只变了 115，`test` 文本全部相同，另有 `contract`、`base_input`、`plus_input` 和容差。参考解文本全部变化，去掉注释、格式、签名和入口文档字符串后，有 151 个入口函数的函数体语法树不同。适合核对输入域、解法与反例。 |
| [HumanEvalNext](https://huggingface.co/datasets/AISE-TUDelft/HumanEvalNext) / [GitHub 版](https://github.com/AISE-TUDelft/AI4SE-benchmarks/tree/837a43f16713c309a23b218f4c70add6267124fc/HumanEvalNext) | 两个来源逐行一致，只有 0 至 81 | 82 个题面和测试文本全改，44 个参考解文本变化，41 个入口函数体语法树变化。借用 13 的非负公约数、33 的固定期望、47 的中位数、78 的空串。避开 12、22、57 等语义变化。 |
| [S2E Cleared Dataset](https://github.com/s2e-lab/Datasets-Quality/tree/a0ae4eec2f629e4588434ed68b79a482e681df68/Cleared_Dataset/HumanEval_Py) | 164 个未加后缀文件和 499 个变体 | 按题保留全部变体。主对照取 152 个 `all` 和其余 12 个 `P13`。84、94、96、106、121、131、161 改了入口名。可以借用措辞或例子，不改调用接口。 |
| [SpecFix 实验结果](https://github.com/msv-lab/SpecFix/tree/f3a36b35ca4390c6024c7b9f1ed9670a6b5eab8d/experiment_results/main_experiment/SpecFix) | 三个模型各三次，共 1,449 条运行记录 | DeepSeek V3 和 GPT-4o 每次覆盖 164 题，Qwen2.5-Coder 每次 155 题。相对各自的输入，有 350 条非空、文本改变的建议，涉及 77 题。可作为歧义线索。没有把九次生成视为九套独立答案。 |
| [CodeScore-HumanEval-ET](https://huggingface.co/datasets/dz1/CodeScore-HumanEval-ET) | 164 题，17,628 条列表项 | 原五字段逐题相同，另附测试。列表有重复项、原测和依赖局部变量的断言。第 97 题 108 条中有 10 条期望值算错，第 129 题 143 条中有 133 条输入不合规。 |
| [Mathematician/HumanEval-PlusPlus](https://huggingface.co/datasets/Mathematician/HumanEval-PlusPlus) | 164 个任务目录，125,037 行输入 | 下称 TSA。164 份参考程序与 EP 完整语法树相同。原始输入按题内 Python 文本去重对齐，EP 的 123,981 个不同输入均出现，另外 1,056 个来自第 1 和 28 题。已有同名数据集，未来发布时应写清来源与版本。 |
| [Datology 技术报告附录 C.3](https://www.datologyai.com/downloads/techreport-text-curation-oct26-01a1cec5-5000-7159-8c3a-0f0a89696ff8.pdf#page=34) | 报告称修订了 HumanEval+ 中 9 题 | 下载了报告，核实其明确举出的第 47 题。未取得该报告对应的逐题数据包，其余修订不计入逐行对比。 |

EP 特指上表的发布数据。它的原始 `test` 字段、基础输入、扩展输入、独立输入约束和实际评测程序是不同对象。例如第 75 题原始测试文本仍有 10 例，基础输入只收有效的 4 例。下列对照是本地参考函数交叉实验，不能当作官方榜单得分。

## 首轮关键实证

### 何时采纳外部修订

- **47，示例与定义冲突。** 将 −10、4、6、1000、10、20 排序，中间是 6 和 10，中位数为 8。原解正确。[Next](https://github.com/AISE-TUDelft/AI4SE-benchmarks/blob/837a43f16713c309a23b218f4c70add6267124fc/HumanEvalNext/folderized/py/HumanEvalNext_47.py) 和 Datology 支持改成 8。[S2E](https://github.com/s2e-lab/Datasets-Quality/blob/a0ae4eec2f629e4588434ed68b79a482e681df68/Cleared_Dataset/HumanEval_Py/47_all.py) 及 [SpecFix 的一次 GPT-4o 输出](https://github.com/msv-lab/SpecFix/blob/f3a36b35ca4390c6024c7b9f1ed9670a6b5eab8d/experiment_results/main_experiment/SpecFix/gpt-4o/humaneval-1.jsonl#L48) 还写着 15。
- **97，负数个位。** `multiply(18,-17)` 应为 `8 × 7 = 56`。Python 中 `-17 % 10` 为 3，原解和 ET 却据此给 24。在 −20 到 20 的全部 1,681 对整数中，按个位定义独立计算，原解错 864 对，EP 全对。
- **132，子序列。** 题面允许跳过字符。存在嵌套的合法括号子序列，等价于能够依序取出 `[[]]`。任何嵌套都有内外两对括号，反向可以直接取这四个字符。`[][][]` 的零基位置 0、2、3、5 正好满足条件。穷举长度 0 到 12 的 8,191 个方括号串，原版结果全部吻合，EP 参考函数有 2,501 个不符。保留原解并加入此测试。
- **157，两个版本都漏掉的正例。** `0.5, 1.2, 1.3` 按同一比例放大十倍就是 5、12、13。用五组勾股数、三种缩放、六种顺序组成 90 个真例，两个版本都漏判 36 个。建议按整数或浮点分开比较，补近似但并非直角的反例，再锁定容差。

### 有多少差异真的影响判分

| 被调用的参考函数 | 原测通过 | Next 测试通过 |
| --- | ---: | ---: |
| 原版 | 164 / 164 | 64 / 82 |
| EP | 164 / 164 | 63 / 82 |
| Next | 78 / 82 | 81 / 82 |

每个测试放在被测版本自己的完整程序环境中。Next 未通过原测的题为 12、22、50、57。第 50 题缺原测试依赖的编码器，另外三题改变了行为。Next 自测的第 69 题在本轮内存限制下触发 `MemoryError`，不将其记成数学错误。

| 检查对象 | 尝试数 | 返回值不同或断言失败 | 超时 | 其他异常 |
| --- | ---: | ---: | ---: | ---: |
| 原版和 EP，使用 EP 的扩展输入 | 122,683 | 1,859 | 90 | 8 |
| Next 和 EP，使用共同题目的 EP 扩展输入 | 58,777 | 1,277 | 67 | 941 |
| 原版执行 ET 单条测试 | 17,628 | 86 | 10 | 5 |
| EP 执行 ET 单条测试 | 17,628 | 394 | 0 | 40 |

原版与 EP 的 1,859 次返回值差异分布在 17 题。比较时 `atol` 为零就用 Python 相等关系，否则使用该题的绝对容差和 `1e-6` 的相对容差。异常数按输入计，任一侧触发就单列。ET 数字包括超出有效域的测试，不能据此排序版本优劣。

- **21，浮点尾差。** 999 个归一化输入中，570 组结果不完全相等，逐项绝对差都小于 `1e-12`。按这个精度核对时，999 组全部一致。
- **32，多个根与数值残差。** 扩展输入里，160 次根值不同，其中 124 次两解均符合原题的绝对残差阈值 `1e-4`。给定 `[-1,100000000]` 时，原解二分得到约 `9.95351e-9`，代回后绝对残差约 `0.00465`。此例确实需要修参考解的停止条件。高精度复核按返回值十进制表示，用 110 位精度的霍纳法计算。
- **10、32、38、50，评测环境。** 模拟只提交入口函数、保留 imports 的写法时，原解分别缺少 `is_palindrome`、`poly`、`encode_cyclic`、`encode_shift`。第 10 题的依赖在参考解中，后三题的测试依赖题面函数。项目的 [HumanEval 适配器](../tasks/humaneval.py) 对这类提交有相同风险。这是隔离构造的复现，没有改评测器或重算模型分数。
- **33，空检验。** 原测前三条把候选调用与同名函数调用进行比较。完整环境中两边指向同一个函数，可直接采用 Next 的固定期望值。全库按语法树统计，36 题合计 48 条 `assert True`，本轮不把这种占位当作有效测试，也不为此单独判错。

## 审计记录和复现

- 项目原版在 `datasets/task_data/openai--openai_humaneval/openai_humaneval/test/`，审查目录的 `baseline/` 保存了逐字节一致的 `00000.parquet` 和 `manifest.json`。原版 Parquet 的 SHA-256 为 `2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6`。差异表的元数据记录原始仓库、来源版本、原版及修订版哈希。
- 本地审查目录为 `training_run/humaneval-audit-20261218/`。`sources/manifest.json` 含下载地址和本地文件哈希。S2E 保留从归档挑出的 663 个文本文件，哈希针对整理后的 JSON。下载快照、结果和脚本保存在此本地目录，不随 Git 文档分发。
- 第二轮判断保存在 `review/scope.txt` 和 `results/scope_review.parquet`。常规输入核验及个例记录分别见 `results/scope_grid.json`、`results/scope_cases.json`。复现步骤见[第二轮报告](HUMANEVAL_PLUS_PLUS_OVERREVISION.md)。
- 定稿分批保存在 `revisions/early/rows.json`、`revisions/middle/rows.json` 和 `revisions/late/rows.json`。在审查目录运行 `uv run --no-sync python build_revisions.py` 会合并这三份文件，用本机隔离镜像检验后更新 HumanEval++ 主表、差异表和验证记录。原始数据保持不变。
- `review/initial.txt` 是逐题首轮判断，`review/decisions.txt` 和 `review/comparison.txt` 是结合版本证据后的判断与取舍。人工阅读覆盖每道原题、参考解和测试。外部版本逐字段对齐和批量比对，重点复核冲突，未逐句审定全部生成式改写。
- `results/audit.parquet` 每题一行，共 164 行，含原题、独立判断、建议、对照结论、探针和检查结果。`results/field_diffs.parquet` 共 1,217 行，按题、来源、字段给出 `before`、`after`、`delta`。EP、Next 和 S2E 相对项目原版比较，SpecFix 相对各自的输入比较。ET 和 TSA 的附加测试单独保留在源文件，未把新增输入展开成文本差异行。
- 参考代码在无网络、无宿主目录挂载、只读、非特权的临时容器中执行。每容器 1 个 CPU、512 MiB 内存，主要批次设置进程地址空间上限 320 MiB。扩展输入单次调用限 0.26 秒，逐题探针 1 秒。完整自测每套 10 秒，第 55 题 70 秒。受机器负载影响，时间限制结果只用于定位。
- 针对 13 题另外做了 13,056 例独立规则验证，覆盖小范围穷举、边界矩阵和缩放不变量。还有 4 题按字面输入重新计算 ET 期望或核查输入域。可机械解析的示例另行抽查，自动抽取没有覆盖全部自然语言示例。

从本地快照复现时，在审查目录中用 `uv run --no-sync python` 依次运行 `run.py`、`run.py probe`、`finish.py`、`verify_suites.py`、`properties.py`、`examples.py`、`numeric.py` 和 `external_cases.py`。执行容器依赖 `run.py` 指定的本机镜像，已有分批结果会被复用。仅从现有检查输出重新生成结构化数据和逐题文档，运行 `export.py`、`report.py` 即可。
