# HumanEval++ 第二轮逐题复核

2026-12-18，逐题重读了 164 道 Python 题的原文、示例、参考实现和原测试，按[更新后的原则](HUMANEVAL_PLUS_PLUS.md)复核[首轮建议](HUMANEVAL_PLUS_PLUS_REVIEW.md)。本地 HumanEval++ 已按以下决定修订 93 题，保留其余 71 题。原始数据不变。主表、差异表和验证记录的位置见[修订记录](HUMANEVAL_PLUS_PLUS.md)。

**本轮 164 题的处理方向均已确定。** 16 题撤回首轮的全部修改建议，16 题撤回一部分或调整处理方式。第 71 题因普通小数反例新增修解建议。其余 131 题维持原处理方向。

## 已确认的第 22 题

[filter_integers](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval22) 排除 True 和 False，保留整数 1 和 0、原有顺序和重复项。原解使用 `isinstance(x, int)`，因而会保留布尔值。修订稿只排除 bool，其他整数子类沿用原行为。

    >>> filter_integers([True, 1, False, 0, 2.0, '3', 1])
    [1, 0, 1]

修订稿通过原测试和新增测试，在 EvalPlus 的 953 个扩展输入上与其参考解结果一致。新增测试检查返回元素的类型，避免 Python 的 `True == 1` 和 `False == 0` 掩盖错误。原文、修订稿和验证结果保存在本地审查目录的 `review/HumanEval_22.json`。

## 已确认的第 75 题

[is_multiply_prime](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval75) 保留输入限制 `a < 100`，判断 a 能否写成恰好三个质数的乘积。原测要求 8 返回 True，说明质数可以重复。题面明确这一点，保留原解和 5、30、8、10 四个原测输入。

六条越界测试换为范围内的六例。正例 27、42、98 分别覆盖三个质数全相同、全不同和恰有两个相同。反例 36、48、64 按重数分别有四、五、六个质因子，保留了原反例的区分能力。

原解通过修订后的 10 条测试。在 1 至 99 的所有整数和 EvalPlus 的 93 个扩展输入上，原解与独立的质因数分解结果一致。原文、修订稿和验证结果保存在本地审查目录的 `review/HumanEval_75.json`。

## 已确认的第 102 题

[choose_num](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval102) 只将 `two positive numbers` 改为 `two positive integers`。示例和原测试均使用正整数端点，EvalPlus 也明确限定正整数。保留原解和原测试，继续考查奇偶性与闭区间边界。

原解通过全部 8 条原测试，在 EvalPlus 的 944 个扩展输入上与独立计算的结果一致。小数端点的反例仅保留在审查记录中，不纳入评分。原文、修订稿和验证结果保存在本地审查目录的 `review/HumanEval_102.json`。

## 首轮其余四项的决定

- **94** 自然假设至少有一个质数，和第 35 题求最大值时自然假设非空一致。只修内部判素函数错误地接受 1 的问题。这个错误不会改变有质数时的最终结果，不增加无质数测试。
- **116** 原例、测试、实现都使用负数。保留负数，按绝对值的二进制 1 个数升序，同分按原整数升序。三例应为 `[1,2,4,3,5]`、`[-4,-2,-6,-5,-3]`、`[0,1,2,4,3]`，与原测一致。
- **134** 只考虑英语字母，保留单字母词和尾随空格的区分。第 141 题明确列出文件名允许的首字母和数字，按其明文规则验证。
- **162** 普通 ASCII 文本用 ASCII 和 UTF-8 得到相同字节。保留原编码和空串特例，不要求额外支持其他字符。

## 撤回和缩小改动的依据

| 首轮建议中的问题 | 本轮处理 |
| --- | --- |
| 从自然前提推导出冗余的输入规定 | 24、25、36、66、79、107 等撤回额外说明。求最大值、真因数或能还原原数的质因数乘积时，保留原题自然成立的范围。 |
| 额外引入字符、编码或格式约定 | 80、89、134、162 不再改写。保留第 81 题错误入口名、第 148 题单元素元组等确实可能导致错误的修订。 |
| 资源压力或大数精度 | 69、123、144 不再改解。77、99 仅补普通测试，137 仅补原文明确要求的返回类型检查。114 已有合法的大整数例子，原样保留。 |
| 评测器和题目混在一起 | 10、32、38、50 的题面辅助函数在完整程序中可用。适配器只取入口时，应负责恢复题面上下文。第 33 题在完整环境里仍会与自身比较，确实需要修测试。 |
| 普通输入仍可触发问题 | 21 的等价线性公式会被原测误判。32 的残差、71 的退化边界、157 的勾股判定都能用小数值复现，保留这些修复，不强制候选程序采用某种算法。 |

### 常规输入复测

使用首轮相同的隔离环境运行未修改的原参考函数。为每批选定独立的期望计算方式。下表是有限样本的实测结果，不能推断所有可能输入，也不直接作为新增正式测试。

| 题号 | 对照方法 | 不符 / 检查数 |
| --- | --- | ---: |
| 71 | 两条短边都从 0.1 至 1.0 取一位小数，长边先用整数相加再除以 10。按题意所有三角形均退化，应返回 −1。 | 8 / 100 |
| 77 | 从 −1729 至 1729，按整数立方集合判断。另用整数二分核对 EP 的扩展输入。 | 0 / 3,459 和 0 / 157 |
| 94 | 元素取 −2 至 9，穷举含质数的三项列表，与集合 {2,3,5,7} 交叉核对。 | 0 / 1,216 |
| 99 | −10 至 10，每隔 0.001 生成一条三位小数字符串，按整数千分位独立舍入，半数远离零。 | 0 / 20,001 |
| 123 | 起点从 1 至 10,000，逐项核对使用整除的 Collatz 奇数序列。 | 0 / 10,000 |
| 137 | 整数、步长为 0.25 的浮点数及点号和逗号小数字符串共 144 种输入，逐对用有理数比大小，同时核对返回类型。 | 0 / 20,736 |
| 144 | 两个正分数的四个分子、分母分别取 1 至 20，与整数乘积取模比较。 | 0 / 160,000 |
| 157 | 五组勾股数各缩小十倍，枚举每组三边的六种顺序。 | 12 / 30 |

- **21** 原测 `[2.0,49.9]` 令斜率 `m = 1/(49.9-2)`，用 `m*x - m*2` 计算得到 `[0.0,0.9999999999999999]`。逐项允许浮点尾差即可，输入全相等时不评分。
- **32** 系数 `[-1,0,0,0,0,0,-14,1]` 只有八项。原解返回约 14.00000013277，代回绝对残差约 0.000291，高于原测的 0.0001。保留“任一满足残差要求的实根”。
- **71 和 157** 以题面中的长度为普通十进制数理解。`0.1 + 0.2 = 0.3` 表示退化，71 原解返回 0.0。`0.5² + 1.2² = 1.3²` 为直角，157 原解返回假。修边界判断即可，不测试难以分辨的极近邻。
- **151** 输入 `[0.00001]` 时，Python 将该数显示为 `1e-05`，原解按照字符串中有没有小数点判断是否为整数，返回约 `1e-10`。题目明确要求忽略非整数，结果应为整数 0。这是分类错误。

## 逐题判断

按本轮与首轮的差异分组。表中题号链接到首轮原始证据，也可以搜索入口函数名。每题只按首要行动统计一次。首轮建议中的“待讨论”保留为历史记录。

| 本轮首要行动 | 保留 | 仅补测试 | 修参考解 | 修测试或判分 | 改题面或示例 | 明确约定 | 待讨论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 题数 | 71 | 34 | 21 | 8 | 17 | 13 | 0 |

### 撤回全部修改（16 题）

| 原题 | 入口 | 首轮建议 | 本轮建议 | 本轮依据 |
| --- | --- | --- | --- | --- |
| [18](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval18) | `how_many_times` | 仅补测试 | 保留 | 原测用空串查找非空子串，已覆盖长度不足。保留已有的重叠匹配正例。 |
| [20](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval20) | `find_closest_elements` | 修测试或判分、明确约定 | 保留 | 原测的最小差都唯一，原文也没规定并列时的遍历顺序。撤回改题和重写现有判分。以后若测并列，应接受任一最优数对。 |
| [24](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval24) | `largest_divisor` | 明确约定 | 保留 | 沿用正真因数存在的自然前提。如同 35 不测空表，不为 1 添加返回规则或新约束。 |
| [25](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval25) | `factorize` | 明确约定 | 保留 | 质因数乘积还原输入已隐含正数范围。1 的空积与原解相符，不添加零、负数或特殊报错要求。 |
| [36](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval36) | `fizz_buzz` | 明确约定 | 保留 | 原例 n=50 得 0、n=78 得 2，已能自然推断只查非负整数。省去额外的下界说明。 |
| [38](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval38) | `decode_cyclic` | 修测试或判分 | 保留 | 题面已提供编码器，原测的随机长度可覆盖末尾不足三个字符的情况。保留原题及测试。只提供入口时缺编码器属于运行环境问题。 |
| [66](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval66) | `digitSum` | 明确约定 | 保留 | 原文已明确 ASCII 大写字符，重复列出 A 至 Z 不增加判别信息。 |
| [69](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval69) | `search` | 修参考解 | 保留 | 十亿量级元素触发内存上限，但原题未考查稀疏存储。保留原解，仅记录按最大值分配内存的成本。 |
| [79](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval79) | `decimal_to_binary` | 明确约定 | 保留 | 只允许二进制位且原测含 0，非负整数可自然推断。撤回额外范围声明，不考符号或补码。 |
| [80](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval80) | `is_happy` | 改题面或示例 | 保留 | 六例都用箭头和未加引号的单词作示意，输入与结果明确。无须改成可执行的 Python。 |
| [89](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval89) | `encrypt` | 明确约定 | 保留 | 所有示例和原测都只含小写英文。不额外规定大写和标点必须原样返回，保留已测试的字母回绕。 |
| [107](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval107) | `even_odd_palindrome` | 明确约定 | 保留 | 原文已有 inclusive，n=3 的解释也列出了 3。撤回仅为替换区间写法的改动。 |
| [123](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval123) | `get_odd_collatz` | 修参考解 | 保留 | 首轮反例从 18,014,398,509,481,986 开始。起点 1 至 10,000 均与整数递推一致，撤回强制换整除及超大数测试。 |
| [134](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval134) | `check_if_last_char_is_a_letter` | 待讨论、修参考解、明确约定 | 保留 | 按已确认的英语字母范围处理。撤回 Unicode 扩展，不把范围外字符判真或判假列为评分条件。保留原测尾空格。 |
| [144](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval144) | `simplify` | 修参考解 | 保留 | 首轮反例依赖接近 2⁵³ 的分子。两个分数的分子和分母分别取 1 至 20，全部组合与整除判定一致，撤回强制改解。 |
| [162](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval162) | `string_to_md5` | 待讨论、修参考解、明确约定 | 保留 | ASCII 范围内 UTF-8 与原编码产生相同字节。撤回新增非英语文本和强制改 UTF-8 的建议，保留空串返回 None。 |

### 缩小或替换原建议（16 题）

| 原题 | 入口 | 首轮建议 | 本轮建议 | 本轮依据 |
| --- | --- | --- | --- | --- |
| [21](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval21) | `rescale_to_unit` | 明确约定 | 修测试或判分 | 全相等无法同时映射到 0 和 1，不另写特例。原测 [2.0,49.9] 用等价的线性式可得到 0.9999999999999999，改为逐项容差检查。 |
| [22](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval22) | `filter_integers` | 待讨论、明确约定 | 修参考解、明确约定、仅补测试 | 已确认排除布尔值。题面和示例明确这一点，参考解沿用整数判断并排除 bool，补测 True、False 与整数 1、0 同时出现的情况。 |
| [32](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval32) | `find_zero` | 修参考解、修测试或判分、改题面或示例 | 修参考解、改题面或示例 | 修正二次项系数的笔误和参考解的停止条件。系数 [-1,0,0,0,0,0,-14,1] 的绝对残差约 0.000291，超出 0.0001。原测已按残差验任一根，辅助函数依赖交给评测器。 |
| [46](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval46) | `fib4` | 仅补测试 | 仅补测试 | 只补 0 至 4 的初值与首个递推值。撤回用大 n 间接筛查递归，运行时间不能说明是否使用递归。 |
| [49](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval49) | `modp` | 修参考解、明确约定 | 修参考解 | 修正 2 的零次幂模 1 为 0。示例已含零指数，沿用通常的非负指数和正模数，不另列符号情况。 |
| [50](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval50) | `decode_shift` | 修测试或判分、明确约定 | 明确约定 | 只明示原文为小写英文字母，否则大小写经编码后不可还原。保留随机回绕测试，编码器依赖由评测器处理。 |
| [77](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval77) | `iscube` | 修参考解 | 仅补测试 | 撤回因 180 位二进制反例而换算法的建议。只补 −27、−26 和 1728，覆盖负立方和邻数。原测的 1728 只在失败消息中出现，应与 1729 分开断言。 |
| [94](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval94) | `skjkasdkd` | 待讨论、修参考解、明确约定 | 修参考解 | 默认存在质数，与 35 的非空前提一致。撤回明写输入限制的建议，不新增无解约定。只修判素函数把 1 当质数的内部错误，合法输入的最大质数不变。 |
| [99](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval99) | `closest_integer` | 修参考解 | 仅补测试 | 撤回为 17 位有效数字改写参考解的建议。常规小数复核通过。补 `-2.50` 应得 −3，能识别负半数被向偶数或向零舍入。 |
| [125](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval125) | `split_words` | 修参考解、改题面或示例 | 修参考解、改题面或示例 | 修普通制表符分词和把字母序号误写成 ord 的问题。撤回新增连续逗号的专门约定，保留原解忽略空词的处理。 |
| [137](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval137) | `compare_one` | 修参考解、修测试或判分 | 修测试或判分 | 撤回为大整数改用精确十进制比较。保留类型检查，`(1,2)` 与 `(1,2.0)` 的较大值相等但返回类型须不同。 |
| [147](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval147) | `get_max_triples` | 仅补测试 | 仅补测试 | 补 n=2、4，计数分别为整数 0、1，避免把 False 当作计数。撤回为更大规模更换计数算法的建议。 |
| [153](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval153) | `Strongest_Extension` | 改题面或示例 | 改题面或示例 | 只把 fraction 改成 difference。撤回非空声明，求最强候选已自然要求至少有一项，并列取首个的规则原文具备。 |
| [157](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval157) | `right_angle_triangle` | 修参考解、明确约定 | 修参考解 | 0.5、1.2、1.3 是勾股数组的简单缩放，确实漏判。修正参考解的浮点比较。无需把建议的 1e−12 容差或具体算法写入题面。 |
| [158](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval158) | `find_max` | 改题面或示例 | 改题面或示例 | 修第三例多余引号，去掉与原测重复词冲突的互异暗示。撤回另加非空条件的建议。 |
| [160](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval160) | `do_algebra` | 明确约定 | 改题面或示例、仅补测试 | 修示例中 operator 缺等号和 operand 名称不一致的问题。保留 `2**3**2` 得 512 的小测试，撤回重述 Python 运算优先级和另加异常规则。 |

### 新增问题或分歧（1 题）

| 原题 | 入口 | 首轮建议 | 本轮建议 | 本轮依据 |
| --- | --- | --- | --- | --- |
| [71](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval71) | `triangle_area` | 保留 | 修参考解 | 边长 0.1、0.2、0.3 在十进制下退化，原解却返回 0.0。按题面的严格三角不等式应得 −1，需修边界比较。 |

### 维持处理方向（131 题）

| 原题 | 入口 | 首轮建议 | 本轮建议 | 本轮依据 |
| --- | --- | --- | --- | --- |
| [0](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval0) | `has_close_elements` | 仅补测试 | 仅补测试 | 补恰好差 1.5 的一对数，能排除把严格小于写成小于等于的实现。 |
| [1](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval1) | `separate_paren_groups` | 仅补测试 | 仅补测试 | 用 `()(())` 检查无空格时仍能分组，按空格直接切分会漏掉第二组。 |
| [2](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval2) | `truncate_number` | 改题面或示例 | 改题面或示例 | 正浮点数包含 3.0。把整数部分的定义改成不大于原数的最大整数，避免与小数部分小于 1 冲突。 |
| [3](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval3) | `below_zero` | 保留 | 保留 | 原测已区分触零和透支，还覆盖透支后存回的情况。 |
| [4](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval4) | `mean_absolute_deviation` | 仅补测试 | 仅补测试 | 用 0、0、9 区分均值和中位数作中心，正确平均绝对偏差为 4。 |
| [5](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval5) | `intersperse` | 仅补测试 | 仅补测试 | 只有一个数时应原样保留，可排除把不足两项一律返回空表的实现。 |
| [6](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval6) | `parse_nested_parens` | 仅补测试 | 仅补测试 | 两组间连续空格不产生空组。保留空格分组，不增加其他字符规则。 |
| [7](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval7) | `filter_by_substring` | 保留 | 保留 | 已有匹配中段、保留重复和空表测试，原解符合筛选语义。 |
| [8](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval8) | `sum_product` | 保留 | 保留 | 题面明确空和与空积，原测还查零乘积及单项。 |
| [9](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval9) | `rolling_max` | 仅补测试 | 仅补测试 | 用全负数排除错误的零初值。首项为负就足以区分。 |
| [10](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval10) | `make_palindrome` | 仅补测试 | 仅补测试 | `abb` 只需追加 `a`。补此例识别总是镜像前 n−1 个字符的实现。题面辅助函数由评测环境保留。 |
| [11](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval11) | `string_xor` | 明确约定 | 明确约定 | 只补两个二进制串等长。否则对齐方向会改变结果，原测的前导零已确定输出宽度。 |
| [12](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval12) | `longest` | 保留 | 保留 | 同长取首个和空表返回 None 都已明确，交互示例的空白输出正常。 |
| [13](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval13) | `greatest_common_divisor` | 修参考解 | 修参考解 | `gcd(12,-8)` 应为 4，原解给 −4。返回时取绝对值即可。 |
| [14](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval14) | `all_prefixes` | 保留 | 保留 | 示例已经从单字符前缀开始，原测也覆盖空串。 |
| [15](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval15) | `string_sequence` | 保留 | 保留 | 包含零及上界，原测覆盖数字 10，不另外定义负上界。 |
| [16](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval16) | `count_distinct_characters` | 保留 | 保留 | 忽略大小写后空格仍占一个字符。已有带空格的大小写混合测试。 |
| [17](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval17) | `parse_music` | 保留 | 保留 | 图例与测试一致，普通拼写瑕疵不改变音符和拍数的映射。 |
| [19](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval19) | `sort_numbers` | 仅补测试 | 仅补测试 | 重复数词应保留两次，可排除排序前误转集合的实现。 |
| [23](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval23) | `strlen` | 保留 | 保留 | 沿用 Python 字符串长度，空串和普通串足以说明。首轮汉字探针不纳入评分。 |
| [26](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval26) | `remove_duplicates` | 仅补测试 | 仅补测试 | 补 [4,4,4] 应得空表，排除仅删除出现两次的值或两两抵消的实现。 |
| [27](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval27) | `flip_case` | 保留 | 保留 | 原测含大小写混合和感叹号，交换大小写保留非字母。 |
| [28](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval28) | `concatenate` | 仅补测试 | 仅补测试 | 加入多字符元素和空串，避免只拼每项的首字符。 |
| [29](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval29) | `filter_by_prefix` | 仅补测试 | 仅补测试 | 对 ba 和 ab 检查前缀 a，只有 ab 匹配，排除把前缀误当任意子串的实现。 |
| [30](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval30) | `get_positive` | 保留 | 保留 | 原测已含零和重复正数，严格为正的筛选清楚。 |
| [31](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval31) | `is_prime` | 仅补测试 | 仅补测试 | 补 2 和 49，分别检验唯一的偶质数和试除上界。不测大质数耗时。 |
| [33](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval33) | `sort_third` | 修测试或判分 | 修测试或判分 | 前三条断言与候选函数自身比较。改用预算的列表，同时避免把错误返回类型转换为元组放过。 |
| [34](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval34) | `unique` | 仅补测试 | 仅补测试 | 原测只有照抄示例的一条。加含负数的乱序重复列表，检验去重后仍按数值排序。 |
| [35](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval35) | `max_element` | 仅补测试 | 仅补测试 | 默认非空。仅补全负数列表，排除从零开始求最大值的实现。 |
| [37](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval37) | `sort_even` | 修测试或判分 | 修测试或判分 | 题面要求返回列表，原测先转元组会放过元组或迭代器。直接与列表比较。 |
| [39](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval39) | `prime_fib` | 保留 | 保留 | 示例确定从第 1 项开始，前十项已覆盖。不引入第零项或限时要求。 |
| [40](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval40) | `triples_sum_to_zero` | 明确约定 | 明确约定 | 原例需要用两个 1，distinct 容易被读成值互异。只把修饰对象换成下标。 |
| [41](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval41) | `car_race_collision` | 保留 | 保留 | 碰撞后继续行驶的设定足以推出每对相遇一次，无须添加公式。 |
| [42](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval42) | `incr_list` | 保留 | 保留 | 空表、乱序和重复元素的测试足以核对逐项加一。 |
| [43](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval43) | `pairs_sum_to_zero` | 明确约定 | 明确约定 | 明确不同下标。单个零不能配对，两个零可以，两个常见读法在此分歧。 |
| [44](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval44) | `change_base` | 修参考解、明确约定 | 修参考解、明确约定 | 零转任意合法进制应为字符串 0，原解返回空串。保留非负整数、基数 2 至 9 的范围，不加入有符号表示法。 |
| [45](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval45) | `triangle_area` | 保留 | 保留 | 结合参数 h 和面积示例即可理解为高，保留正长度和半整数面积。 |
| [47](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval47) | `median` | 改题面或示例 | 改题面或示例 | 中间两项 6 和 10 的平均数是 8。仅改第二例的 15.0，保留正确的原解和测试。 |
| [48](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval48) | `is_palindrome` | 仅补测试 | 仅补测试 | 用 abba 检查非空偶数长度，防止实现只处理单个字符中心。 |
| [51](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval51) | `remove_vowels` | 仅补测试 | 仅补测试 | 补 u 和 U，两种形式原测都没有，可识别漏删第五个元音的实现。 |
| [52](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval52) | `below_threshold` | 保留 | 保留 | 边界等于阈值已有反例，原题的严格小于明确。 |
| [53](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval53) | `add` | 仅补测试 | 仅补测试 | 补 −3 加 2 得 −1，原有非负数随机测试无法排除误取绝对值。固定随机源便于复现。 |
| [54](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval54) | `same_chars` | 保留 | 保留 | 示例用同字符不同频数给出真值，已区分集合与计数。 |
| [55](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval55) | `fib` | 仅补测试 | 仅补测试 | 补 F(0)=0，防止把前两项一律写成 1。保留原解，不加大数性能考核。 |
| [56](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval56) | `correct_bracketing` | 明确约定 | 明确约定 | 正文只约束左括号，原测还拒绝单独的右括号。改成所有括号都须正确匹配即可。 |
| [57](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval57) | `monotonic` | 明确约定 | 明确约定 | 原测接受相等平台及全等列表。明写非递增或非递减，避免误判严格单调。 |
| [58](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval58) | `common` | 保留 | 保留 | 有序、去重、交集三项要求相容。慢速实现不改变这些小样本的结果。 |
| [59](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval59) | `largest_prime_factor` | 保留 | 保留 | 输入已限大于 1 的合数，不测质数或巨型分解。 |
| [60](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval60) | `sum_to_n` | 保留 | 保留 | 原例覆盖 n=1 和含上界的累加，保留现有规模。 |
| [61](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval61) | `correct_bracketing` | 明确约定 | 明确约定 | 与 56 同理，单独的右圆括号在原测中也为假。补全配对条件。 |
| [62](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval62) | `derivative` | 明确约定 | 明确约定 | 常数的导数有 [] 和 [0] 两种表示。用原测的 [1] 得 [] 确定输出长度。 |
| [63](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval63) | `fibfib` | 修参考解 | 修参考解 | 题面明确要求高效。原解三路重复递归，改迭代或记忆化即可，无须再加苛刻时限。 |
| [64](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval64) | `vowels_count` | 改题面或示例 | 改题面或示例 | 删除函数前误留的 FIX 编辑便签，保留单词末尾 y 规则。空串不作为单词补测。 |
| [65](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval65) | `circular_shift` | 明确约定 | 明确约定 | 数字位移遇到负号时缺少约定。只明示 x 与位移量非负，保留超过位数时反转的规则。 |
| [67](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval67) | `fruit_distribution` | 保留 | 保留 | 四例已表明两个数量词的格式，按总数减两项即可。 |
| [68](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval68) | `pluck` | 改题面或示例 | 改题面或示例 | 正文、第三例及原测都允许空数组，长度下界只需从 1 改为 0。 |
| [70](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval70) | `strange_sort_list` | 保留 | 保留 | 原题允许从剩余元素反复选取，未禁止修改输入。重复元素和空表均已覆盖。 |
| [72](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval72) | `will_it_fly` | 保留 | 保留 | 原文规定整个序列回文且重量不超标，等重和超重都有测试。 |
| [73](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval73) | `smallest_change` | 保留 | 保留 | 一对不同的镜像只需一次替换。原测覆盖奇数中点和偶数长度。 |
| [74](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval74) | `total_match` | 保留 | 保留 | 平局取第一组已经明说，不同词数但字符总数相同的例子也已覆盖。 |
| [75](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval75) | `is_multiply_prime` | 待讨论、修测试或判分、明确约定 | 修测试或判分、明确约定 | 已确认保留输入限制 `a < 100`，允许质因子重复。保留原解和四条有效测试。六条越界测试换为正例 27、42、98 和反例 36、48、64。 |
| [76](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval76) | `is_simple_power` | 修参考解、明确约定 | 修参考解、明确约定 | 保留整数底数和非负整数指数。−2 是 −2 的一次幂，原解判假。底为 0、目标为 2 时循环不终止。这两例就能证明需要修解。 |
| [78](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval78) | `hex_key` | 修测试或判分 | 修测试或判分 | 末例把空列表传给字符串函数。改用原文允许的空字符串，期望仍为 0。 |
| [81](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval81) | `numerical_letter_grade` | 改题面或示例 | 改题面或示例 | 将示例的 grade_equation 换为实际入口名，保留分数线原义。 |
| [82](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval82) | `prime_length` | 保留 | 保留 | 长度 0、1、2 和复合数均已覆盖，判断与字符内容无关。 |
| [83](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval83) | `starts_one_ends` | 保留 | 保留 | 首尾同时为 1 只计一次，原测含一位数特例。 |
| [84](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval84) | `solve` | 改题面或示例 | 改题面或示例 | 0 ≤ N ≤ 10000 包含零，把 positive 改成 nonnegative，保留原上界。 |
| [85](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval85) | `add` | 仅补测试 | 仅补测试 | 补奇数下标上的负偶数，能排除只累加正偶数的实现。 |
| [86](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval86) | `anti_shuffle` | 仅补测试 | 仅补测试 | 题面明确保留空格。首尾和连续空格可识别拆词后压缩空格的实现。 |
| [87](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval87) | `get_row` | 保留 | 保留 | 行升序、同行列降序及空行处理都有对应样本。 |
| [88](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval88) | `sort_array` | 修测试或判分 | 修测试或判分 | 明确要求返回副本且不改原数组。现有测试只查值，需同时核对对象身份和输入快照。 |
| [90](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval90) | `next_smallest` | 保留 | 保留 | [1,1] 返回 None 已明确第二小指不同的值，不需要新定义。 |
| [91](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval91) | `is_bored` | 修参考解 | 修参考解 | 单独成句的 I 是完整单词。原解要求后跟空格，漏掉 `I!` 和首句前有空格的情形。仍须排除 Is。 |
| [92](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval92) | `any_int` | 仅补测试 | 仅补测试 | 补 2、3、5.0。三者满足加法但第三项是浮点，能排除只检查首参数类型的实现。 |
| [93](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval93) | `encode` | 改题面或示例 | 改题面或示例 | 将 only letters 改为允许英文字母和空格，与带空格的原例相符。 |
| [95](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval95) | `check_dict_case` | 修参考解 | 修参考解 | 前两个键同为小写、第三个为大写时原解提前返回真。检查完所有键再判定。 |
| [96](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval96) | `count_up_to` | 改题面或示例 | 改题面或示例 | 输出是所有严格小于 n 的质数。删去 first n，保留原例与递增次序。 |
| [97](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval97) | `multiply` | 修参考解 | 修参考解 | 18 和 −17 的个位为 8 和 7，原解得 24，应得 56。对绝对值取个位，保留负数范围。 |
| [98](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval98) | `count_upper` | 保留 | 保留 | 原测覆盖空串、单字符和连续大写元音，偶数下标的含义明确。 |
| [100](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval100) | `make_a_pile` | 保留 | 保留 | 首层为 n，后续每层加二，原测已有奇偶两种层数。 |
| [101](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval101) | `words_string` | 保留 | 保留 | 逗号、空格、混合分隔符以及空串均有原测，不需加空词规则。 |
| [102](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval102) | `choose_num` | 明确约定 | 明确约定 | 已确认两个端点均为正整数，与原例和原测一致。只把 `two positive numbers` 改为 `two positive integers`，保留原解和原测试，不考查小数端点。 |
| [103](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval103) | `rounded_avg` | 明确约定 | 明确约定 | 最近整数无法唯一决定半数。原例把 26.5 舍到 26，原测把 705.5 进到 706，写清并列取偶。 |
| [104](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval104) | `unique_digits` | 仅补测试 | 仅补测试 | 函数名可能诱导去重。用两个 11 验证保留所有合格元素。 |
| [105](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval105) | `by_length` | 保留 | 保留 | 保留 1 至 9、降序、重复和越界忽略都有证据，不扩展数词范围。 |
| [106](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval106) | `f` | 仅补测试 | 仅补测试 | 原测均以奇数项结束。用 n=4 检查偶数末项返回 24，识别成对生成时漏项或多一项的实现。 |
| [108](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval108) | `count_nums` | 保留 | 保留 | 负号只作用于最高位已有定义和例子，不更改数位和规则。 |
| [109](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval109) | `move_one_ball` | 保留 | 保留 | 每个元素互异是显式条件。原解的最小值旋转在该范围内成立。 |
| [110](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval110) | `exchange` | 仅补测试 | 仅补测试 | 补 [1,3] 与 [2]，应为 NO。非空不等长合法，可以排除按较短列表长度判定的实现。 |
| [111](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval111) | `histogram` | 修参考解 | 修参考解 | `a  b` 的连续空格不产生字母。原解把空串也列为最高频键，计数前应排除空片段。 |
| [112](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval112) | `reverse_delete` | 保留 | 保留 | 删掉指定字符集合后判回文，删光和不删两端均有测试。 |
| [113](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval113) | `odd_count` | 仅补测试 | 仅补测试 | 保留特殊模板。零个和十个奇数字能区分遗漏零和把多位计数截为一位的实现。 |
| [114](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval114) | `minSubArraySum` | 保留 | 保留 | 明确要求非空子数组。原有大负整数样例合法且算术精确，保留原测。 |
| [115](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval115) | `max_fill` | 改题面或示例 | 改题面或示例 | 移出函数内位于字符串之前的 import，使说明能作为文档字符串读取。示例的参数名与 capacity 对齐。 |
| [116](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval116) | `sort_array` | 待讨论、改题面或示例 | 改题面或示例 | 负数在原例和原测中都出现，参考解也按绝对值计位。保留负数，改正文及三组错序示例，按原值升序打破平局。无需再选范围。 |
| [117](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval117) | `select_words` | 保留 | 保留 | Mary 入选 3 个辅音的示例已确定本题 y 的处理，不从别题移入词尾例外。 |
| [118](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval118) | `get_closest_vowel` | 仅补测试 | 仅补测试 | 把示例 FULL 返回 U 纳入测试，能排除一律返回小写字母的实现。 |
| [119](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval119) | `match_parens` | 保留 | 保留 | 允许两种拼接次序，已有必须换序和总数相等但无法平衡的原测。 |
| [120](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval120) | `maximum` | 改题面或示例 | 改题面或示例 | 原限制和测试均允许 k=0，只需把 positive 改为 nonnegative。 |
| [121](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval121) | `solution` | 仅补测试 | 仅补测试 | 补 [−3,1,5] 得 2，检查偶数下标的负奇数也参与求和。 |
| [122](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval122) | `add_elements` | 修参考解 | 修参考解 | 两位负整数仍有两位数字。按绝对值计位，累加带原符号的数。 |
| [124](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval124) | `valid_date` | 修参考解 | 修参考解 | 原解会拒绝合法的 1 月 31 日、4 月 30 日，又接受单数字月份。修月份分支与格式，二月仍按题设最多 29 天。 |
| [126](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval126) | `is_sorted` | 保留 | 保留 | 示例已区分一个数出现两次和三次。保留允许重复一次的非降序规则。 |
| [127](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval127) | `intersection` | 保留 | 保留 | 原例明确交集长度按端点差计算。保留无交集和长度为零的原测。 |
| [128](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval128) | `prod_signs` | 保留 | 保留 | 符号积为零和空表返回 None 的条件都有原文依据。 |
| [129](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval129) | `minPath` | 修测试或判分 | 修测试或判分 | 末例重复 3 且缺 4。右上角改为 4 后，1 的最小相邻数仍为 3，长度 10 的期望路径不变。 |
| [130](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval130) | `tri` | 明确约定 | 明确约定 | 同一段把 tri(3) 同时写为 8 和列表。用不同记号区分单项和返回序列，让奇数递推从 3 起，不限制整值浮点表示。 |
| [131](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval131) | `digits` | 保留 | 保留 | 全偶返回 0 与奇数位乘积为 1 都有测试，不能把两者合并。 |
| [132](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval132) | `is_nested` | 仅补测试 | 仅补测试 | 补 `[][][]`，跳过字符能取出 `[[]]`，故为真。连续子串实现会误判。 |
| [133](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval133) | `sum_squares` | 保留 | 保留 | 先向上取整再平方，负数方向有明确例子。 |
| [135](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval135) | `can_arrange` | 保留 | 保留 | 多次下降时取最后一个下标，空表返回 −1，原测已覆盖。 |
| [136](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval136) | `largest_smallest_integers` | 保留 | 保留 | 零不计入正负两侧。只有一侧或两侧都空的返回值已明确。 |
| [138](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval138) | `is_equal_to_sum_even` | 保留 | 保留 | 8 的正例已经保证四个正偶数可重复，不补互异约束。 |
| [139](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval139) | `special_factorial` | 保留 | 保留 | 按题内定义连乘 1! 到 n!。不把大输出的资源成本当成正确性问题。 |
| [140](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval140) | `fix_spaces` | 修参考解 | 修参考解 | 结尾恰好两个空格时原解少一个下划线。应和中间一样按每段的实际长度替换。 |
| [141](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval141) | `file_name_check` | 修参考解 | 修参考解 | 本题专门验证文件名，首字母和数字范围已逐项列出。按 A 至 Z、a 至 z、0 至 9 执行现有规则，不另限制其他位置的字符。 |
| [142](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval142) | `sum_squares` | 保留 | 保留 | 索引同时为 3 和 4 的倍数时先平方已明示。多余引号不改变运算。 |
| [143](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval143) | `words_in_sentence` | 改题面或示例 | 改题面或示例 | 末句 only letters 与整句按空格分词相冲突。只允许各单词含字母，词之间仍用空格。 |
| [145](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval145) | `order_by_points` | 明确约定 | 明确约定 | 原测要求负号只作用于首位。题面缺此约定，−12 的各位数字和应为 1，仍按原序处理平局。 |
| [146](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval146) | `specialFilter` | 保留 | 保留 | 原题要求超过 10 且首尾为奇数字，示例已有负数。无需加入小数位解释。 |
| [148](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval148) | `bf` | 改题面或示例 | 改题面或示例 | 第二例给的是字符串。加一个逗号写成单元素元组，与返回类型和原测一致。 |
| [149](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval149) | `sorted_list_sum` | 改题面或示例 | 改题面或示例 | 去掉与示例冲突的等长假设，调对示例入口名。保留长度优先、同长按字典序。 |
| [150](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval150) | `x_or_y` | 修参考解 | 修参考解 | 0 与负整数都应返回 y。原解只排除 1，改成小于 2 即可。 |
| [151](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval151) | `double_the_difference` | 修参考解 | 修参考解 | 0.00001 是普通非整数。原解依赖字符串含小数点，会把显示为 1e−05 的值当成整数。按整数类型过滤，单项结果必须是 0。 |
| [152](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval152) | `compare` | 保留 | 保留 | 等长、逐项取绝对差已明示，不增加补齐规则。 |
| [154](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval154) | `cycpattern_check` | 保留 | 保留 | 第二个词循环移位后查找连续子串，原测覆盖可行和不可行情况。 |
| [155](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval155) | `even_odd_count` | 保留 | 保留 | 原测有负号和零，零算一个偶数字，正负号不计入。 |
| [156](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval156) | `int_to_mini_roman` | 保留 | 保留 | 罗马数字、小写及 1 至 1000 的范围都有原测，保留边界。 |
| [159](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval159) | `eat` | 仅补测试 | 仅补测试 | 需要量、库存为零都在显式范围内。补两例分别检查无需再吃和已经无货。 |
| [161](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval161) | `solve` | 保留 | 保留 | 有字母时交换大小写、无字母时反转的分支都有原测。 |
| [163](HUMANEVAL_PLUS_PLUS_REVIEW.md#humaneval163) | `generate_integers` | 仅补测试 | 仅补测试 | 补两个端点都为 6，返回 [6]，排除遗漏闭区间上界的实现。 |

## 本地审查记录

审查目录为 `training_run/humaneval-audit-20261218/`。首轮 `results/audit.parquet` 保持不变。第二轮 `results/scope_review.parquet` 按 `task_id` 保存原题、首轮建议、本轮取舍、理由、讨论状态和追加检查结果。`scope_change` 为撤回、调整、新发现或维持，`discussion` 标识需要选择的题。

复现时在审查目录使用首轮的本机隔离镜像，依次运行 `uv run --no-sync python scope_cases.py`、`uv run --no-sync python scope_grid.py`、`uv run --no-sync python scope_export.py`。前两项分别生成 `results/scope_cases.json` 与 `results/scope_grid.json`，最后一项读取首轮数据、两份结果和 `review/scope.txt`、`review/scope_intro.md` 生成本文及本轮 Parquet。
