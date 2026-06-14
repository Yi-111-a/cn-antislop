# 中文 AI 味（slop）指纹提取 —— 研究记录与结果

> 项目根目录：`C:\Users\yiyin\Desktop\ai味道\`
> 编写日期：2026-06-14
> 目标：识别 DeepSeek 写中文小说时反复出现的"AI 味"——词、短语、句式骨架、宏观结构层各级套路。

---

## 一、相关研究

本项目站在三篇先驱工作的基础上。

### 1. Antislop（Padmakumar et al., 2025）

> **Antislop: A Comprehensive Framework for Identifying and Eliminating Repetitive Patterns in Language Models** [arXiv:2510.15061](https://arxiv.org/abs/2510.15061)

提出三件套：
- **Antislop Sampler**：推理时用回溯机制屏蔽"被禁字符串"，不破坏词汇表
- **自动剖析流水线**：基于人类基线统计模型 slop 模式，自动生成训练数据
- **FTPO（Final Token Preference Optimization）**：token 级微调，在 banned pattern 出现位置精调 logits

报告"某些 slop 模式在 LLM 输出中比人类高 1000× 以上"，框架开源（MIT）。

**我们做的**：把 Antislop 的"模式剖析"步骤完整本地化到中文，并扩展到句式骨架层。

### 2. Syntactic Templates（Shaib et al., EMNLP 2024）

> **Detection and Measurement of Syntactic Templates in Generated Text** [arXiv:2407.00211](https://arxiv.org/abs/2407.00211) / [ACL Anthology](https://aclanthology.org/2024.emnlp-main.368/) / [GitHub](https://github.com/cshaib/syntactic_templates)

定义：**syntactic template = 在文本中至少重复 τ 次的 POS 子序列**。

方法要点：
- POS tagger 用 spaCy，标签集 Penn Treebank 36 标签
- 模板长度 n ∈ {4, 5, 6, 7, 8}
- 每个语料抽 top-100 高频 POS n-gram

核心发现：**76% 的 LLM 生成模板可在预训练数据找到，对照人类文本只 35%**；这些模板**穿过 RLHF 仍稳定存在**。

**我们做的**：在 L2 层完整复现 Shaib 方法（中文化：jieba.posseg 的 ICTPOS 标签集替代 PTB），同时新增**混合骨架 L1**——这是 Shaib 没有的中间抽象层。

### 3. LLM Stylistic Fingerprints（McGovern et al., 2024）

> **Your Large Language Models Are Leaving Fingerprints** [arXiv:2405.14057](https://arxiv.org/pdf/2405.14057)

证明 LLM 的"指纹"藏在词汇+句法 n-gram 特征里，**跨域稳定，prompt 指令改写风格也无法消除**。给 Antislop 的核心前提（slop 是模型内禀属性，不是 prompt 偶然）提供了理论背书。

### 4. 我们填的空位

| 层 | 抽象度 | Antislop | Shaib | 本项目 |
|---|---|---|---|---|
| 字面 n-gram | 低 | ✓ | — | L0（字面 n-gram + char n-gram） |
| **混合骨架**（保留实词锚点 + 占位变量位）| **中** | — | — | **L1（新）** |
| 纯 POS 模板 | 高 | — | ✓（英文）| L2（中文化复现） |
| 段落/结构指标 | 句以上 | — | — | 现结构报告，待扩展 |
| 中文 | — | — | — | ✓ |

L1 是本项目的关键贡献：**保留 `v/a/d` 实词作为锚点、只替换 `nr/n/r` 等可变位**，介于字面 n-gram（太死板）和纯 POS 模板（太宽松，中文里几乎无诊断力）之间。后文实验证明 L1 ρ 值是 L2 的 5–10 倍，证明这个中间层是中文 slop 检测的最佳抽象。

---

## 二、方法

### 2.1 字面层（L0，`cn_slop_fingerprint.py`）

对每个候选模式（词 / bigram / trigram / 字符 n-gram）计算频率比：

```
ρ = fpm_AI / (fpm_human + 0.5)
```

`fpm` = 每百万 token 频率；`+0.5` 防除零。阈值 `ρ ≥ 3.0` 作为 slop 候选。unigram 的人类基准用 `wordfreq` 中文词频（covers low-frequency words better than corpus statistics），bigram/trigram/char-ngram 用自建语料统计。

### 2.2 句式层（L1 + L2，`cn_slop_skeletons.py`）

**通用前处理**：
1. OpenCC `t2s` 简繁/异体归一化（含自定义异体字修正表，修补 `什幺/擡` 等残留）
2. 按 `[。？！…]+|——` 切句，保留含 ≥5 中文字符的句子
3. `jieba.posseg.cut()` 做带 POS 的分词，按 ICTPOS 标签集

**L1 抽象规则**：

| POS | 处理 |
|---|---|
| `nr`（人名） | 替换为 `<P>` |
| `n` `nz` `ns` `nt` `nl`（名词类）| 替换为 `<N>` |
| `r`（代词）| 替换为 `<R>` |
| `v` `vd` `vn`（动词）| **保留**，标记为实词锚点 |
| `a` `ad` `an`（形容词）| **保留**，标记为实词锚点 |
| `d`（副词）| **保留**，标记为实词锚点 |
| `u` `c` `p` `q` `m`（虚词类）| **保留**，不算锚点 |

**L1 过滤闸**：
- n-gram 长度 ∈ {4, 5}
- 实词锚点数 ≥ 2（避免 `<P> <V> <N>` 这种空骨架）
- AI 出现次数 ≥ 10
- ρ ≥ 3.0

**L2 抽象规则**：所有 token 替换为 POS 标签（Shaib 风格），n ∈ {4, 5, 6, 7, 8}。AI 出现次数 ≥ 20。

**例句回采**：top-K 骨架做第二遍扫描 AI 语料，每个骨架随机抽 3 个原句。这是 Shaib 论文没有的实用扩展，让人工核验只看 CSV 就够。

### 2.3 结构层（L0 副产物 `structure_report.txt`）

句长均值/标准差、破折号/感叹号/省略号/排比段密度。提供 AI vs 人类的倍率与 ⚠ 标记。

---

## 三、实验设置

### 3.1 AI 语料（DeepSeek `deepseek-v4-flash`）

- 2026 个文件 / 287 万汉字 / 144 万词 / **11.5 万句**
- 覆盖 **15 个小说题材**：玄幻、奇幻、武侠、仙侠、都市、现实、军事、历史、游戏、体育、科幻、诸天无限、悬疑灵异、轻小说、短篇
- 每题材 3 个 prompt × 45 轮 = 135 段，每段约 800-1200 字
- 通过 14 个并行 API key 用约 1 小时生成
- **AI 侧与人类侧文体对齐**为硬约束：本轮不含问答、论坛、新闻等非小说文体（早期版本含 HC3 问答数据，污染结果严重，已剔除）

### 3.2 人类基线 A

- 175 个文件 / **946 万汉字 / 28.2 万句**
- 两类来源：
  1. `az237234926/chinese-novel-dataset`（HuggingFace）的 `input` 字段：95 个 webnovel 文件（仙侠/玄幻为主，474 万字）
  2. 9 部真人小说手工整理：《三体》《活着》《无证之罪》《亮剑》《明朝那些事儿》《佛本是道》《凡人修仙传》《全职高手》《我真没想重生啊》（合计 80 个文件，472 万字）
- 全部为 **GPT 前**（2022 年底之前）真人作品
- 清洗：自动剥离章节标题、出版信息、网站水印、目录、作者署名（`clean_and_merge_novels.py`）；过大单本按字数预算采样
- 题材覆盖：仙侠（128 万）+ 玄幻 + 电竞（80 万）+ 都市（80 万）+ 历史（100 万）+ 军事（35 万）+ 诸天（30 万）+ 悬疑（16 万）+ 科幻（15 万）+ 现实（11 万）

### 3.3 题材层 B

未启用。本次仅做"通用层"判定，标签退化为 `仅A通用slop`（ρ_A ≥ 3 即记）。

---

## 四、结果

### 4.1 字面层 L0 —— 经典 AI 套词与模型默认名

**单词层（`slop_words.csv`，top 14）**：

| 模式 | ρ_A | AI 次数 |
|---|---|---|
| 沈砚 | 2232 | 1790 |
| 浮石 | 436 | 540 |
| 猛地 | 420 | 1127 |
| 烛火 | 390 | 302 |
| 骤然 | 390 | 378 |
| 渗出 | 351 | 298 |
| 符文 | 350 | 539 |
| 陈默 | 338 | 513 |
| 铁锈 | 326 | 343 |
| 林默 | 314 | 470 |
| 指尖 | 288 | 793 |
| 锈蚀 | 286 | 256 |
| 话音未落 | 248 | 184 |
| 苔藓 | 234 | 197 |

**重要观察**：人名（沈砚/陈默/林默）和世界观词（浮石/天枢/铁律军）**不是噪音，而是模型癖好的另一种切片**——DeepSeek 在自由命名时反复落到同一个名字池，与"猛地/骤然/渗出"等副词癖是同一现象的不同切片，都是模型在"无约束自由生成"时的默认值偏好。

**bigram top（`slop_bigrams.csv`）**：

| 模式 | ρ_A | AI 次数 | 性质 |
|---|---|---|---|
| 像 某种 | 409 | 295 | **比喻癖** |
| 像 一根 | 216 | 156 | 比喻癖 |
| 像是 有人 | 212 | 153 | 比喻癖 |
| 我 猛地 | 208 | 150 | 副词癖 |
| 锈蚀 的 | 208 | 150 | 形容癖 |
| 听见 自己 | 164 | 118 | 身体感官癖 |

**trigram top**：`像是 有 什么`、`空气 中 弥漫着`、`发出 沉闷 的`、`某种 古老 的`、`我 深吸 一口气`、`检测 到 宿主`、`细密 的 汗珠`、`听见 自己 的`、`靠 在 椅背` —— 全部都是高 ρ、高 AI 出现次数、人类几乎为 0 的硬指纹。

### 4.2 混合骨架 L1 —— **本项目的关键贡献**

**`slop_skeletons_L1_n4.csv` top 18**：

| 骨架 | ρ | AI 次数 | 人类次数 | 实词锚点 |
|---|---|---|---|---|
| 拉 得 很 长 | **306** | 138 | **0** | 3 |
| `<N>` 拉 得 很 | 244 | 110 | 0 | 2 |
| 像是 有 `<R>` `<N>` | 241 | 232 | 2 | 2 |
| 压 得 很 低 | 226 | 102 | 0 | 3 |
| 每 一次 呼吸 都 | 222 | 100 | 0 | 2 |
| 发出 一声 沉闷 的 | 222 | 100 | 0 | 2 |
| `<N>` 像是 有 `<R>` | 208 | 94 | 0 | 2 |
| 不 受 控制 地 | 208 | 94 | 0 | 3 |
| 爆发 出 震耳欲聋 的 | 186 | 84 | 0 | 2 |
| `<N>` 发出 沉闷 的 | 186 | 84 | 0 | 2 |
| 像 灌 了 `<N>` | 186 | 84 | 0 | 2 |
| `<N>` 压 得 很 | 173 | 78 | 0 | 2 |
| `<N>` 猛地 一 缩 | 169 | 76 | 0 | 2 |
| `<R>` 能 听见 `<R>` | 160 | 72 | 0 | 2 |
| 每 一步 都 踩 | 151 | 68 | 0 | 2 |
| `<N>` 像 灌 了 | 151 | 68 | 0 | 2 |
| 一步 都 踩 在 | 146 | 66 | 0 | 2 |
| 检测 到 `<N>` `<N>` | 142 | 64 | 0 | 1 (但骨架结构特异) |

**L1 抓到的、L0 抓不到的**：

| 套路 | L0 中的字面表现 | L1 的骨架抓到的 | 增益 |
|---|---|---|---|
| **"影子拉得很长"** | L0 中各种 trigram 都低（影子拉得 / 拉得很长 等几乎不连续匹配，因为前置名词变化 ） | 骨架 `拉 得 很 长` 一举命中 138 次 | 把分散在 N 个不同名词后的"拉得很长"全部归并 |
| **"瞳孔猛地一缩"** | L0 trigram `瞳孔 猛地 一缩` 受限于主语，每个主语次数不高 | 骨架 `<N> 猛地 一 缩` 抓 76 次 | 同上 |
| **"像是有什么"** | L0 trigram `像是 有 什么` 上榜，但只命中明确含"什么"的句子 | 骨架 `像是 有 <R> <N>` 抓 232 次，含"什么/任何/某种" | 抓到比喻癖的所有变体 |
| **"X像灌了铅 / 水 / 沙"** | L0 几乎抓不到，因为受限实体词分散 | 骨架 `像 灌 了 <N>` 抓 84 次 | 把比喻癖的语义结构整体抓出 |

**例句回采的诊断价值**：

骨架 `拉 得 很 长` 的 3 个回采例句：
- 「霞光在天际渐渐消散，**楚玄风的身影**在夕阳中拉得很长」
- 「晨光渐亮……两个年轻弟子的**身影被**拉得很长」
- 「灯光将他的**影子**拉得很长」

三句不同题材（玄幻 / 仙侠演武场 / 都市），主语不同，但句法套路一模一样。这就是 L1 设计的目的：**把题材-主语变量抽掉，骨架的稳定性才浮出来**。

### 4.3 纯 POS 模板 L2 —— 验证 Shaib 在中文里失效

**`slop_pos_templates_L2_n4.csv` top 5**：

| POS 模板 | ρ | AI 次数 | 人类次数 |
|---|---|---|---|
| Q PREP N PREP | 28 | 32 | 0 |
| R Q X Q | 24 | 240 | 30 |
| N R PREP U | 23 | 40 | 2 |
| Q X Q N | 23 | 146 | 18 |
| Q X Q V | 19 | 56 | 6 |

**对比**：L1 的最高 ρ 是 306，L2 的最高 ρ 是 28（n=4），即使在 n=6 时 L2 最高也只到 66（`R Q X Q N V`）。**L1 ρ 比 L2 高 5–10 倍**，证实了我们的预判：

> 中文的 SVO 基本结构几乎所有句子都共享，纯 POS 序列在中文里假阳率高、诊断力差。**保留 v/a/d 实词作为锚点**是中文 slop 检测的必要设计。

Shaib 的方法在英文有效，是因为英文的"the ADJ NOUN of the NOUN"这类结构本身就携带丰富语义信息（冠词、of 介词框架）；中文虚词系统稀疏，全 POS 替换后剩下的几乎都是骨架结构，丢失了 slop 的关键锚定。

### 4.4 结构层

```
指标                  AI    人类A     AI/A 比   标记
─────────────────────────────────────────────────
平均句长(字)         20.99  28.05    0.75     —
句长标准差           13.00  24.06    0.54    ⚠A
破折号/千字          10.45   0.60   17.4×    ⚠A
感叹号/千字           3.07   3.24    0.95     —
省略号/千字           2.26   2.85    0.79     —
排比段/千句           6.18   7.50    0.82     —
总句数(仅参考)     115231 282052    0.41     —
```

**两个稳健结构指纹**：

1. **破折号 17.4× 过载**：AI 每千字用 10.45 个破折号，人类只用 0.60 个。这是仅次于词表的、最简单可执行的检测信号。
2. **句长方差 0.54**：AI 句子长短比人类更均匀（标准差只有人类的一半），暗示模型不擅长"长句铺陈后接两三字短句"的人类节奏。

感叹号、省略号、排比段三项在 AI 和人类间无显著差异，可剔出指纹清单。

---

## 五、讨论

### 5.1 三个抽象层的互补性

|  | L0 字面 | L1 骨架 | L2 POS |
|---|---|---|---|
| 抓 **专属词汇癖**（沈砚 / 浮石 / 猛地）| ✓✓✓ | ✓ | ✗ |
| 抓 **比喻癖**（像 某种 / 像 一根）| ✓ | ✓✓✓ | ✗ |
| 抓 **句法套路**（拉得很长 / 压得很低 / 猛地一缩）| ✗ | ✓✓✓ | ✗ |
| 抓 **宏观语法癖**（量词-介词搭配）| ✗ | ✗ | ✓ |
| **可读性 / 可解释性** | 极高 | 高 | 低 |
| **可直接作 antislop 规则** | ✓ | ✓ | ✗ |

**推荐使用方式**：以 L1 为主、L0 为辅。L2 当对照诊断（如果某 POS 模板 ρ 异常高且 L1/L0 也都高，可作高置信度交集；否则忽略）。

### 5.2 题材层 B 的价值（待补）

本次未启用 B。题材污染的影响在两轮 L0 对比中已经显现：

- 第一轮人类 A 只用 az237234926 的 474 万字（90% 仙侠玄幻）：破折号倍率 149×（虚高），"公司/系统/数据/键盘"上榜（题材误判）
- 第二轮扩展到 946 万字（9 题材覆盖）：破折号倍率降至 17.4×（真实），"公司/系统/数据/键盘"基本退出 top 榜单

即便如此，**部分都市/科幻常用词仍可能被高估**。要彻底解决，需要给具体题材准备 B：例如要去 AI 味的小说是都市文，就给 B 准备同题材真人都市小说，触发"疑似题材词误判"标签自动剔除。

### 5.3 与 Antislop 论文的可比对照

Antislop 报告"某些模式高 1000×"。本项目最高 ρ：

- L0 unigram：沈砚 ρ=2232（包含人名癖）
- L0 unigram 去人名后最高：浮石 436、猛地 420、骤然 390
- L1 4-gram：拉得很长 306
- 结构层：破折号 17×

考虑到中文分词的颗粒性、Antislop 原文用的是英文 token，量级数字可比性有限。但**1000× 量级的模式在中文里确实存在**，且 L1 骨架层比英文 L0 字面层更接近上限值。

### 5.4 局限

1. **POS tagger 精度**：`jieba.posseg` 是基于隐马尔可夫的中等精度标注器。某些歧义切分（"灌了铅"中"灌了"动词 + "铅"名词 vs "灌"动词 + "了"助词 + "铅"名词）会影响骨架稳定性。未来可换 hanlp / stanza 提升精度。
2. **DeepSeek-only**：本结果反映的是 `deepseek-v4-flash` 的指纹。换其他模型（Qwen / Doubao / 文心）会有不同的人名池、不同的副词癖。下一步可以横向对比，看哪些是"该模型独有"、哪些是"中文 LLM 普遍"。
3. **段落与篇章层未做**：现结构报告只到句子层。段落开头/结尾分布、对话:叙述比、转场词密度等更高层指纹未覆盖。
4. **B 题材层未启用**：跨题材污染问题未完全解决。
5. **未做精细去重**：DeepSeek 在多轮生成中可能给出近似句子；本次未做近邻去重，理论上会高估 AI 内部频率。但 11.5 万句的体量下影响有限。

### 5.5 实用产出

直接可用：
- `output/slop_skeletons_L1_n4.csv` 的 top 50 行可作为 **antislop 规则的核心词表**（每条骨架配 3 个例句，人工核验后投入使用）
- `output/slop_trigrams.csv` 的 top 100 是字面层的补充
- 结构层"破折号每千字不超过 1.5"是最简单可执行的整段过滤规则

---

## 六、复现指南

### 6.1 环境

```bash
pip install jieba wordfreq opencc-python-reimplemented huggingface_hub datasets openai
```

### 6.2 步骤

```powershell
# 1. 下载人类基线 A 主体（webnovel）
python download_human_general.py --mode novel --max-rows-per-source 0

# 2. 清洗并合并真人小说（小说合集/ 目录下手工准备）
python clean_and_merge_novels.py

# 3. 生成 AI 语料（多 key 并发，约 1 小时）
python generate_ai_corpus.py --rounds 45 --delay 0

# 4. 字面层分析（L0）
python cn_slop_fingerprint.py --ai corpus\ai --human-general corpus\human_general --out output

# 5. 句式层分析（L1 + L2）
python cn_slop_skeletons.py --ai corpus\ai --human-general corpus\human_general --out output
```

### 6.3 输出文件

```
output/
├── slop_words.csv               L0 单词
├── slop_bigrams.csv             L0 二元
├── slop_trigrams.csv            L0 三元
├── slop_char_ngrams.csv         L0 字符 n-gram
├── slop_skeletons_L1_n4.csv     L1 混合骨架 4-gram（主结果）
├── slop_skeletons_L1_n5.csv     L1 混合骨架 5-gram
├── slop_pos_templates_L2_n4.csv L2 纯 POS 模板 4-gram（对照）
├── slop_pos_templates_L2_n5.csv  ...
├── slop_pos_templates_L2_n6.csv
├── slop_pos_templates_L2_n7.csv
├── slop_pos_templates_L2_n8.csv
└── structure_report.txt          结构层
```

---

## 七、参考文献

1. Padmakumar, A., et al. (2025). **Antislop: A Comprehensive Framework for Identifying and Eliminating Repetitive Patterns in Language Models**. arXiv:2510.15061. https://arxiv.org/abs/2510.15061

2. Shaib, C., Elazar, Y., Li, J., & Wallace, B. (2024). **Detection and Measurement of Syntactic Templates in Generated Text**. EMNLP 2024. https://aclanthology.org/2024.emnlp-main.368/ · arXiv:2407.00211 · code: https://github.com/cshaib/syntactic_templates

3. McGovern, H., et al. (2024). **Your Large Language Models Are Leaving Fingerprints**. arXiv:2405.14057. https://arxiv.org/pdf/2405.14057

4. Anonymous (2025). **Detecting Stylistic Fingerprints of Large Language Models**. arXiv:2503.01659. https://arxiv.org/abs/2503.01659

5. Anonymous (2024). **Stylometry Recognizes Human and LLM-Generated Texts in Short Samples**. ScienceDirect / Expert Systems with Applications.

6. wordfreq (Python package). https://pypi.org/project/wordfreq/ — 中文词频底数

7. jieba (Python package). https://github.com/fxsjy/jieba — 中文分词与 POS 标注

8. OpenCC. https://github.com/BYVoid/OpenCC — 简繁/异体字归一化

9. HuggingFace Datasets used as human baseline:
   - `az237234926/chinese-novel-dataset` — webnovel 真人原文（取 `input` 字段，去 AI 续写部分）

10. 真人小说补充（GPT 前出版/完稿）：
    - 刘慈欣《三体》
    - 余华《活着》
    - 紫金陈《无证之罪》
    - 都梁《亮剑》
    - 当年明月《明朝那些事儿》
    - 梦入神机《佛本是道》
    - 忘语《凡人修仙传》
    - 蝴蝶蓝《全职高手》
    - 《我真没想重生啊》

---

## 八、后续待办

- [ ] 段落级骨架（4-句滑窗的 POS-粗化结构指纹）
- [ ] 同一 prompt 横向对比 Qwen / 文心 / 豆包 / Doubao，分离"DeepSeek 独有"与"中文 LLM 普遍"
- [ ] 题材层 B 自动化（按文件题材标签分组，逐题材跑 B 流水线）
- [ ] 把 L1 top 100 骨架对接到 Antislop Sampler，做端到端去 slop 验证
- [ ] 句子嵌入聚类层（路径 2，留作补充诊断）
