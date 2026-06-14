# 中文 AI 味（slop）指纹提取工具 / Chinese AI Slop Fingerprint Toolkit

[English](#english) · [中文](#中文)

---

## 中文

### 这个项目是干什么的

一套从中文小说语料里**自动识别出大语言模型"AI 味"**的工具链。

你给它两份语料：一份是 LLM 生成的中文小说，一份是真人写的中文小说。它会按四个抽象层（从字面词到句式骨架到结构密度）做频率对比，输出**哪些词、短语、句式套路、写作习惯是 AI 在过度使用、人类几乎不用**——这些就是"AI 味"的具体来源。

输出能直接用于：

- 给 AI 生成的稿子做 antislop 改写清单（"看到这些立刻改"）
- 检测一段中文文本是不是 AI 写的（带高置信度证据链）
- 给 antislop 解码器 / system prompt / DPO 训练提供禁用模式表
- 做 LLM 横向对比（同一框架跑 Qwen / 文心 / 豆包，看各模型的指纹差异）

具体方法、实验设置和结果分析见 [`docs/RESEARCH.md`](docs/RESEARCH.md)。

### 核心方法：四层指纹

```
L0 字面 n-gram      —— 「空气中弥漫着」这种原句一字不差的 slop
L1 混合骨架（核心）  —— 「<N>拉得很长」这种保留实词+替换变量位的句式套路
L2 纯 POS 模板      —— 复现 Shaib et al. EMNLP 2024（对照参考，中文里效果较弱）
结构指标           —— 破折号密度、句长方差等不依赖词表的宏观信号
```

频率比 `ρ = AI每百万频率 / (人类每百万频率 + 0.5)`，ρ ≥ 3 视作候选。

**L1 是本项目核心增量**——填补了字面 n-gram 与纯 POS 模板之间的空位，对中文 slop 检测特别有效。详见 [`docs/RESEARCH.md`](docs/RESEARCH.md)。

### 安装

需要 Python 3.10+。

```bash
pip install jieba wordfreq opencc-python-reimplemented openai datasets huggingface_hub
```

### 用法

#### 步骤 0：准备 API key

复制示例配置并填上你的 DeepSeek（或任何 OpenAI 兼容）API key：

```bash
cp config.example.json config.json
# 编辑 config.json，把 sk-YOUR_API_KEY_HERE 替换为真实 key
```

支持单个 key 或多个 key 并发（写在 `llmApiKeys` 数组里）。

#### 步骤 1：生成 AI 语料（如果你没用我们提供的）

```bash
python generate_ai_corpus.py --rounds 45 --delay 0
```

- 15 个小说题材 × 3 个 prompt × 45 轮 = 2025 段，约 287 万汉字
- 多 key 自动并发，约 1 小时完成（取决于 key 数）
- 已存在文件自动跳过，断点可续
- 输出到 `corpus/ai/`

**注**：仓库里已经附带了一份用 `deepseek-v4-flash` 生成的现成 AI 语料在 `corpus/ai/`，你可以直接跳到步骤 2。

#### 步骤 2：自备人类基线

仓库**不包含**人类基线语料，需要自备真人写的中文小说 `.txt`，放入 `corpus/human_general/`。

可选辅助工具：

- `download_human_general.py` 从 HuggingFace 下载网文基线（题材主要为仙侠玄幻）
- `clean_and_merge_novels.py` 把你手头的 .txt 真人小说做清洗（剥离章节标题、出版信息、水印）后输出到 `corpus/human_general/`

> **硬约束**：
> 1. **人类基线必须是 GPT 前（2022 年底之前）的真人作品**，否则 AI 续写会污染基线。
> 2. **AI 语料与人类基线的文体必须对齐**——小说对小说。混入问答/论坛/新闻等异类文体会把题材正常词误判成 slop。
> 3. 建议**覆盖你 AI 语料里出现的所有题材**，否则跨题材污染会把题材正常词标成 slop。

#### 步骤 3：跑 L0 字面分析

```bash
python cn_slop_fingerprint.py \
    --ai corpus/ai \
    --human-general corpus/human_general \
    --out output
```

可选参数：
- `--human-genre <dir>`：题材层 B（同题材人类基线），启用三标签精细分类
- `--min-ai-count N`：AI 中至少出现 N 次（默认 5）
- `--ratio-threshold T`：ρ 阈值（默认 3.0）
- `--topk K`：每张表导出前 K 个结果（默认 300）

输出：`slop_words.csv` / `slop_bigrams.csv` / `slop_trigrams.csv` / `slop_char_ngrams.csv` / `structure_report.txt`

#### 步骤 4：跑 L1+L2 句式骨架分析

```bash
python cn_slop_skeletons.py \
    --ai corpus/ai \
    --human-general corpus/human_general \
    --out output
```

可选参数：
- `--n-l1 4 5`：L1 骨架长度（默认 4 和 5 都跑）
- `--n-l2 4 5 6 7 8`：L2 纯 POS 模板长度
- `--min-anchors 2`：L1 骨架至少要有几个实词锚点
- `--min-ai-count-l1 10` / `--min-ai-count-l2 20`

输出：`slop_skeletons_L1_n4.csv` / `slop_skeletons_L1_n5.csv` / `slop_pos_templates_L2_n{4..8}.csv`

L1 表每行包含骨架、ρ 值、AI/人类出现次数、实词锚点数、**3 个真实 AI 例句**（关键诊断信息）。

### 输出文件说明

```
output/
├── slop_words.csv               L0 单词级 slop（含 wordfreq 基准）
├── slop_bigrams.csv             L0 词级二元组合
├── slop_trigrams.csv            L0 词级三元组合（最具诊断价值的字面层）
├── slop_char_ngrams.csv         L0 字符级 2/3/4-gram
├── slop_skeletons_L1_n4.csv     L1 混合骨架 4 元（★ 推荐首选）
├── slop_skeletons_L1_n5.csv     L1 混合骨架 5 元
├── slop_pos_templates_L2_n4.csv L2 纯 POS 4 元（对照参考）
├── slop_pos_templates_L2_n{5..8}.csv
└── structure_report.txt         句长、破折号、感叹号、省略号、排比段密度对比
```

每个 CSV 都按 ρ 降序排列。L1 CSV 含 3 列例句方便人工核验。

### 项目结构

```
.
├── cn_slop_fingerprint.py     L0 字面 n-gram 分析
├── cn_slop_skeletons.py       L1+L2 句式骨架分析（核心新增）
├── generate_ai_corpus.py      DeepSeek 等 API 批量生成 AI 语料（多 key 并发）
├── download_human_general.py  从 HuggingFace 下载人类基线
├── clean_and_merge_novels.py  清洗手工准备的真人小说
├── config.example.json        API 配置示例（复制为 config.json 后填 key）
├── corpus/
│   └── ai/                    DeepSeek 生成的 AI 语料（已上传，2026 段）
├── output/                    分析结果（已上传，作示例）
└── docs/
    ├── AI味自检清单.md         ★ 现成的禁用词表+句式表+system prompt 模板（不跑工具就能直接用）
    └── RESEARCH.md            完整方法论 / 实验设置 / 结果分析 / 参考文献
```

### 🎯 直接拿来用：现成的成果

如果你不想跑工具、只想用结果（基于 DeepSeek `deepseek-v4-flash` 跑出的指纹），**先看这份清单**：

> 📋 [`docs/AI味自检清单.md`](docs/AI味自检清单.md)

里面有：
- **5 条硬指标**（破折号 / 句长 / 比喻句密度 等）—— 复制贴给 Word 计数就行
- **50 个 AI 高频词**（按副词癖 / 形容词癖 / 身体器官癖 / 模型默认人名 等 7 类分组）
- **30 个 AI 句式套路**（带 AI 用法 + 建议替代写法）
- **3 种使用场景**（改稿 / system prompt / AI 文检测）
- **完整 system prompt 模板**（可直接复制粘贴到任何 AI 写作助手）

如果你的工作流是「AI 写初稿 + 我改」，按清单里的 5 步流程过一遍稿，约 30 分钟能去掉 80% 的 AI 味。

### 关键发现速览

跑完一遍后会看到（基于 DeepSeek `deepseek-v4-flash`）：

- **破折号 17.4× 过载**：AI 每千字 10.45 个，人类 0.60 个——最稳健的单一指标
- **句长方差只有人类一半**：AI 句子机械化均匀，人类长短交错
- **"拉得很长"骨架** ρ=306（AI 138 次，人类 **0** 次）：换主语换不掉的句式套路
- **模型默认人名癖**：「沈砚」「陈默」「林默」反复出现，跨题材未变
- **6 类 AI 病**：物理动作慢镜头 / 模糊比喻 / 感官放大 / 声响修辞 / 失控病理化 / 系统流

完整结果分析见 [`docs/RESEARCH.md`](docs/RESEARCH.md)。

### 局限

1. **POS 标注精度有限**：jieba.posseg 是 HMM 中等精度。歧义切分会影响骨架稳定性。换 hanlp / stanza 可提升。
2. **仅 DeepSeek**：本工具不绑定模型，但仓库附带的样本结果反映的是 `deepseek-v4-flash`。换其他模型重跑可得不同指纹。
3. **题材层 B 未自动化**：得手动准备同题材真人基线。
4. **段落级未覆盖**：现结构指标到句子层，段首词分布 / 对话叙述比 / 转场密度等更高层指纹未实现。

### 参考文献

1. Padmakumar, A., et al. (2025). **Antislop: A Comprehensive Framework for Identifying and Eliminating Repetitive Patterns in Language Models**. arXiv:2510.15061. https://arxiv.org/abs/2510.15061
2. Shaib, C., Elazar, Y., Li, J., & Wallace, B. (2024). **Detection and Measurement of Syntactic Templates in Generated Text**. EMNLP 2024. https://aclanthology.org/2024.emnlp-main.368/ · code: https://github.com/cshaib/syntactic_templates
3. McGovern, H., et al. (2024). **Your Large Language Models Are Leaving Fingerprints**. arXiv:2405.14057. https://arxiv.org/pdf/2405.14057
4. **wordfreq** Python package. https://pypi.org/project/wordfreq/
5. **jieba** Chinese segmentation + POS. https://github.com/fxsjy/jieba
6. **OpenCC** Chinese script conversion. https://github.com/BYVoid/OpenCC
7. HuggingFace dataset `az237234926/chinese-novel-dataset` (used for `input` field as human baseline)

完整参考文献和实验细节见 [`docs/RESEARCH.md`](docs/RESEARCH.md)。

### 许可

MIT License.

仓库附带的 AI 语料（`corpus/ai/`）由 DeepSeek API 生成，遵循 MIT。
人类基线**不**包含在仓库中——用户需自备 GPT 前的 .txt 真人小说，注意尊重原作版权。

---

## English

### What this project does

A toolkit that **automatically identifies the "AI slop" in Chinese novel generation** by LLMs.

Feed it two corpora — one written by an LLM, one by humans — and it runs 4 layers of frequency-ratio analysis (literal n-grams → hybrid skeletons → pure POS templates → structural metrics). Output: **which words, phrases, syntactic patterns, and macro habits the LLM overuses vs humans hardly use**. Those are the concrete locus of "AI taste".

Outputs feed directly into:

- An antislop rewrite checklist for AI-generated drafts
- A high-confidence detector for AI-written Chinese text
- Banned-pattern lists for antislop samplers / system prompts / DPO training
- Cross-model fingerprinting (run the same framework on Qwen / Doubao / etc.)

For full methodology, experimental setup, and result analysis, see [`docs/RESEARCH.md`](docs/RESEARCH.md).

### Core method: 4-layer fingerprint

```
L0 literal n-gram      — verbatim slop like "空气中弥漫着" (the air was filled with)
L1 hybrid skeleton     — patterns like "<N>拉得很长" — keep content verbs, replace variable nouns
                         ★ The core contribution of this project
L2 pure POS template   — replicates Shaib et al. EMNLP 2024 in Chinese (baseline reference)
Structural metrics     — em-dash density, sentence-length variance, etc.
```

Frequency ratio `ρ = fpm_AI / (fpm_human + 0.5)`, with ρ ≥ 3 flagged as slop candidate.

**L1 is the key novel contribution**, filling the gap between literal n-grams (too rigid for Chinese) and pure POS templates (too loose — Chinese SVO is too uniform for raw POS to discriminate). See [`docs/RESEARCH.md`](docs/RESEARCH.md) for the empirical comparison.

### Install

Requires Python 3.10+.

```bash
pip install jieba wordfreq opencc-python-reimplemented openai datasets huggingface_hub
```

### Usage

#### Step 0: API config

```bash
cp config.example.json config.json
# Edit config.json — fill in your DeepSeek (or any OpenAI-compatible) API key
```

Supports single-key or multi-key concurrent generation (list keys in `llmApiKeys`).

#### Step 1: Generate AI corpus (or use the bundled one)

```bash
python generate_ai_corpus.py --rounds 45 --delay 0
```

- 15 novel genres × 3 prompts × 45 rounds = 2025 segments, ~2.87M Chinese characters
- Auto-parallelized across all keys; existing files auto-skipped (resumable)
- Outputs to `corpus/ai/`

**Note**: A pre-generated AI corpus from `deepseek-v4-flash` is bundled in `corpus/ai/`. Skip to Step 2 if you want to use it.

#### Step 2: Provide your own human baseline

The repo **does not include** human baseline. You need to supply real-author Chinese novel `.txt` files into `corpus/human_general/`.

Helper scripts:

- `download_human_general.py` — fetches a web-novel baseline from HuggingFace (mostly xianxia/xuanhuan)
- `clean_and_merge_novels.py` — cleans your own `.txt` novels (strips chapter headers, publisher metadata, watermarks) and writes them into `corpus/human_general/`

> **Hard constraints**:
> 1. **Baseline must be pre-GPT (before late 2022) human writing**. Post-GPT text may contain AI rewrites and will invert your results.
> 2. **AI corpus and human baseline must be genre-aligned**: novels vs novels. Mixing Q&A / forum / news content will cause genre-native words to be mis-flagged as slop.
> 3. **Cover every genre that appears in your AI corpus**, otherwise cross-genre pollution will mis-flag genre-native words as slop.

#### Step 3: Run L0 (literal n-gram analysis)

```bash
python cn_slop_fingerprint.py \
    --ai corpus/ai \
    --human-general corpus/human_general \
    --out output
```

Optional flags:
- `--human-genre <dir>`: enable genre-layer (B) for fine-grained 3-way labeling
- `--min-ai-count N` (default 5)
- `--ratio-threshold T` (default 3.0)
- `--topk K` (default 300)

#### Step 4: Run L1 + L2 (skeleton + POS template analysis)

```bash
python cn_slop_skeletons.py \
    --ai corpus/ai \
    --human-general corpus/human_general \
    --out output
```

Optional flags:
- `--n-l1 4 5`: L1 skeleton lengths
- `--n-l2 4 5 6 7 8`: L2 POS template lengths
- `--min-anchors 2`: minimum content-word anchors per L1 skeleton
- `--min-ai-count-l1 10` / `--min-ai-count-l2 20`

L1 output includes 3 example sentences per skeleton for manual verification.

### Output files

```
output/
├── slop_words.csv               L0 unigram (wordfreq baseline)
├── slop_bigrams.csv             L0 word bigram
├── slop_trigrams.csv            L0 word trigram (most diagnostic literal layer)
├── slop_char_ngrams.csv         L0 char 2/3/4-gram
├── slop_skeletons_L1_n4.csv     L1 hybrid skeleton 4-gram (★ recommended)
├── slop_skeletons_L1_n5.csv     L1 hybrid skeleton 5-gram
├── slop_pos_templates_L2_n{4..8}.csv  L2 pure POS templates (reference)
└── structure_report.txt         Macro structural metrics
```

Sorted by ρ. L1 CSVs include 3 example AI sentences per row.

### Project layout

```
.
├── cn_slop_fingerprint.py     L0 literal n-gram analysis
├── cn_slop_skeletons.py       L1+L2 skeleton/POS template analysis (★ key contribution)
├── generate_ai_corpus.py      Batch AI corpus generation (multi-key parallel)
├── download_human_general.py  HuggingFace human baseline downloader
├── clean_and_merge_novels.py  Clean & merge user-provided real-author .txt novels
├── config.example.json        Copy to config.json and fill in API key(s)
├── corpus/
│   └── ai/                    Bundled DeepSeek AI corpus (2026 files)
├── output/                    Bundled example analysis results
└── docs/
    ├── AI味自检清单.md         ★ Ready-to-use Chinese cheatsheet (banned words/skeletons/sys prompt)
    └── RESEARCH.md            Full methodology / experiments / results / references
```

### 🎯 Ready-to-use deliverable

If you just want results (don't want to run the tool), see:

> 📋 [`docs/AI味自检清单.md`](docs/AI味自检清单.md) — Chinese-only cheatsheet distilled from the CSVs

It contains: **5 macro thresholds** (em-dash density etc.) · **50 AI-favored words** (grouped by 7 pathology types) · **30 sentence-skeleton patterns** (with AI usage examples and suggested rewrites) · **3 use-cases** (manual rewrite / system-prompt hardening / AI-detection) · a **drop-in system prompt template** for any AI writing assistant.

If you write with the workflow "AI drafts + I revise", following the 5-step process in the cheatsheet removes ~80% of AI taste in 30 minutes per chapter.

### Key findings (DeepSeek `deepseek-v4-flash`)

- **17.4× em-dash overload**: AI 10.45 per 1k chars vs human 0.60 — most robust single signal
- **Sentence length variance halved**: AI sentences uniformly mid-length; humans alternate short/long
- **"拉得很长" (stretched long) skeleton** ρ=306 with AI 138 vs human **0**: pattern survives all subject swaps
- **Model default-name fetish**: 沈砚 / 陈默 / 林默 recur across all 15 genres
- **6 AI pathologies**: physical-action slow-mo / vague metaphor / sensory zoom / sonic rhetoric / loss-of-control / system-stream prompts

Full result analysis in [`docs/RESEARCH.md`](docs/RESEARCH.md).

### Limitations

1. **Limited POS tagger accuracy**: jieba.posseg is HMM-based mid-quality. Ambiguous segmentation hurts skeleton stability. Swap in hanlp / stanza for higher precision.
2. **DeepSeek only**: tool is model-agnostic, but bundled results reflect `deepseek-v4-flash`. Re-run on other LLMs for their unique fingerprints.
3. **Genre-layer B not automated**: requires manually-curated same-genre human baseline.
4. **Paragraph-level not yet implemented**: structural metrics stop at sentence level. Paragraph-opening word distribution, dialogue-to-narrative ratio, transition density are future work.

### References

1. Padmakumar, A., et al. (2025). **Antislop: A Comprehensive Framework for Identifying and Eliminating Repetitive Patterns in Language Models**. arXiv:2510.15061. https://arxiv.org/abs/2510.15061
2. Shaib, C., Elazar, Y., Li, J., & Wallace, B. (2024). **Detection and Measurement of Syntactic Templates in Generated Text**. EMNLP 2024. https://aclanthology.org/2024.emnlp-main.368/ · code: https://github.com/cshaib/syntactic_templates
3. McGovern, H., et al. (2024). **Your Large Language Models Are Leaving Fingerprints**. arXiv:2405.14057. https://arxiv.org/pdf/2405.14057
4. **wordfreq**. https://pypi.org/project/wordfreq/
5. **jieba**. https://github.com/fxsjy/jieba
6. **OpenCC**. https://github.com/BYVoid/OpenCC
7. HuggingFace dataset `az237234926/chinese-novel-dataset` (used as human baseline source via the `input` field)

Full reference list and experimental details in [`docs/RESEARCH.md`](docs/RESEARCH.md).

### License

MIT License.

The bundled AI corpus in `corpus/ai/` was generated via DeepSeek API and is released under MIT.
Human baseline is **not** included — users must supply their own pre-GPT real-author .txt novels, respecting original copyrights.
