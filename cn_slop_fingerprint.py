#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
中文 AI 味（slop）指纹提取 —— 字面层（L0）

对 AI 语料与人类基线做词级 + 字符级 n-gram 频率比 ρ = fpm_AI / (fpm_human + 0.5) 统计，
输出 unigram / bigram / trigram / char-ngram 4 张候选 slop 表 + 一份结构指标对比报告。

用法：
    python cn_slop_fingerprint.py \
        --ai ./corpus/ai \
        --human-general ./corpus/human_general \
        [--human-genre ./corpus/human_genre] \
        --out ./output

依赖：jieba wordfreq opencc-python-reimplemented
"""

import argparse
import csv
import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path

# ── 检查依赖 ──
try:
    import jieba
except ImportError:
    print("错误：未安装 jieba，请运行 pip install jieba", file=sys.stderr)
    sys.exit(1)

try:
    from wordfreq import word_frequency
except ImportError:
    print("错误：未安装 wordfreq，请运行 pip install wordfreq", file=sys.stderr)
    sys.exit(1)

# 简繁/异体字定向修正映射（OpenCC tw2s/t2s 后仍残留的异体串）
# 仅修已确认的词串，避免误伤合法字（「幺」「抬」本身合法，不可全局替换）
VARIANT_FIX_MAP = {
    "什幺": "什么",
    "那幺": "那么",
    "怎幺": "怎么",
    "要幺": "要么",
    "这幺": "这么",
    "多幺": "多么",
    "为什幺": "为什么",
    "擡头": "抬头",
    "擡手": "抬手",
    "擡眼": "抬眼",
    "擡起": "抬起",
}

# 含可疑异体字残留的字符集合（用于在输出中标记疑似噪音）
SUSPICIOUS_VARIANT_CHARS = set("幺擡")

# 简繁/异体字转换
_opencc_config_used = "none"
try:
    import opencc
    # 优先用 t2s（通用繁→简），覆盖比 tw2s 更全
    _t2s_converter = None
    for cfg in ("t2s", "tw2s"):
        try:
            _t2s_converter = opencc.OpenCC(cfg)
            _opencc_config_used = cfg
            break
        except Exception:
            continue

    def normalize_chinese(text: str) -> str:
        """将繁体/异体字统一转为简体，并修正已知异体字残留。"""
        if _t2s_converter is not None:
            text = _t2s_converter.convert(text)
        for k, v in VARIANT_FIX_MAP.items():
            if k in text:
                text = text.replace(k, v)
        return text
except ImportError:
    def normalize_chinese(text: str) -> str:
        for k, v in VARIANT_FIX_MAP.items():
            if k in text:
                text = text.replace(k, v)
        return text


# ── 停用词（unigram 过滤；不影响 bigram/trigram/char-ngram）──
UNIGRAM_STOPWORDS = set((
    "的 了 和 是 在 我 你 他 她 它 们 这 那 有 就 都 也 要 会 着 过 吧 呢 啊 吗 "
    "与 之 而 被 把 让 给 对 从 向 等 及 或 但 却 并 则 于 以 为 所 其 此 该 "
    "上 下 中 里 外 前 后 又 还 没 不 很 太 最 更 才 已 再 一 二 三 个 些 "
    "我们 你们 他们 她们 它们 这个 那个 这些 那些 这样 那样 怎么 什么 "
    "可以 可能 已经 因为 所以 但是 然后 如果 虽然 即使 还是 或者 而且 "
    "一个 一种 一些 一样 一直 一定 一切 自己 没有 知道 觉得 看到 听到 "
    "说 看 听 想 来 去 走 做 用 拿"
).split())

# 静默 jieba 的加载日志
jieba.setLogLevel(logging.WARNING)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── 正则 ──
RE_CHINESE = re.compile(r"[一-鿿]+")
# 句子切分：按句号、问号、感叹号、省略号、破折号切分
RE_SENTENCE_SPLIT = re.compile(r"[。？！…]+|——")


# ============================================================
# 语料读取
# ============================================================

def read_corpus_dir(dirpath: str) -> str:
    """读取目录下所有 .txt 文件，拼成一整个字符串返回。"""
    p = Path(dirpath)
    if not p.exists():
        logger.error(f"目录不存在：{dirpath}")
        sys.exit(1)
    txt_files = sorted(p.glob("*.txt"))
    if not txt_files:
        logger.error(f"目录为空（无 .txt 文件）：{dirpath}")
        sys.exit(1)
    parts = []
    for f in txt_files:
        try:
            parts.append(f.read_text(encoding="utf-8"))
        except UnicodeDecodeError:
            try:
                parts.append(f.read_text(encoding="gbk"))
            except Exception as e:
                logger.warning(f"无法读取 {f}，跳过：{e}")
    total = "".join(parts)
    # 简繁归一化
    total = normalize_chinese(total)
    logger.info(f"  读取 {dirpath}：{len(txt_files)} 个文件，共 {len(total)} 字符（已归一化简繁）")
    return total, len(txt_files)


def load_manifest(path: str):
    """读取 manifest（JSON 或 CSV），在日志中汇总打印。"""
    p = Path(path)
    if not p.exists():
        logger.warning(f"manifest 文件不存在：{path}，跳过")
        return
    suffix = p.suffix.lower()
    records = []
    if suffix == ".json":
        with open(p, encoding="utf-8") as f:
            records = json.load(f)
    elif suffix == ".csv":
        with open(p, encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            records = list(reader)
    else:
        logger.warning(f"manifest 格式不支持（仅 JSON/CSV）：{path}")
        return
    logger.info("── manifest 汇总 ──")
    for r in records:
        logger.info(f"  文件={r.get('file','?')} | 来源={r.get('source','?')} | 年代={r.get('year','?')}")
    logger.info(f"  共 {len(records)} 条记录")


# ============================================================
# 分词与 n-gram
# ============================================================

def tokenize_chinese(text: str) -> list[str]:
    """用 jieba 分词，只保留纯中文词。"""
    words = jieba.lcut(text)
    return [w for w in words if RE_CHINESE.fullmatch(w)]


def count_word_ngrams(tokens: list[str], n: int) -> Counter:
    """统计词级 n-gram 频率。"""
    c = Counter()
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i:i + n])
        c[gram] += 1
    return c


def extract_chinese_runs(text: str) -> list[str]:
    """提取文本中连续的中文段（去掉标点、空格等间隔）。"""
    return RE_CHINESE.findall(text)


def count_char_ngrams(text: str, n: int) -> Counter:
    """在连续中文段内取字符级 n-gram。"""
    c = Counter()
    for run in extract_chinese_runs(text):
        for i in range(len(run) - n + 1):
            c[run[i:i + n]] += 1
    return c


# ============================================================
# 频率计算
# ============================================================

def to_fpm(counter: Counter, total_tokens: int) -> dict[str, float]:
    """将计数转为每百万频率（fpm）。"""
    if total_tokens == 0:
        return {}
    factor = 1_000_000 / total_tokens
    return {k: v * factor for k, v in counter.items()}


def compute_ratio(fpm_ai: float, fpm_human: float, floor: float = 0.5) -> float:
    """计算频率比 ρ = fpm_ai / (fpm_human + floor)。"""
    return fpm_ai / (fpm_human + floor)


# ============================================================
# unigram 人类基准：使用 wordfreq
# ============================================================

def wordfreq_fpm(word: str) -> float:
    """用 wordfreq 查中文词频，转为每百万。"""
    freq = word_frequency(word, "zh")
    return freq * 1_000_000


# ============================================================
# 结构型检测
# ============================================================

def split_sentences(text: str) -> list[str]:
    """将文本切分为句子列表（去除空句）。"""
    raw = RE_SENTENCE_SPLIT.split(text)
    sentences = []
    for s in raw:
        # 只保留含中文的句子
        cleaned = "".join(RE_CHINESE.findall(s))
        if len(cleaned) >= 2:
            sentences.append(cleaned)
    return sentences


def compute_structure_metrics(text: str) -> dict:
    """计算结构型指标。"""
    sentences = split_sentences(text)
    if not sentences:
        return {"avg_sent_len": 0, "std_sent_len": 0,
                "dash_per_k": 0, "excl_per_k": 0, "ellipsis_per_k": 0,
                "parallel_segments": 0, "total_sentences": 0}
    # 句长
    lens = [len(s) for s in sentences]
    avg_len = sum(lens) / len(lens)
    std_len = (sum((x - avg_len) ** 2 for x in lens) / len(lens)) ** 0.5

    # 总中文字符数（用于每千字密度）
    total_chars = sum(len(run) for run in extract_chinese_runs(text))
    k = total_chars / 1000 if total_chars > 0 else 1

    # 标点密度（兼容多种破折号写法）
    dash_count = text.count("——") + text.count("—") + text.count("──") + text.count("━━")
    excl_count = text.count("！") + text.count("!")
    ellipsis_count = text.count("……") + text.count("…") + text.count("......")

    # 疑似排比/堆短句段：连续 ≥3 句，句长都在 4-18 字且彼此相差 ≤2 字
    parallel_segments = 0
    run_start = 0
    while run_start < len(lens):
        run_end = run_start + 1
        while run_end < len(lens):
            sub = lens[run_start:run_end + 1]
            if all(4 <= l <= 18 for l in sub) and (max(sub) - min(sub) <= 2):
                run_end += 1
            else:
                break
        run_length = run_end - run_start
        if run_length >= 3:
            parallel_segments += 1
            run_start = run_end
        else:
            run_start += 1

    # 排比段密度归一化为每千句
    ks = len(sentences) / 1000 if len(sentences) > 0 else 1

    return {
        "avg_sent_len": round(avg_len, 2),
        "std_sent_len": round(std_len, 2),
        "dash_per_k": round(dash_count / k, 2),
        "excl_per_k": round(excl_count / k, 2),
        "ellipsis_per_k": round(ellipsis_count / k, 2),
        "parallel_per_ks": round(parallel_segments / ks, 2),
        "total_sentences": len(sentences),
    }


# ============================================================
# 标签分类
# ============================================================

def classify(rho_a: float, rho_b: float, threshold: float) -> str:
    """
    三类标签：
      通用slop：ρ_A ≥ T 且 ρ_B ≥ T
      疑似题材词误判：ρ_A ≥ T 且 ρ_B < T
      题材专属slop：ρ_A < T 且 ρ_B ≥ T
      （两者都未标记 → 忽略，不会进入此函数）
    """
    a_flagged = rho_a >= threshold
    b_flagged = rho_b >= threshold
    if a_flagged and b_flagged:
        return "通用slop"
    elif a_flagged and not b_flagged:
        return "疑似题材词误判"
    elif not a_flagged and b_flagged:
        return "题材专属slop"
    else:
        return ""


# ============================================================
# 主流程
# ============================================================

def build_table(ai_counter: Counter, human_a_fpm_func, human_b_counter: Counter,
                ai_total: int, hb_total: int,
                min_ai_count: int, threshold: float, topk: int,
                floor: float = 0.5, is_unigram: bool = False,
                b_enabled: bool = True) -> list[dict]:
    """
    构建一张结果表。
    human_a_fpm_func: 对于 unigram 是 wordfreq_fpm 函数；其他情况是字典 lookup。
    """
    rows = []
    for pattern, ai_count in ai_counter.items():
        if ai_count < min_ai_count:
            continue

        # unigram：跳过停用词
        if is_unigram:
            word_for_stop = pattern if isinstance(pattern, str) else pattern[0]
            if word_for_stop in UNIGRAM_STOPWORDS:
                continue
            if len(word_for_stop) < 2:
                # 单字 unigram 噪音过大（多为副词/虚词/语气词），跳过
                continue

        # AI fpm
        fpm_ai = ai_count * 1_000_000 / ai_total if ai_total > 0 else 0

        # 人类 A fpm
        if is_unigram:
            # unigram：wordfreq
            word = pattern if isinstance(pattern, str) else pattern[0]
            fpm_ha = human_a_fpm_func(word)
            ha_count = "N/A(wordfreq)"
        else:
            # bigram/trigram/char-ngram：从语料统计
            if callable(human_a_fpm_func):
                fpm_ha = human_a_fpm_func.get(pattern, 0) if isinstance(human_a_fpm_func, dict) else 0
            else:
                fpm_ha = human_a_fpm_func.get(pattern, 0)
            ha_count = int(fpm_ha * hb_total / 1_000_000) if isinstance(human_a_fpm_func, dict) else 0

        # 人类 B fpm
        hb_count = human_b_counter.get(pattern, 0)
        fpm_hb = hb_count * 1_000_000 / hb_total if hb_total > 0 else 0

        # 频率比
        rho_a = compute_ratio(fpm_ai, fpm_ha, floor)
        if b_enabled:
            rho_b = compute_ratio(fpm_ai, fpm_hb, floor)
            label = classify(rho_a, rho_b, threshold)
        else:
            # B 未启用：仅按 A 判定，标签退化为「仅A通用slop」
            rho_b = 0.0
            label = "仅A通用slop" if rho_a >= threshold else ""
        if not label:
            continue

        # 格式化模式名称
        if isinstance(pattern, tuple):
            display = " ".join(pattern)
        else:
            display = pattern

        suspicious = "是" if any(c in SUSPICIOUS_VARIANT_CHARS for c in display) else ""

        rows.append({
            "模式": display,
            "ρ_A": round(rho_a, 2),
            "ρ_B": round(rho_b, 2) if b_enabled else "N/A",
            "标签": label,
            "AI出现次数": ai_count,
            "人类A出现次数": ha_count if not is_unigram else "N/A(wordfreq)",
            "人类B出现次数": hb_count,
            "AI每百万": round(fpm_ai, 2),
            "疑似异体字噪音": suspicious,
            "是否保留(人工填:删/留)": "",
        })

    # 按 max(ρ_A, ρ_B) 降序
    rows.sort(key=lambda r: max(r["ρ_A"], r["ρ_B"] if isinstance(r["ρ_B"], (int, float)) else 0), reverse=True)
    return rows[:topk]


def build_table_with_ha_counter(ai_counter: Counter, ha_counter: Counter, hb_counter: Counter,
                                ai_total: int, ha_total: int, hb_total: int,
                                min_ai_count: int, threshold: float, topk: int,
                                floor: float = 0.5, b_enabled: bool = True) -> list[dict]:
    """构建 bigram/trigram/char-ngram 结果表（人类 A 也是从语料统计）。"""
    rows = []
    for pattern, ai_count in ai_counter.items():
        if ai_count < min_ai_count:
            continue

        fpm_ai = ai_count * 1_000_000 / ai_total if ai_total > 0 else 0

        ha_count = ha_counter.get(pattern, 0)
        fpm_ha = ha_count * 1_000_000 / ha_total if ha_total > 0 else 0

        hb_count = hb_counter.get(pattern, 0)
        fpm_hb = hb_count * 1_000_000 / hb_total if hb_total > 0 else 0

        rho_a = compute_ratio(fpm_ai, fpm_ha, floor)
        if b_enabled:
            rho_b = compute_ratio(fpm_ai, fpm_hb, floor)
            label = classify(rho_a, rho_b, threshold)
        else:
            rho_b = 0.0
            label = "仅A通用slop" if rho_a >= threshold else ""
        if not label:
            continue

        if isinstance(pattern, tuple):
            display = " ".join(pattern)
        else:
            display = pattern

        suspicious = "是" if any(c in SUSPICIOUS_VARIANT_CHARS for c in display) else ""

        rows.append({
            "模式": display,
            "ρ_A": round(rho_a, 2),
            "ρ_B": round(rho_b, 2) if b_enabled else "N/A",
            "标签": label,
            "AI出现次数": ai_count,
            "人类A出现次数": ha_count,
            "人类B出现次数": hb_count if b_enabled else "N/A",
            "AI每百万": round(fpm_ai, 2),
            "疑似异体字噪音": suspicious,
            "是否保留(人工填:删/留)": "",
        })

    rows.sort(key=lambda r: max(r["ρ_A"], r["ρ_B"] if isinstance(r["ρ_B"], (int, float)) else 0), reverse=True)
    return rows[:topk]


def write_csv(rows: list[dict], filepath: str):
    """写出 CSV（utf-8-sig 编码）。"""
    if not rows:
        logger.warning(f"  {filepath}：无数据，跳过")
        return
    fieldnames = list(rows[0].keys())
    with open(filepath, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"  已写入 {filepath}（{len(rows)} 行）")


def write_structure_report(ai_metrics: dict, ha_metrics: dict, hb_metrics: dict, filepath: str):
    """写出结构型指标对比报告。"""
    lines = []
    lines.append("=" * 60)
    lines.append("中文小说 AI 味 —— 结构型指标对比报告")
    lines.append("=" * 60)
    lines.append("")

    header = f"{'指标':<25s} {'AI语料':>12s} {'人类通用(A)':>12s} {'人类题材(B)':>12s} {'AI/A比':>8s} {'AI/B比':>8s} {'标记':>10s}"
    lines.append(header)
    lines.append("-" * len(header))

    # 风格指标：参与 ⚠ 标记
    # 体量指标：仅作参考，不参与 ⚠
    keys_labels = [
        ("avg_sent_len", "平均句长(字)", True),
        ("std_sent_len", "句长标准差", True),
        ("dash_per_k", "破折号/千字", True),
        ("excl_per_k", "感叹号/千字", True),
        ("ellipsis_per_k", "省略号/千字", True),
        ("parallel_per_ks", "排比段/千句", True),
        ("total_sentences", "总句数(仅参考·不标⚠)", False),
    ]

    for key, label, flag_enabled in keys_labels:
        ai_val = ai_metrics[key]
        ha_val = ha_metrics[key]
        hb_val = hb_metrics[key]

        # 计算比值（双方都为 0 时视为无差异）
        if ai_val == 0 and ha_val == 0:
            ratio_a = 1.0
        elif ha_val == 0:
            ratio_a = float("inf")
        else:
            ratio_a = ai_val / ha_val

        if ai_val == 0 and hb_val == 0:
            ratio_b = 1.0
        elif hb_val == 0:
            ratio_b = float("inf")
        else:
            ratio_b = ai_val / hb_val

        # 差异 ≥1.5 倍标记（inf 视为显著差异，1.0 视为无差异）
        flags = []
        if flag_enabled:
            if ratio_a != 1.0 and (ratio_a >= 1.5 or (ratio_a > 0 and ratio_a <= 1 / 1.5)):
                flags.append("⚠A")
            if ratio_b != 1.0 and (ratio_b >= 1.5 or (ratio_b > 0 and ratio_b <= 1 / 1.5)):
                flags.append("⚠B")
        flag_str = " ".join(flags) if flags else ""

        lines.append(
            f"{label:<25s} {ai_val:>12.2f} {ha_val:>12.2f} {hb_val:>12.2f} "
            f"{ratio_a:>8.2f} {ratio_b:>8.2f} {flag_str:>10s}"
        )

    lines.append("")
    lines.append("注：⚠A = AI 与人类通用基线差异 ≥1.5 倍；⚠B = AI 与人类题材基线差异 ≥1.5 倍")
    lines.append("    句长标准差越小说明句式越机械（AI 常见特征）")
    lines.append("    排比段数越多说明堆砌短句越严重（AI 常见特征）")

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info(f"  已写入 {filepath}")


def main():
    parser = argparse.ArgumentParser(
        description="中文小说「AI 味」（slop）指纹提取工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  python cn_slop_fingerprint.py \\
    --ai ./corpus/ai \\
    --human-general ./corpus/human_general \\
    --human-genre ./corpus/human_genre \\
    --out ./output

注意：
  1. 喂入前应去掉章节标题、「第X章」、作者的话、网站水印、目录等非正文噪音
  2. 两份人类基线必须是 GPT 前（2022 年底之前）的文本，否则结果方向会反掉
        """,
    )
    parser.add_argument("--ai", required=True, help="AI 语料目录")
    parser.add_argument("--human-general", required=True, help="通用层人类基线目录（跨题材、GPT 前）")
    parser.add_argument("--human-genre", default=None, help="题材层人类基线目录（同题材、GPT 前），可选")
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument("--manifest", default=None, help="语料清单文件（JSON 或 CSV），可选")
    parser.add_argument("--min-ai-count", type=int, default=5, help="AI 语料中最低出现次数（默认 5）")
    parser.add_argument("--ratio-threshold", type=float, default=3.0, help="频率比阈值 T（默认 3.0）")
    parser.add_argument("--topk", type=int, default=300, help="每张表导出前 K 个结果（默认 300）")
    args = parser.parse_args()

    # ── 启动提醒 ──
    logger.info("=" * 60)
    logger.info("中文小说「AI 味」指纹提取工具 启动")
    logger.info("=" * 60)
    logger.info("⚠ 重要提醒：")
    logger.info("  1. 喂入前应去掉章节标题、「第X章」、作者的话、网站水印、目录等非正文噪音")
    logger.info("  2. 人类基线 A/B 必须是 GPT 前（2022 年底之前）的真人文本，否则结果方向会反掉")
    logger.info("  3. AI 语料与人类基线 A 的文体必须对齐（小说对小说），否则会把题材正常词当 slop")
    logger.info(f"  OpenCC 配置：{_opencc_config_used}（t2s > tw2s；未安装则跳过）")
    logger.info(f"  unigram 停用词数量：{len(UNIGRAM_STOPWORDS)}")
    logger.info(f"  定向异体字修正条数：{len(VARIANT_FIX_MAP)}")
    logger.info("")

    # ── 读取 manifest ──
    if args.manifest:
        load_manifest(args.manifest)

    # ── 读取语料 ──
    logger.info("── 读取语料 ──")
    ai_text, ai_files = read_corpus_dir(args.ai)
    ha_text, ha_files = read_corpus_dir(args.human_general)
    if args.human_genre:
        hb_text, hb_files = read_corpus_dir(args.human_genre)
    else:
        hb_text, hb_files = "", 0
        logger.info("  题材层（B）未启用：未提供 --human-genre，仅输出通用层结果")

    # ── 创建输出目录 ──
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 分词 ──
    logger.info("── 分词（jieba）──")
    ai_tokens = tokenize_chinese(ai_text)
    ha_tokens = tokenize_chinese(ha_text)
    hb_tokens = tokenize_chinese(hb_text) if hb_text else []
    ai_sents = len(split_sentences(ai_text))
    ha_sents = len(split_sentences(ha_text))
    hb_sents = len(split_sentences(hb_text)) if hb_text else 0
    logger.info(f"  AI       : {ai_files} 文件 / {len(ai_text)} 字 / {len(ai_tokens)} 词 / {ai_sents} 句")
    logger.info(f"  人类A通用: {ha_files} 文件 / {len(ha_text)} 字 / {len(ha_tokens)} 词 / {ha_sents} 句")
    logger.info(f"  人类B题材: {hb_files} 文件 / {len(hb_text)} 字 / {len(hb_tokens)} 词 / {hb_sents} 句")

    # ── 题材层加载校验：若指定了路径但句数=0，显式报错 ──
    if args.human_genre and hb_sents == 0:
        logger.error("=" * 60)
        logger.error(f"题材层 B 加载失败：路径 {args.human_genre} 句数为 0")
        logger.error(f"  目录文件数：{hb_files}，字符数：{len(hb_text)}")
        logger.error("  请检查：(1) 该目录是否有非空 .txt 文件 (2) 文件是否为有效中文")
        logger.error("  拒绝在 B=0 状态下继续（会导致 ρ_B 全部失真、标签全错）")
        logger.error("=" * 60)
        sys.exit(2)

    # ── 词级 n-gram 统计 ──
    logger.info("── 统计词级 n-gram ──")

    # unigram
    ai_uni = Counter(ai_tokens)
    hb_uni = Counter(hb_tokens)
    # unigram 人类A用 wordfreq，不用语料统计

    # bigram
    ai_bi = count_word_ngrams(ai_tokens, 2)
    ha_bi = count_word_ngrams(ha_tokens, 2)
    hb_bi = count_word_ngrams(hb_tokens, 2)

    # trigram
    ai_tri = count_word_ngrams(ai_tokens, 3)
    ha_tri = count_word_ngrams(ha_tokens, 3)
    hb_tri = count_word_ngrams(hb_tokens, 3)

    # ── 字符级 n-gram 统计 ──
    logger.info("── 统计字符级 n-gram ──")
    ai_char_total = sum(len(run) for run in extract_chinese_runs(ai_text))
    ha_char_total = sum(len(run) for run in extract_chinese_runs(ha_text))
    hb_char_total = sum(len(run) for run in extract_chinese_runs(hb_text))

    ai_char_ngrams = Counter()
    ha_char_ngrams = Counter()
    hb_char_ngrams = Counter()
    for n in (2, 3, 4):
        ai_char_ngrams += count_char_ngrams(ai_text, n)
        ha_char_ngrams += count_char_ngrams(ha_text, n)
        hb_char_ngrams += count_char_ngrams(hb_text, n)

    logger.info(f"  AI 字符n-gram 种类数：{len(ai_char_ngrams)}")
    logger.info(f"  人类通用(A) 字符n-gram 种类数：{len(ha_char_ngrams)}")
    logger.info(f"  人类题材(B) 字符n-gram 种类数：{len(hb_char_ngrams)}")

    # ── 构建结果表 ──
    logger.info("── 构建结果表 ──")
    T = args.ratio_threshold
    min_c = args.min_ai_count
    topk = args.topk
    b_enabled = bool(args.human_genre) and hb_sents > 0

    # unigram 表：人类A用 wordfreq
    uni_rows = build_table(
        ai_counter=ai_uni,
        human_a_fpm_func=wordfreq_fpm,
        human_b_counter=hb_uni,
        ai_total=len(ai_tokens),
        hb_total=len(hb_tokens),
        min_ai_count=min_c, threshold=T, topk=topk,
        is_unigram=True, b_enabled=b_enabled,
    )

    # bigram 表
    bi_rows = build_table_with_ha_counter(
        ai_counter=ai_bi, ha_counter=ha_bi, hb_counter=hb_bi,
        ai_total=max(len(ai_tokens) - 1, 1), ha_total=max(len(ha_tokens) - 1, 1), hb_total=max(len(hb_tokens) - 1, 1),
        min_ai_count=min_c, threshold=T, topk=topk, b_enabled=b_enabled,
    )

    # trigram 表
    tri_rows = build_table_with_ha_counter(
        ai_counter=ai_tri, ha_counter=ha_tri, hb_counter=hb_tri,
        ai_total=max(len(ai_tokens) - 2, 1), ha_total=max(len(ha_tokens) - 2, 1), hb_total=max(len(hb_tokens) - 2, 1),
        min_ai_count=min_c, threshold=T, topk=topk, b_enabled=b_enabled,
    )

    # 字符 n-gram 表
    char_rows = build_table_with_ha_counter(
        ai_counter=ai_char_ngrams, ha_counter=ha_char_ngrams, hb_counter=hb_char_ngrams,
        ai_total=ai_char_total, ha_total=ha_char_total, hb_total=hb_char_total,
        min_ai_count=min_c, threshold=T, topk=topk, b_enabled=b_enabled,
    )

    # ── 写出 CSV ──
    logger.info("── 写出 CSV ──")
    write_csv(uni_rows, str(out_dir / "slop_words.csv"))
    write_csv(bi_rows, str(out_dir / "slop_bigrams.csv"))
    write_csv(tri_rows, str(out_dir / "slop_trigrams.csv"))
    write_csv(char_rows, str(out_dir / "slop_char_ngrams.csv"))

    # ── 结构型检测 ──
    logger.info("── 结构型检测 ──")
    ai_struct = compute_structure_metrics(ai_text)
    ha_struct = compute_structure_metrics(ha_text)
    if hb_text:
        hb_struct = compute_structure_metrics(hb_text)
    else:
        hb_struct = {k: 0.0 for k in ai_struct}
    write_structure_report(ai_struct, ha_struct, hb_struct, str(out_dir / "structure_report.txt"))

    # ── 统计汇总 ──
    label_counts = Counter()
    for rows in [uni_rows, bi_rows, tri_rows, char_rows]:
        for r in rows:
            label_counts[r["标签"]] += 1

    logger.info("── 标签统计 ──")
    for label, cnt in label_counts.most_common():
        logger.info(f"  {label}：{cnt} 个")
    logger.info(f"  总计：{sum(label_counts.values())} 个候选模式")

    logger.info("")
    logger.info("⚠ 再次提醒：两份人类基线必须是 GPT 前（2022 年底之前）的文本！")
    logger.info("完成！结果已写入：" + str(out_dir))


if __name__ == "__main__":
    main()
