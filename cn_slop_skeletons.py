#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
中文 AI 味 —— 句式层指纹（L1 混合骨架 + L2 纯 POS 模板）

思路对照：
- L0 = 字面 n-gram（见 cn_slop_fingerprint.py，已实现）
- L1 = 混合骨架：保留 v/a/d 类实词作为锚点，将 nr/n/r 替换为占位符
- L2 = 纯 POS 模板：所有 token 替换为 POS 标签，复现 Shaib et al. (EMNLP 2024)

输出：
- slop_skeletons_L1_n{4,5}.csv  — 主结果
- slop_pos_templates_L2_n{4..8}.csv  — 对照参考
"""
import argparse
import csv
import logging
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import jieba
import jieba.posseg as pseg

jieba.setLogLevel(logging.WARNING)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── OpenCC（复用 cn_slop_fingerprint.py 的逻辑）──
_opencc_cfg = "none"
try:
    import opencc
    _converter = None
    for cfg in ("t2s", "tw2s"):
        try:
            _converter = opencc.OpenCC(cfg)
            _opencc_cfg = cfg
            break
        except Exception:
            continue
    def opencc_norm(t):
        return _converter.convert(t) if _converter else t
except ImportError:
    def opencc_norm(t):
        return t

VARIANT_FIX = {
    "什幺": "什么", "那幺": "那么", "怎幺": "怎么", "要幺": "要么",
    "这幺": "这么", "多幺": "多么", "为什幺": "为什么",
    "擡头": "抬头", "擡手": "抬手", "擡眼": "抬眼", "擡起": "抬起",
}
def fix_variants(t):
    for k, v in VARIANT_FIX.items():
        if k in t:
            t = t.replace(k, v)
    return t

# ── 正则 ──
RE_CHINESE = re.compile(r"[一-鿿]+")
RE_CN_CHAR = re.compile(r"[一-鿿]")
RE_SENT_SPLIT = re.compile(r"[。？！…]+|——")

# ── POS 标签策略 ──
# L1：保留作为"实词锚点"的 POS（slop 信号常常落在这些词上）
CONTENT_POS = {"v", "vd", "vn", "a", "ad", "an", "d"}

# L1 占位符替换映射（替换=匿名化）
REPLACE_L1 = {
    "nr": "<P>",  # 人名
    "n": "<N>", "nz": "<N>", "ns": "<N>", "nt": "<N>", "nl": "<N>",  # 名词类
    "r": "<R>",  # 代词
}

# L2 显示用 POS 标签（Shaib 风格）
POS_TAG_DISP = {
    "nr": "P", "n": "N", "nz": "N", "ns": "N", "nt": "N", "nl": "N",
    "r": "R",
    "v": "V", "vd": "V", "vn": "V",
    "a": "A", "ad": "A", "an": "A",
    "d": "D",
    "m": "M", "q": "Q", "c": "C", "u": "U", "p": "PREP",
    "t": "T", "f": "F", "s": "S",
}


# ============================================================
# 语料读取
# ============================================================

def read_dir(dirpath: str):
    p = Path(dirpath)
    if not p.exists():
        log.error(f"目录不存在：{dirpath}")
        sys.exit(1)
    # Windows 文件系统大小写不敏感，*.txt 已能匹配 .TXT，避免重复读
    files = sorted(p.glob("*.txt"))
    # 兜底：极少数 case-sensitive 文件系统
    extra = [f for f in p.glob("*.TXT") if f not in files]
    files += sorted(extra)
    if not files:
        log.error(f"目录为空：{dirpath}")
        sys.exit(1)
    parts = []
    for f in files:
        try:
            parts.append(f.read_text(encoding="utf-8"))
        except UnicodeDecodeError:
            try:
                parts.append(f.read_text(encoding="gbk", errors="ignore"))
            except Exception as e:
                log.warning(f"无法读取 {f}: {e}")
    raw = "".join(parts)
    norm = fix_variants(opencc_norm(raw))
    log.info(f"  读取 {dirpath}: {len(files)} 文件, {len(norm):,} 字")
    return norm, len(files)


def split_to_sentences(text: str):
    raw = RE_SENT_SPLIT.split(text)
    sents = []
    for s in raw:
        s = s.strip()
        if sum(1 for c in s if RE_CN_CHAR.match(c)) >= 5:
            sents.append(s)
    return sents


def pos_tokenize_sentences(sentences):
    """对每个句子做 POS 分词，返回 [(word, pos), ...] 列表。"""
    out = []
    for s in sentences:
        toks = []
        for tok in pseg.cut(s):
            w, p = tok.word, tok.flag
            if not w.strip():
                continue
            if p in ("w", "x") and not RE_CN_CHAR.search(w):
                # 标点 / 外文字符 / 数字单独成 token 时丢弃
                continue
            toks.append((w, p))
        if 4 <= len(toks) <= 80:
            out.append(toks)
    return out


# ============================================================
# 骨架抽象
# ============================================================

def to_skel_L1(toks):
    """L1：返回 [(display, is_anchor), ...]。is_anchor=True 表示是实词锚点。"""
    out = []
    for w, p in toks:
        if p in REPLACE_L1:
            out.append((REPLACE_L1[p], False))
        elif p in CONTENT_POS:
            out.append((w, True))
        else:
            out.append((w, False))
    return out


def to_skel_L2(toks):
    """L2：所有 token 替换为 POS 标签，未知 POS 标记为 X。"""
    return [POS_TAG_DISP.get(p, "X") for _, p in toks]


def extract_ngrams_L1(skel, n, min_anchors):
    for i in range(len(skel) - n + 1):
        window = skel[i:i + n]
        display = tuple(w for w, _ in window)
        ac = sum(1 for _, a in window if a)
        if ac >= min_anchors:
            yield display, ac


def extract_ngrams_L2(skel, n):
    for i in range(len(skel) - n + 1):
        yield tuple(skel[i:i + n])


# ============================================================
# ρ 计算
# ============================================================

def compute_rho(ai_c, ai_total, hu_c, hu_total, floor=0.5):
    fpm_ai = ai_c * 1_000_000 / ai_total if ai_total else 0
    fpm_hu = hu_c * 1_000_000 / hu_total if hu_total else 0
    rho = fpm_ai / (fpm_hu + floor)
    return rho, fpm_ai, fpm_hu


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="中文 AI 味 —— 句式骨架指纹（L1 + L2）")
    parser.add_argument("--ai", required=True)
    parser.add_argument("--human-general", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-l1", type=int, nargs="+", default=[4, 5])
    parser.add_argument("--n-l2", type=int, nargs="+", default=[4, 5, 6, 7, 8])
    parser.add_argument("--min-ai-count-l1", type=int, default=10)
    parser.add_argument("--min-ai-count-l2", type=int, default=20)
    parser.add_argument("--ratio-threshold", type=float, default=3.0)
    parser.add_argument("--min-anchors", type=int, default=2)
    parser.add_argument("--topk", type=int, default=300)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("中文 AI 味 句式骨架指纹（L1 混合 + L2 POS）")
    log.info("=" * 60)
    log.info(f"  OpenCC 配置: {_opencc_cfg}")
    log.info(f"  L1 长度: {args.n_l1} / 最少实词锚点: {args.min_anchors}")
    log.info(f"  L2 长度: {args.n_l2}")
    log.info(f"  阈值 ρ: {args.ratio_threshold} / topK: {args.topk}")
    log.info("")

    log.info("── 读取语料 ──")
    ai_text, ai_files = read_dir(args.ai)
    hu_text, hu_files = read_dir(args.human_general)

    log.info("── 分句 ──")
    ai_sents = split_to_sentences(ai_text)
    hu_sents = split_to_sentences(hu_text)
    log.info(f"  AI: {len(ai_sents):,} 句")
    log.info(f"  人类 A: {len(hu_sents):,} 句")

    log.info("── 分词+POS（最慢一步）──")
    ai_toks = pos_tokenize_sentences(ai_sents)
    hu_toks = pos_tokenize_sentences(hu_sents)
    log.info(f"  AI 有效句: {len(ai_toks):,}")
    log.info(f"  人类 A 有效句: {len(hu_toks):,}")

    # 同步保留 AI 句子文本（用于例句回采）。注意：split_to_sentences 已过滤太短句，
    # 但 pos_tokenize_sentences 又过滤了 token 数不达标的句子，因此需要重新对齐。
    log.info("  重新对齐 AI 句子文本与 token 列表...")
    ai_sent_texts = []
    for s in ai_sents:
        toks = []
        for tok in pseg.cut(s):
            w, p = tok.word, tok.flag
            if not w.strip():
                continue
            if p in ("w", "x") and not RE_CN_CHAR.search(w):
                continue
            toks.append((w, p))
        if 4 <= len(toks) <= 80:
            ai_sent_texts.append(s)
    assert len(ai_sent_texts) == len(ai_toks), "对齐失败"

    # ── L1 ──
    for n in args.n_l1:
        log.info(f"── L1 混合骨架 n={n} ──")
        ai_cnt = Counter()
        hu_cnt = Counter()
        anchor_record = {}

        for toks in ai_toks:
            skel = to_skel_L1(toks)
            for disp, ac in extract_ngrams_L1(skel, n, args.min_anchors):
                ai_cnt[disp] += 1
                if disp not in anchor_record:
                    anchor_record[disp] = ac

        for toks in hu_toks:
            skel = to_skel_L1(toks)
            for disp, _ac in extract_ngrams_L1(skel, n, args.min_anchors):
                hu_cnt[disp] += 1

        ai_total = sum(ai_cnt.values())
        hu_total = sum(hu_cnt.values())
        log.info(f"  AI 不同骨架: {len(ai_cnt):,} / 总实例: {ai_total:,}")
        log.info(f"  人类 不同骨架: {len(hu_cnt):,} / 总实例: {hu_total:,}")

        rows = []
        for disp, c in ai_cnt.items():
            if c < args.min_ai_count_l1:
                continue
            hu_c = hu_cnt.get(disp, 0)
            rho, fpm_ai, _ = compute_rho(c, ai_total, hu_c, hu_total)
            if rho < args.ratio_threshold:
                continue
            rows.append({
                "骨架": " ".join(disp),
                "ρ": round(rho, 2),
                "AI出现": c,
                "人类出现": hu_c,
                "实词锚点": anchor_record[disp],
                "AI每百万": round(fpm_ai, 2),
                "_tuple": disp,
            })
        rows.sort(key=lambda r: r["ρ"], reverse=True)
        rows = rows[:args.topk]

        # ── 例句回采 ──
        log.info(f"  回采例句中…")
        top_tuples = {r["_tuple"] for r in rows}
        examples = defaultdict(list)
        for sent_text, toks in zip(ai_sent_texts, ai_toks):
            if not top_tuples:
                break
            skel = to_skel_L1(toks)
            seen_in_sent = set()
            for disp, _ in extract_ngrams_L1(skel, n, args.min_anchors):
                if disp in top_tuples and disp not in seen_in_sent:
                    seen_in_sent.add(disp)
                    if len(examples[disp]) < 3 and sent_text not in examples[disp]:
                        examples[disp].append(sent_text)
                        if len(examples[disp]) >= 3:
                            top_tuples.discard(disp)

        for r in rows:
            ex = examples.get(r["_tuple"], [])
            r["例句1"] = ex[0] if len(ex) > 0 else ""
            r["例句2"] = ex[1] if len(ex) > 1 else ""
            r["例句3"] = ex[2] if len(ex) > 2 else ""
            del r["_tuple"]

        path = out_dir / f"slop_skeletons_L1_n{n}.csv"
        if rows:
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            log.info(f"  写出 {path} ({len(rows)} 行)")
        else:
            log.info(f"  L1 n={n} 无结果")

    # ── L2 ──
    for n in args.n_l2:
        log.info(f"── L2 POS 模板 n={n} ──")
        ai_cnt = Counter()
        hu_cnt = Counter()
        for toks in ai_toks:
            skel = to_skel_L2(toks)
            for ng in extract_ngrams_L2(skel, n):
                ai_cnt[ng] += 1
        for toks in hu_toks:
            skel = to_skel_L2(toks)
            for ng in extract_ngrams_L2(skel, n):
                hu_cnt[ng] += 1
        ai_total = sum(ai_cnt.values())
        hu_total = sum(hu_cnt.values())

        rows = []
        for ng, c in ai_cnt.items():
            if c < args.min_ai_count_l2:
                continue
            hu_c = hu_cnt.get(ng, 0)
            rho, fpm_ai, _ = compute_rho(c, ai_total, hu_c, hu_total)
            if rho < args.ratio_threshold:
                continue
            rows.append({
                "POS模板": " ".join(ng),
                "ρ": round(rho, 2),
                "AI出现": c,
                "人类出现": hu_c,
                "AI每百万": round(fpm_ai, 2),
            })
        rows.sort(key=lambda r: r["ρ"], reverse=True)
        rows = rows[:args.topk]
        path = out_dir / f"slop_pos_templates_L2_n{n}.csv"
        if rows:
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            log.info(f"  写出 {path} ({len(rows)} 行)")
        else:
            log.info(f"  L2 n={n} 无结果")

    log.info("")
    log.info(f"完成。输出目录：{out_dir}")


if __name__ == "__main__":
    main()
