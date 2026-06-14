#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
中文 AI 味（slop）—— 清洗真人小说，按题材+字数预算输出到人类基线目录。

- 自动检测编码（UTF-8 / UTF-16 BOM / GBK）
- 剥离章节标题、出版信息、网站水印、目录、作者署名块
- 按预设字数预算截取，避免单本独大压垮基线分布
- 按 ~5 万字一段切片，与下载脚本输出的 webnovel_*.txt 文件粒度一致

用法：
    1. 把你的真人小说 .txt 文件放进 ./novels/（或自定义 --src）
    2. 编辑下面的 PLAN 字典，把文件名映射到 (题材标签, 字数预算)
    3. python clean_and_merge_novels.py
"""
import argparse
import json
import re
import sys
from pathlib import Path

# ── 默认书目计划（用户应根据自己的语料修改）──
# 格式：文件名 → (题材标签, 字数预算/中文字符数)
# 题材标签建议用拼音以便与 AI 题材名对齐：
#   xianxia 仙侠 / xuanhuan 玄幻 / wuxia 武侠 / qihuan 奇幻 / doushi 都市
#   xianshi 现实 / junshi 军事 / lishi 历史 / youxi 游戏 / tiyu 体育
#   kehuan 科幻 / zhutian 诸天 / xuanyi 悬疑 / qingxiaoshuo 轻小说 / duanpian 短篇
DEFAULT_PLAN = {
    # "三体.txt":              ("kehuan",     150_000),
    # "活着.txt":              ("xianshi",    120_000),
    # "亮剑.txt":              ("junshi",     400_000),
    # "明朝那些事儿.txt":      ("lishi",    1_000_000),
}

# ── 噪音剥离正则 ──
RE_CHAPTER = re.compile(
    r"^\s*(?:正文\s*)?(?:第[\d一二三四五六七八九十百千零〇两]+[章节卷回部篇集][^\n]*|"
    r"Chapter\s+\d+[^\n]*|"
    r"[\(（]\d{1,4}[\)）]|"
    r"[—\-=]{3,}[^\n]*)\s*$",
    re.MULTILINE,
)
RE_WATERMARK = re.compile(
    r"^[^\n]*?(?:"
    r"https?://|www\.|\.com|\.cn|\.net|\.org|"
    r"小说下载|精校|手打|书友|书包网|顶点小说|起点中文|纵横中文|"
    r"TXT下载|TXT小说|小说天堂|看书网|更新最快|"
    r"本书首发|本章未完|未完待续|加入书签|推荐票|月票|打赏|"
    r"作者:?\s*\S+\s*【|【完结】|【精校|出版社[:：]|出版年[:：]|"
    r"副标题[:：]|编辑推荐|内容简介|作者简介|"
    r"ISBN|CIP|图书在版编目"
    r")[^\n]*$",
    re.MULTILINE,
)
RE_BLANK_LINES = re.compile(r"\n\s*\n+")
RE_TRIM = re.compile(r"^[ \t　]+|[ \t　]+$", re.MULTILINE)
RE_LONE_DIGITS = re.compile(r"^\s*\d{1,4}\s*$", re.MULTILINE)
RE_CHINESE = re.compile(r"[一-鿿]")

CHUNK_SIZE = 50_000  # 每个输出片段的目标中文字符数


def detect_and_read(path: Path) -> str:
    """自动检测编码并读取整文件。支持 UTF-8 / UTF-16 BOM / GBK。"""
    data = path.read_bytes()
    if data[:2] == b"\xff\xfe":
        return data.decode("utf-16-le", errors="ignore")
    if data[:2] == b"\xfe\xff":
        return data.decode("utf-16-be", errors="ignore")
    if data[:3] == b"\xef\xbb\xbf":
        return data.decode("utf-8-sig", errors="ignore")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    try:
        return data.decode("gbk", errors="ignore")
    except Exception:
        return data.decode("utf-8", errors="ignore")


def clean_text(text: str) -> str:
    """去除章节标题、网站水印、孤立数字、连续空行。"""
    text = RE_CHAPTER.sub("", text)
    text = RE_WATERMARK.sub("", text)
    text = RE_LONE_DIGITS.sub("", text)
    text = RE_TRIM.sub("", text)
    text = RE_BLANK_LINES.sub("\n\n", text)
    return text.strip()


def truncate_to_budget(text: str, budget_chars: int) -> str:
    """按中文字符数预算截取，至最近的段落边界切断。"""
    if budget_chars <= 0:
        return text
    cn_count = 0
    cut_pos = len(text)
    for i, ch in enumerate(text):
        if RE_CHINESE.match(ch):
            cn_count += 1
            if cn_count >= budget_chars:
                cut_pos = i
                break
    end = text.find("\n\n", cut_pos, cut_pos + 500)
    if end == -1:
        end = cut_pos
    return text[:end]


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE):
    """按中文字符数把文本切成 ~chunk_size 大小的片段，切点对齐到句末。"""
    chunks = []
    cur, cur_cn = [], 0
    for ch in text:
        cur.append(ch)
        if RE_CHINESE.match(ch):
            cur_cn += 1
        if cur_cn >= chunk_size and ch in "\n。！？":
            chunks.append("".join(cur))
            cur, cur_cn = [], 0
    if cur:
        chunks.append("".join(cur))
    return chunks


def load_plan(plan_path: Path | None) -> dict:
    """从 JSON 文件加载 PLAN，格式：{文件名: [题材标签, 字数预算]}。"""
    if plan_path is None:
        return DEFAULT_PLAN
    if not plan_path.exists():
        print(f"错误：plan 文件不存在：{plan_path}", file=sys.stderr)
        sys.exit(1)
    with open(plan_path, encoding="utf-8") as f:
        raw = json.load(f)
    return {k: tuple(v) for k, v in raw.items()}


def main():
    parser = argparse.ArgumentParser(description="清洗真人小说，输出到人类基线目录")
    parser.add_argument("--src", default="./novels", help="源目录（含 .txt 真人小说，默认 ./novels）")
    parser.add_argument("--dst", default="./corpus/human_general", help="输出目录（默认 ./corpus/human_general）")
    parser.add_argument("--plan", default=None, help="JSON 格式的书目计划文件（覆盖代码中的 DEFAULT_PLAN）")
    args = parser.parse_args()

    src_dir = Path(args.src)
    dst_dir = Path(args.dst)
    plan = load_plan(Path(args.plan) if args.plan else None)

    if not src_dir.exists():
        print(f"源目录不存在：{src_dir}", file=sys.stderr)
        sys.exit(1)
    if not plan:
        print("PLAN 为空：请编辑脚本里的 DEFAULT_PLAN，或通过 --plan 提供 JSON 文件。", file=sys.stderr)
        print("示例 JSON：", file=sys.stderr)
        print('  {"三体.txt": ["kehuan", 150000], "活着.txt": ["xianshi", 120000]}', file=sys.stderr)
        sys.exit(2)
    dst_dir.mkdir(parents=True, exist_ok=True)

    # 清理旧的 novel_ 前缀文件
    old = list(dst_dir.glob("novel_*.txt"))
    if old:
        print(f"清理旧的 novel_* 文件：{len(old)} 个")
        for f in old:
            f.unlink()

    print(f"{'文件':<40s} {'题材':<10s} {'原字数':>10s} {'保留字数':>10s} {'输出':<20s}")
    print("-" * 100)

    total_kept = 0
    for fname, (tag, budget) in plan.items():
        src = src_dir / fname
        if not src.exists():
            print(f"  ⚠ 缺失：{fname}")
            continue
        raw = detect_and_read(src)
        cleaned = clean_text(raw)
        orig_cn = sum(1 for ch in raw if RE_CHINESE.match(ch))
        kept = truncate_to_budget(cleaned, budget)
        kept_cn = sum(1 for ch in kept if RE_CHINESE.match(ch))

        chunks = chunk_text(kept)
        for i, chunk in enumerate(chunks, 1):
            out = dst_dir / f"novel_{tag}_{i:03d}.txt"
            out.write_text(chunk, encoding="utf-8")
        total_kept += kept_cn
        print(f"{fname:<40s} {tag:<10s} {orig_cn:>10,d} {kept_cn:>10,d} {len(chunks)} 片段")

    print("-" * 100)
    print(f"合计新增中文字数：{total_kept:,}")
    print(f"输出目录：{dst_dir}")


if __name__ == "__main__":
    main()
