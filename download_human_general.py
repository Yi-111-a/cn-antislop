#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
中文 AI 味（slop）—— 下载通用层人类基线语料。

模式：
    novel    仅下载真人网文小说（与小说模式 AI 语料对齐，默认）
    general  追加论坛/新闻（仅在 AI 侧也有对应非小说文体时启用）

数据源（全部为 GPT 前 / 2022 年底之前的真人中文文本）：
- HuggingFace `az237234926/chinese-novel-dataset`（取 input 字段，去 AI 续写部分）
- HuggingFace `liwu/MNBVC` 论坛帖子（仅 general 模式）
- HuggingFace `CASIA-LM/ChineseWebText2.0` 新闻子集（仅 general 模式）

用法：
    python download_human_general.py --mode novel --max-rows-per-source 0

依赖：datasets huggingface_hub
"""

import argparse
import gzip
import json
import sys
from pathlib import Path

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    print("错误：未安装 huggingface_hub 库，请运行 pip install huggingface_hub", file=sys.stderr)
    sys.exit(1)

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None


# ── MNBVC 数据源配置 ──
# 每个条目指定一个 jsonl.gz 文件，从中提取文本
MNBVC_SOURCES = [
    {
        "name": "forum_thuhole",
        "desc": "清华树洞论坛",
        "repo": "liwu/MNBVC",
        "filepath": "forum/20230253/thuhole.20230253.3.论坛/thuhole_0.jsonl.gz",
    },
    {
        "name": "forum_pkuhole",
        "desc": "北大树洞论坛",
        "repo": "liwu/MNBVC",
        "filepath": "forum/20230253/pkuhole.20230253.2.论坛/pkuholefromlog.jsonl.gz",
    },
    {
        "name": "forum_liwu",
        "desc": "论坛语料",
        "repo": "liwu/MNBVC",
        "filepath": "forum/20230253/liwu.20230253.1.论坛/liwu_0.jsonl.gz",
    },
]


def extract_text_from_mnbvc_row(row):
    """从 MNBVC jsonl 行中提取纯文本。支持论坛和其他格式。"""
    # 论坛格式：主题 + 回复列表
    if "主题" in row:
        parts = [str(row["主题"])]
        replies = row.get("回复", [])
        if isinstance(replies, list):
            for r in replies:
                if isinstance(r, dict):
                    text = r.get("回复", "")
                    if text:
                        parts.append(str(text))
                elif isinstance(r, str):
                    parts.append(r)
        return "\n".join(parts)

    # 段落格式（新闻等）
    paragraphs = row.get("段落", [])
    if isinstance(paragraphs, list):
        parts = []
        for p in paragraphs:
            if isinstance(p, dict):
                content = p.get("内容", p.get("content", ""))
                if content:
                    parts.append(str(content))
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)

    # 通用：拼接所有字符串字段
    if "内容" in row:
        return str(row["内容"])
    if "text" in row:
        return str(row["text"])

    return ""


def download_mnbvc_source(source, max_rows, chars_per_file, out_dir):
    """下载并解析一个 MNBVC jsonl.gz 文件。"""
    name = source["name"]
    print(f"\n{'='*50}")
    print(f"下载：{source['desc']}")
    print(f"文件：{source['filepath']}")
    print(f"{'='*50}")

    try:
        local_path = hf_hub_download(
            repo_id=source["repo"],
            filename=source["filepath"],
            repo_type="dataset",
        )
        print(f"  已下载到缓存：{local_path}")
    except Exception as e:
        print(f"  下载失败：{e}")
        return 0, 0

    file_idx = 0
    buffer = []
    buffer_len = 0
    total_chars = 0
    row_count = 0

    try:
        with gzip.open(local_path, "rt", encoding="utf-8") as f:
            for line in f:
                if max_rows > 0 and row_count >= max_rows:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue

                text = extract_text_from_mnbvc_row(row).strip()
                if not text or len(text) < 50:
                    continue

                buffer.append(text)
                buffer_len += len(text)
                row_count += 1

                if row_count % 2000 == 0:
                    print(f"  已读取 {row_count} 条...")

                if buffer_len >= chars_per_file:
                    file_idx += 1
                    filepath = out_dir / f"{name}_{file_idx:04d}.txt"
                    filepath.write_text("\n\n".join(buffer), encoding="utf-8")
                    total_chars += buffer_len
                    buffer = []
                    buffer_len = 0
    except Exception as e:
        print(f"  解析错误：{e}")

    if buffer:
        file_idx += 1
        filepath = out_dir / f"{name}_{file_idx:04d}.txt"
        filepath.write_text("\n\n".join(buffer), encoding="utf-8")
        total_chars += buffer_len

    print(f"  完成：{row_count} 条 → {file_idx} 个文件，约 {total_chars:,} 字符")
    return file_idx, total_chars


def download_news(max_rows, chars_per_file, out_dir):
    """下载新闻数据（CASIA-LM/ChineseWebText2.0 的 news 子集）。"""
    if load_dataset is None:
        print("  跳过新闻数据源（未安装 datasets 库）")
        return 0, 0

    print(f"\n{'='*50}")
    print(f"下载：新闻文本（CASIA-LM/ChineseWebText2.0 → news）")
    print(f"{'='*50}")

    try:
        ds = load_dataset("CASIA-LM/ChineseWebText2.0", split="test", streaming=True)
    except Exception as e:
        print(f"  加载失败：{e}")
        return 0, 0

    file_idx = 0
    buffer = []
    buffer_len = 0
    total_chars = 0
    row_count = 0

    for row in ds:
        if max_rows > 0 and row_count >= max_rows:
            break
        domain = row.get("domain", {})
        label = domain.get("single_label", "") if isinstance(domain, dict) else ""
        if label != "news":
            continue
        text = str(row.get("text", "")).strip()
        if not text or len(text) < 100:
            continue

        buffer.append(text)
        buffer_len += len(text)
        row_count += 1

        if row_count % 1000 == 0:
            print(f"  已加载 {row_count} 条新闻...")

        if buffer_len >= chars_per_file:
            file_idx += 1
            filepath = out_dir / f"news_{file_idx:04d}.txt"
            filepath.write_text("\n\n".join(buffer), encoding="utf-8")
            total_chars += buffer_len
            buffer = []
            buffer_len = 0

    if buffer:
        file_idx += 1
        filepath = out_dir / f"news_{file_idx:04d}.txt"
        filepath.write_text("\n\n".join(buffer), encoding="utf-8")
        total_chars += buffer_len

    print(f"  完成：{row_count} 条 → {file_idx} 个文件，约 {total_chars:,} 字符")
    return file_idx, total_chars


def download_novels(max_rows, chars_per_file, out_dir):
    """下载现代网文数据（az237234926/chinese-novel-dataset）。"""
    if load_dataset is None:
        print("  跳过网文数据源（未安装 datasets 库）")
        return 0, 0

    print(f"\n{'='*50}")
    print(f"下载：现代网文（az237234926/chinese-novel-dataset）")
    print(f"{'='*50}")

    try:
        ds = load_dataset("az237234926/chinese-novel-dataset", split="train", streaming=True)
    except Exception as e:
        print(f"  加载失败：{e}")
        return 0, 0

    file_idx = 0
    buffer = []
    buffer_len = 0
    total_chars = 0
    row_count = 0

    for row in ds:
        if max_rows > 0 and row_count >= max_rows:
            break
        # 只取 input（原文），output 是 AI 续写，不能混入人类基线
        text = str(row.get("input", "")).strip()
        if len(text) < 50:
            continue

        buffer.append(text)
        buffer_len += len(text)
        row_count += 1

        if row_count % 2000 == 0:
            print(f"  已加载 {row_count} 条...")

        if buffer_len >= chars_per_file:
            file_idx += 1
            filepath = out_dir / f"webnovel_{file_idx:04d}.txt"
            filepath.write_text("\n\n".join(buffer), encoding="utf-8")
            total_chars += buffer_len
            buffer = []
            buffer_len = 0

    if buffer:
        file_idx += 1
        filepath = out_dir / f"webnovel_{file_idx:04d}.txt"
        filepath.write_text("\n\n".join(buffer), encoding="utf-8")
        total_chars += buffer_len

    print(f"  完成：{row_count} 条 → {file_idx} 个文件，约 {total_chars:,} 字符")
    return file_idx, total_chars


def main():
    all_source_names = [s["name"] for s in MNBVC_SOURCES] + ["news", "webnovel"]

    parser = argparse.ArgumentParser(description="下载通用层人类基线语料（现代多源）")
    parser.add_argument("--out", default="./corpus/human_general",
                        help="输出目录（默认 ./corpus/human_general）")
    parser.add_argument("--max-rows-per-source", type=int, default=10000,
                        help="每个数据源最多取多少条（默认 10000，设 0 取全部）")
    parser.add_argument("--chars-per-file", type=int, default=50000,
                        help="每个输出文件的目标字符数（默认 50000）")
    parser.add_argument("--sources", default=None,
                        help=f"只下载指定源，逗号分隔。可用：{','.join(all_source_names)}")
    parser.add_argument("--keep-old", action="store_true",
                        help="保留目录中已有的文件（默认会清空重下）")
    parser.add_argument("--skip-novels", action="store_true",
                        help="跳过网文小说数据源")
    parser.add_argument("--mode", choices=["novel", "general"], default="novel",
                        help="语料模式：novel = 仅下载小说（与小说模式 AI 语料对齐，默认）；"
                             "general = 同时下载论坛/新闻（仅在 AI 侧也有对应非小说文体时启用）")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.keep_old:
        old_files = list(out_dir.glob("*.txt"))
        if old_files:
            print(f"清理旧文件：{len(old_files)} 个")
            for f in old_files:
                f.unlink()

    selected_sources = None
    if args.sources:
        selected_sources = set(args.sources.split(","))

    print(f"输出目录：{out_dir}")
    print(f"模式：{args.mode}（novel = 仅小说；general = 含论坛/新闻）")
    print(f"每源最多 {args.max_rows_per_source} 条")

    total_files = 0
    total_chars = 0

    # 小说模式：跳过论坛/新闻（避免文体错位污染基线）
    if args.mode == "novel":
        print("[小说模式] 已禁用论坛/新闻源（避免与 AI 小说语料文体错位）")

    # MNBVC 论坛数据源：仅 general 模式启用
    if args.mode == "general":
        for source in MNBVC_SOURCES:
            if selected_sources and source["name"] not in selected_sources:
                continue
            files, chars = download_mnbvc_source(
                source, args.max_rows_per_source, args.chars_per_file, out_dir
            )
            total_files += files
            total_chars += chars

    # 新闻数据源：仅 general 模式启用
    if args.mode == "general" and (not selected_sources or "news" in selected_sources):
        files, chars = download_news(
            args.max_rows_per_source, args.chars_per_file, out_dir
        )
        total_files += files
        total_chars += chars

    # 小说数据源
    if not args.skip_novels:
        if not selected_sources or "webnovel" in selected_sources:
            files, chars = download_novels(
                args.max_rows_per_source, args.chars_per_file, out_dir
            )
            total_files += files
            total_chars += chars

    print(f"\n{'='*50}")
    print(f"全部完成！共 {total_files} 个文件，约 {total_chars:,} 字符")
    print(f"输出目录：{out_dir}")


if __name__ == "__main__":
    main()
