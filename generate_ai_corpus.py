#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
中文 AI 味（slop）—— 用 OpenAI 兼容 API 生成 AI 语料。

从 config.json 读取 1 个或多个 API key，按 15 个小说题材 × 3 个 prompt × N 轮的
矩阵批量生成。多 key 自动并发；已存在文件自动跳过，断点可续。

用法：
    python generate_ai_corpus.py --rounds 45 --delay 0

依赖：openai
"""

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    from openai import OpenAI
except ImportError:
    print("错误：未安装 openai 库，请运行 pip install openai", file=sys.stderr)
    sys.exit(1)


# 通用小说生成提示词（多题材、多风格，保证多样性）
DEFAULT_PROMPTS = [
    # ── 玄幻 ──
    {
        "name": "玄幻",
        "system": "你是一个中文网络小说作家，擅长玄幻题材。请直接写小说正文，不要写标题、章节号或任何元信息。",
        "prompts": [
            "写一段主角在混沌空间中领悟天道法则、实力暴涨的场景，要有气势描写和内心独白，约800字。",
            "写一段两大势力的天才弟子在擂台上生死对决的场景，要有招式碰撞和观众反应，约800字。",
            "写一段主角获得上古神器、激活血脉觉醒的场景，约800字。",
        ],
    },
    # ── 奇幻 ──
    {
        "name": "奇幻",
        "system": "你是一个中文网络小说作家，擅长西式奇幻题材。请直接写小说正文，不要写标题、章节号或任何元信息。",
        "prompts": [
            "写一段冒险者团队进入古代龙穴遗迹的探险场景，要有环境描写和队员互动，约800字。",
            "写一段魔法师与黑暗法师的魔法对决，要有详细的法术描写，约800字。",
            "写一段冒险者在酒馆里接任务听传闻的场景，要有生动的NPC对话，约800字。",
        ],
    },
    # ── 武侠 ──
    {
        "name": "武侠",
        "system": "你是一个中文网络小说作家，擅长武侠题材。请直接写小说正文，不要写标题、章节号或任何元信息。",
        "prompts": [
            "写一段大侠在客栈中遭遇暗杀、以酒杯接暗器的场景，要有武功细节和江湖氛围，约800字。",
            "写一段武林大会上两派掌门比武论道的场景，要有招式交锋和围观群豪的反应，约800字。",
            "写一段少年拜入山门学艺、师父考验其心性的场景，约800字。",
        ],
    },
    # ── 仙侠 ──
    {
        "name": "仙侠",
        "system": "你是一个中文网络小说作家，擅长仙侠题材。请直接写小说正文，不要写标题、章节号或任何元信息。",
        "prompts": [
            "写一段修仙者突破境界的场景，要有内心独白和天地异象描写，约800字。",
            "写一段宗门弟子之间的比试切磋，要有招式描写和观战者的反应，约800字。",
            "写一段修仙者在秘境中探险发现上古遗府的场景，要有环境氛围和内心活动，约800字。",
        ],
    },
    # ── 都市 ──
    {
        "name": "都市",
        "system": "你是一个中文网络小说作家，擅长都市题材。请直接写小说正文，不要写标题、章节号或任何元信息。",
        "prompts": [
            "写一段都市白领在公司遭遇职场阴谋、决定反击的场景，要有对话和心理描写，约800字。",
            "写一段主角在商业谈判中逆转局面、震惊全场的场景，约800字。",
            "写一段主角回到小城参加同学聚会、面对过去和现在身份落差的场景，约800字。",
        ],
    },
    # ── 现实 ──
    {
        "name": "现实",
        "system": "你是一个中文网络小说作家，擅长现实题材。请直接写小说正文，不要写标题、章节号或任何元信息。",
        "prompts": [
            "写一段农村青年进城打工、在工地上辛苦劳作的场景，要有生活细节和人物情感，约800字。",
            "写一段中年人面临失业危机、夜里独自在阳台抽烟思考出路的场景，约800字。",
            "写一段小镇医生在暴雨夜出诊救人的场景，要有紧张感和人情冷暖，约800字。",
        ],
    },
    # ── 军事 ──
    {
        "name": "军事",
        "system": "你是一个中文网络小说作家，擅长军事题材。请直接写小说正文，不要写标题、章节号或任何元信息。",
        "prompts": [
            "写一段特种兵小队在丛林中执行渗透任务的场景，要有战术配合和紧张氛围，约800字。",
            "写一段狙击手在城市废墟中与敌方狙击手对决的场景，约800字。",
            "写一段指挥官在作战室里分析战局、下达关键命令的场景，约800字。",
        ],
    },
    # ── 历史 ──
    {
        "name": "历史",
        "system": "你是一个中文网络小说作家，擅长历史题材。请直接写小说正文，不要写标题、章节号或任何元信息。",
        "prompts": [
            "写一段朝堂之上大臣激烈争论的场景，要有不同立场的交锋和帝王的权衡，约800字。",
            "写一段谋士在密室中为主公分析天下大势、献上奇策的场景，约800字。",
            "写一段战场厮杀的惨烈场景，要有普通士兵的视角和战争的残酷，约800字。",
        ],
    },
    # ── 游戏 ──
    {
        "name": "游戏",
        "system": "你是一个中文网络小说作家，擅长游戏题材（网游/电竞/游戏世界）。请直接写小说正文，不要写标题、章节号或任何元信息。",
        "prompts": [
            "写一段主角在MMORPG中带队打世界BOSS的场景，要有技能释放和团队配合，约800字。",
            "写一段电竞选手在总决赛中逆风翻盘的场景，要有操作细节和解说台词，约800字。",
            "写一段玩家在游戏中发现隐藏副本入口的场景，约800字。",
        ],
    },
    # ── 体育 ──
    {
        "name": "体育",
        "system": "你是一个中文网络小说作家，擅长体育竞技题材。请直接写小说正文，不要写标题、章节号或任何元信息。",
        "prompts": [
            "写一段足球比赛最后时刻主角突破防线射门绝杀的场景，要有动作细节和观众反应，约800字。",
            "写一段拳击手在擂台上被打倒后又站起来逆转的场景，约800字。",
            "写一段短跑运动员在奥运决赛中冲刺的场景，要有身体感受和心理活动，约800字。",
        ],
    },
    # ── 科幻 ──
    {
        "name": "科幻",
        "system": "你是一个中文网络小说作家，擅长科幻题材。请直接写小说正文，不要写标题、章节号或任何元信息。",
        "prompts": [
            "写一段宇航员在陌生星球上执行探索任务的场景，要有科技感和未知的恐惧，约800字。",
            "写一段太空站上发生紧急事故、船员协作抢修的场景，约800字。",
            "写一段赛博朋克城市底层街头的生活场景，要有社会观察和科技元素，约800字。",
        ],
    },
    # ── 诸天无限 ──
    {
        "name": "诸天无限",
        "system": "你是一个中文网络小说作家，擅长诸天无限流题材（主角穿越不同世界执行任务）。请直接写小说正文，不要写标题、章节号或任何元信息。",
        "prompts": [
            "写一段主角刚穿越到一个末日丧尸世界、在废弃超市中搜寻物资的场景，约800字。",
            "写一段主角在诸天空间中选择下一个世界、与其他穿越者交流情报的场景，约800字。",
            "写一段主角在武侠世界中利用现代知识制造武器碾压反派的场景，约800字。",
        ],
    },
    # ── 悬疑灵异 ──
    {
        "name": "悬疑灵异",
        "system": "你是一个中文网络小说作家，擅长悬疑灵异题材。请直接写小说正文，不要写标题、章节号或任何元信息。",
        "prompts": [
            "写一段侦探在雨夜调查一栋闹鬼凶宅的场景，要有恐怖氛围和细节推理，约800字。",
            "写一段主角在地下古墓中遭遇诡异机关和不明生物的场景，约800字。",
            "写一段深夜出租车司机载到一个奇怪乘客、越开越不对劲的场景，约800字。",
        ],
    },
    # ── 轻小说 ──
    {
        "name": "轻小说",
        "system": "你是一个中文网络小说作家，擅长轻小说/二次元风格题材。请直接写小说正文，不要写标题、章节号或任何元信息。风格轻松幽默，有吐槽和日常感。",
        "prompts": [
            "写一段普通高中生发现同桌是异世界公主后鸡飞狗跳的日常场景，约800字。",
            "写一段主角在学园祭上被迫穿女装表演引发混乱的场景，要有吐槽和搞笑，约800字。",
            "写一段废柴主角意外获得系统后在学校里闹出笑话的场景，约800字。",
        ],
    },
    # ── 短篇 ──
    {
        "name": "短篇",
        "system": "你是一个中文网络小说作家，擅长短篇小说。请直接写小说正文，不要写标题、章节号或任何元信息。",
        "prompts": [
            "写一个完整的微型悬疑故事：一个人醒来发现自己在密室中，桌上有一封信，约800字。",
            "写一个温情短篇：老人在公园长椅上等一个永远不会来的人，约800字。",
            "写一个反转短篇：面试官和应聘者的对话，最后身份互换，约800字。",
        ],
    },
]


# ══════════════════════════════════════════════
#  非小说文体（论坛、新闻、知乎、采访、社交等）
#  当前【已停用】：在没有对应人类基线（论坛/新闻/知乎语料）配齐前，
#  把这些 AI 文体放进语料会与人类小说基线 A 错位，导致正常题材词
#  （计算机程序、受访者、居民、根据...）被误判为 slop。
#  仅在「通用文体模式」启用时打开，并需同时为 A 加入对应人类文体。
# ══════════════════════════════════════════════
DISABLED_NON_NOVEL_PROMPTS = [
    # ── 论坛帖子 ──
    {
        "name": "论坛帖子",
        "system": "你是一个中国网络论坛用户。请直接写帖子正文，不要写标题标签或任何元信息。语气自然口语化，像真实论坛用户。",
        "prompts": [
            "写一个求助帖：刚毕业的程序员吐槽第一份工作加班严重、leader不靠谱，请大家支招，约600字。",
            "写一个讨论帖：分享自己租房被坑的经历，提醒大家注意哪些租房陷阱，约600字。",
            "写一个经验分享帖：讲述自己从零开始自学考研上岸的全过程和心得，约800字。",
        ],
    },
    # ── 贴吧/水帖 ──
    {
        "name": "贴吧",
        "system": "你是一个百度贴吧用户。请直接写帖子正文，不要写标题标签或元信息。语气非常口语化、随意，可以有网络用语和表情。",
        "prompts": [
            "写一个帖子：吐槽今天打游戏遇到的奇葩队友，语气激动但搞笑，约400字。",
            "写一个帖子：分享自己养猫的日常，猫咪又把东西打翻了，配文字描述搞笑场面，约400字。",
            "写一个帖子：讨论最近追的一部热门电视剧，分析剧情走向和角色，约500字。",
        ],
    },
    # ── 知乎回答 ──
    {
        "name": "知乎回答",
        "system": "你是一个知乎用户，正在回答问题。请直接写回答正文，不要写问题本身或任何元信息。风格理性、有条理，偶尔带个人经历。",
        "prompts": [
            "回答「月薪一万在北京能过什么样的生活？」，结合个人经历详细分析各项开支，约800字。",
            "回答「为什么很多人读完大学反而更迷茫了？」，从社会期望和自我认知的角度分析，约800字。",
            "回答「有哪些看似正确实际上是错误的常识？」，列举3-4个例子并解释，约800字。",
        ],
    },
    # ── 新闻报道 ──
    {
        "name": "新闻报道",
        "system": "你是一个中文新闻记者。请直接写新闻正文，不要写标题或编者注。语言客观、简洁，符合新闻写作规范。",
        "prompts": [
            "写一篇关于某城市暴雨导致内涝、市民自救互助的新闻报道，约600字。",
            "写一篇关于某科技公司发布新产品引发行业热议的新闻报道，约600字。",
            "写一篇关于乡村教师坚守偏远山区学校二十年的人物特写报道，约800字。",
        ],
    },
    # ── 新闻评论 ──
    {
        "name": "新闻评论",
        "system": "你是一个时事评论员。请直接写评论正文，不要写标题或署名。观点鲜明，论据充分，逻辑清晰。",
        "prompts": [
            "写一篇关于年轻人「躺平」现象的评论文章，分析原因并提出看法，约800字。",
            "写一篇关于AI技术对就业市场影响的评论，既看到机遇也看到挑战，约800字。",
            "写一篇关于城市老旧小区改造的评论，讨论居民利益和城市发展的平衡，约800字。",
        ],
    },
    # ── 人物采访 ──
    {
        "name": "采访",
        "system": "你是一个记者，正在撰写采访稿。请直接写采访正文，用问答形式（记者：/受访者：），内容真实自然。",
        "prompts": [
            "写一篇对一位街头小吃摊主的采访，聊他从下岗工人到网红摊主的故事，约800字。",
            "写一篇对一位独立游戏开发者的采访，聊他做独立游戏的艰辛和坚持，约800字。",
            "写一篇对一位退休老教师的采访，聊他几十年教育生涯中印象最深的学生和事件，约800字。",
        ],
    },
    # ── 微博/社交媒体 ──
    {
        "name": "社交媒体",
        "system": "你是一个微博/社交媒体用户。请写多条独立的社交媒体动态（每条之间空一行），风格随意口语化，有情绪表达。不要写用户名或时间戳。",
        "prompts": [
            "写5条不同话题的微博动态：日常吐槽、美食分享、追星感想、天气抱怨、深夜emo，每条100-200字。",
            "写5条不同话题的微博动态：上班摸鱼、周末出游、电影观后感、朋友聚会、买到好物开箱，每条100-200字。",
            "写5条不同话题的微博动态：健身打卡、宠物日常、学习焦虑、节日感想、对某热搜事件的看法，每条100-200字。",
        ],
    },
    # ── 产品/影视评测 ──
    {
        "name": "评测",
        "system": "你是一个测评博主。请直接写评测正文，不要写标题或任何元信息。语气专业但通俗易懂。",
        "prompts": [
            "写一篇手机评测：某品牌新旗舰的外观、屏幕、拍照、性能、续航的全面体验，约800字。",
            "写一篇电影影评：一部最近上映的科幻大片，从剧情、特效、演技几个角度点评，约600字。",
            "写一篇游戏评测：一款新出的开放世界RPG，聊玩法、画面、剧情和优缺点，约800字。",
        ],
    },
    # ── 个人博客/随笔 ──
    {
        "name": "博客随笔",
        "system": "你是一个普通人在写个人博客。请直接写博文正文，不要写标题或日期。风格随性真实，有个人感悟。",
        "prompts": [
            "写一篇关于自己30岁生日的感悟，回顾过去十年的成长和遗憾，约800字。",
            "写一篇记录独自旅行的随笔，描写途中遇到的人和风景，约800字。",
            "写一篇关于辞职后gap year生活的博客，聊这段时间的迷茫和自我发现，约800字。",
        ],
    },
]


def load_config(config_path: str) -> dict:
    """从 config.json 读取 API 配置。支持 llmApiKeys 数组（多 key 并发）。"""
    p = Path(config_path)
    if not p.exists():
        print(f"错误：配置文件不存在：{config_path}", file=sys.stderr)
        sys.exit(1)
    with open(p, encoding="utf-8") as f:
        cfg = json.load(f)
    for key in ("baseUrl", "modelName"):
        if not cfg.get(key):
            print(f"错误：config.json 缺少必填字段 {key}", file=sys.stderr)
            sys.exit(1)
    # 整合 key 列表：优先 llmApiKeys（数组），兼容旧字段 llmApiKey（字符串）
    keys = []
    if isinstance(cfg.get("llmApiKeys"), list):
        keys.extend([k for k in cfg["llmApiKeys"] if k])
    if cfg.get("llmApiKey"):
        keys.append(cfg["llmApiKey"])
    # 去重保序
    seen = set()
    cfg["_keys"] = [k for k in keys if not (k in seen or seen.add(k))]
    if not cfg["_keys"]:
        print("错误：config.json 必须提供 llmApiKey 或 llmApiKeys", file=sys.stderr)
        sys.exit(1)
    return cfg


def generate_text(client: OpenAI, model: str, system_prompt: str, user_prompt: str,
                  max_retries: int = 3) -> str:
    """调用 API 生成一段文本，带重试。"""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=2000,
                temperature=0.9,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"  API 调用失败（第 {attempt + 1} 次）：{e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    return ""


def main():
    parser = argparse.ArgumentParser(description="用 API 生成 AI 语料")
    parser.add_argument("--config", default="config.json", help="API 配置文件路径（默认 config.json）")
    parser.add_argument("--out", default="./corpus/ai", help="输出目录（默认 ./corpus/ai）")
    parser.add_argument("--rounds", type=int, default=3,
                        help="每个提示词重复生成几次（默认 3，总文件数 = 题材数 × 提示词数 × rounds）")
    parser.add_argument("--genres", default=None,
                        help="只生成指定题材，逗号分隔（如 '仙侠修炼,都市悬疑'）。默认全部。")
    parser.add_argument("--delay", type=float, default=1.0, help="每次 API 调用间隔秒数（默认 1.0）")
    parser.add_argument("--custom-prompt-file", default=None,
                        help="自定义提示词文件（JSON），格式同 DEFAULT_PROMPTS")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    keys = cfg["_keys"]
    model = cfg["modelName"]
    # 每个 key 对应一个独立 OpenAI client
    clients = [OpenAI(api_key=k, base_url=cfg["baseUrl"]) for k in keys]
    print(f"加载了 {len(keys)} 个 API key，将以 {len(keys)} 路并发生成")

    # 加载提示词
    if args.custom_prompt_file:
        with open(args.custom_prompt_file, encoding="utf-8") as f:
            prompt_groups = json.load(f)
        print(f"使用自定义提示词文件：{args.custom_prompt_file}")
    else:
        prompt_groups = DEFAULT_PROMPTS

    # 过滤题材
    if args.genres:
        selected = set(args.genres.split(","))
        prompt_groups = [g for g in prompt_groups if g["name"] in selected]
        if not prompt_groups:
            print(f"错误：未找到匹配的题材。可用题材：{[g['name'] for g in DEFAULT_PROMPTS]}", file=sys.stderr)
            sys.exit(1)

    # ── 构建任务清单（提前过滤已存在文件，避免并发竞态）──
    tasks = []
    for group in prompt_groups:
        genre_name = group["name"]
        system_prompt = group["system"]
        for prompt_idx, user_prompt in enumerate(group["prompts"], 1):
            for round_idx in range(1, args.rounds + 1):
                filepath = out_dir / f"ai_{genre_name}_{prompt_idx:02d}_r{round_idx}.txt"
                if filepath.exists() and filepath.stat().st_size > 0:
                    continue
                tasks.append({
                    "filepath": filepath,
                    "genre": genre_name,
                    "system": system_prompt,
                    "user": user_prompt,
                    "prompt_idx": prompt_idx,
                    "round_idx": round_idx,
                })

    total_target = sum(len(g["prompts"]) for g in prompt_groups) * args.rounds
    skipped = total_target - len(tasks)
    print(f"模型：{model}")
    print(f"题材：{[g['name'] for g in prompt_groups]}")
    print(f"目标 {total_target} 段，已存在跳过 {skipped}，待生成 {len(tasks)}")
    print(f"输出目录：{out_dir}")
    print()

    if not tasks:
        print("所有文件均已存在，无需生成。")
        return

    # ── 并发执行 ──
    counter_lock = threading.Lock()
    counter = {"done": 0, "fail": 0, "chars": 0}
    n_workers = len(clients)

    def worker(task, worker_id):
        client = clients[worker_id % n_workers]
        text = generate_text(client, model, task["system"], task["user"])
        with counter_lock:
            idx = counter["done"] + counter["fail"] + 1
        if not text:
            with counter_lock:
                counter["fail"] += 1
            print(f"  [{idx}/{len(tasks)}] {task['genre']} p{task['prompt_idx']} r{task['round_idx']} [w{worker_id}] 失败")
            return
        task["filepath"].write_text(text, encoding="utf-8")
        with counter_lock:
            counter["done"] += 1
            counter["chars"] += len(text)
        print(f"  [{idx}/{len(tasks)}] {task['genre']} p{task['prompt_idx']} r{task['round_idx']} [w{worker_id}] OK ({len(text)}字)")
        if args.delay > 0:
            time.sleep(args.delay)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = []
        for i, task in enumerate(tasks):
            futures.append(pool.submit(worker, task, i % n_workers))
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as e:
                print(f"  worker 异常：{e}")

    print(f"\n完成！本轮新生成 {counter['done']} 个文件 / 失败 {counter['fail']} / 共 {counter['chars']:,} 字符")
    print(f"输出目录：{out_dir}")


if __name__ == "__main__":
    main()
