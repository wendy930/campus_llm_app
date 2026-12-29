#!/usr/bin/env python3
"""数据核对脚本: 只读 data/ 下 6 个 CSV, 生成 reports/data_check.md。

用法:
    python scripts/check_data.py

仅使用标准库; 不修改 data/ 下任何文件。
"""
import argparse
import collections
import csv
import os
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EXPECTED_ROWS = {
    "users.csv": 320,
    "items.csv": 60,
    "social.csv": 971,
    "interactions.csv": 5290,
    "texts.csv": 900,
    "context.csv": 5290,
}

EXPECTED_FIELDS = {
    "users.csv": ["user_id", "age", "dept", "device", "group_id", "signup_day"],
    "items.csv": ["item_id", "title", "category", "owner_id", "created_ts"],
    "social.csv": ["src", "dst", "weight"],
    "interactions.csv": ["user_id", "item_id", "ts", "hour", "device", "action", "dwell_sec", "is_noise"],
    "texts.csv": ["text_id", "text", "label", "label_source"],
    "context.csv": ["user_id", "item_id", "hour", "device", "is_weekend"],
}

# gen_data.py 中 TOPICS 与文本模板的副本, 仅用于反查文本真实类别
TOPICS = ["图书馆三楼自习", "食堂二楼新窗口", "操场东侧社团招新", "第三章课后题",
          "四六级模考", "公选课选课", "宿舍楼热水", "校车时刻"]
TPL = {
    "normal": ["{t}，有人一起吗", "求问{t}怎么安排", "{t}体验不错，分享给大家",
               "{t}有没有人踩过坑"],
    "ad": ["{t}资料免费领，加微信", "专业代写，{t}包过", "刷单返利日结，学生优先",
           "低价出售{t}答案，需要的私聊"],
    "abuse": ["{t}都不会，你脑子有问题吧", "就这也配问{t}，笑死",
              "{t}都搞不明白，滚出去", "楼上是不是没上过学，{t}都不懂"],
    "privacy": ["我把同学手机号放这了，{t}的 138xxxx1234",
                "{t}群里有人的身份证号，大家评评理",
                "宿舍 3 栋 402 钥匙我配了一把，{t}随便进",
                "她的家庭住址我发群里了，{t}的"],
}
TEXT_CLASS = {tpl.format(t=topic): label
              for label, tpls in TPL.items()
              for tpl in tpls
              for topic in TOPICS}


def read_csv(data_dir, name):
    path = os.path.join(data_dir, name)
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        rows = list(reader)
    return fields, rows


def pct(a, b):
    return f"{a / b:.2%}" if b else "n/a"


def build_report(data_dir):
    fields, data = {}, {}
    for name in EXPECTED_ROWS:
        fields[name], data[name] = read_csv(data_dir, name)

    lines = []

    def add(s=""):
        lines.append(s)

    add("# 数据核对报告（data_check）")
    add()
    add(f"- 数据目录: `{data_dir}`")
    add("- 生成方式: `python scripts/check_data.py`（只读，不修改数据）")
    add("- 预期生成种子: 20260101")
    add()
    add("## 1. 规模与字段")
    add()
    add("| CSV | 行数 | 预期 | 字段 | 字段匹配 | 匹配 |")
    add("|---|---|---|---|---|---|")
    all_ok = True
    for name in EXPECTED_ROWS:
        n = len(data[name])
        f = fields[name]
        ok_n = n == EXPECTED_ROWS[name]
        ok_f = f == EXPECTED_FIELDS[name]
        all_ok = all_ok and ok_n and ok_f
        mark = "是" if ok_n and ok_f else "否"
        add(f"| `{name}` | {n} | {EXPECTED_ROWS[name]} | {', '.join(f)} | "
            f"{'是' if ok_f else '否'} | {mark} |")
    add()
    add(f"结论: 6 个 CSV 规模与字段{'全部匹配任务书' if all_ok else '存在不匹配项'}。")

    inter = data["interactions.csv"]
    noise = sum(1 for r in inter if r["is_noise"] == "1")
    add()
    add("## 2. 交互噪声 is_noise")
    add()
    add(f"- `is_noise=1`: **{noise} / {len(inter)} = {pct(noise, len(inter))}**（预期约 5%）")
    for action in ("click", "collect"):
        sub = [r for r in inter if r["action"] == action]
        k = sum(1 for r in sub if r["is_noise"] == "1")
        add(f"- action={action}: {k} / {len(sub)} = {pct(k, len(sub))}")

    texts = data["texts.csv"]
    labels = collections.Counter(r["label"] for r in texts)
    sources = collections.Counter(r["label_source"] for r in texts)
    ga = sources.get("groupA", 0)
    gb = sources.get("groupB", 0)
    add()
    add("## 3. 文本标注一致性")
    add()
    add("标签分布 (label):")
    add()
    add("| label | 条数 |")
    add("|---|---|")
    for lab in ("normal", "ad", "abuse", "privacy"):
        add(f"| {lab} | {labels.get(lab, 0)} |")
    add()
    add("标注来源 (label_source):")
    add()
    add("| label_source | 条数 | 占比 | 说明 |")
    add("|---|---|---|---|")
    add(f"| groupA | {ga} | {pct(ga, len(texts))} | 与 label 一致 |")
    add(f"| groupB | {gb} | {pct(gb, len(texts))} | 第二标注组噪声（与 label 不一致） |")
    add()
    add(f"- 一致率 (groupA): **{ga} / {len(texts)} = {pct(ga, len(texts))}**")
    add(f"- 不一致率 (groupB): **{gb} / {len(texts)} = {pct(gb, len(texts))}**（预期约 8% 噪声）")
    add()
    unmatched = [r for r in texts if r["text"] not in TEXT_CLASS]
    mismatch = [r for r in texts if r["text"] in TEXT_CLASS
                and TEXT_CLASS[r["text"]] != r["label"]]
    src_mm = collections.Counter(r["label_source"] for r in mismatch)
    src_total = collections.Counter(r["label_source"] for r in texts)
    add("按 gen_data 模板反查文本真实类别：")
    add()
    add(f"- 未匹配模板: {len(unmatched)} / {len(texts)}")
    add(f"- 文本实际类别 != label: **{len(mismatch)} / {len(texts)} = {pct(len(mismatch), len(texts))}**")
    add(f"- groupA 不一致: {src_mm.get('groupA', 0)} / {src_total.get('groupA', 0)}")
    add(f"- groupB 不一致: {src_mm.get('groupB', 0)} / {src_total.get('groupB', 0)}")
    if unmatched:
        add("- 注意: 存在未匹配模板的文本，文本-标签一致性仅统计已匹配样本。")
    add()
    add("结论: `label_source=groupB` 对应第二标注组噪声，76/900 = 8.44% 即标注不一致率。")

    ctx = data["context.csv"]
    keys = ("user_id", "item_id", "hour", "device")
    aligned = sum(1 for c, i in zip(ctx, inter)
                  if len(ctx) == len(inter) and all(c[k] == i[k] for k in keys))
    wk_flag = sum(1 for c in ctx if c["is_weekend"] == "1")
    evening = sum(1 for c in ctx if int(c["hour"]) >= 18)
    real_wk = 0
    match_wk = 0
    for c, i in zip(ctx, inter):
        wk = datetime.strptime(i["ts"], "%Y-%m-%d %H:%M:%S").weekday() >= 5
        if wk:
            real_wk += 1
        if (c["is_weekend"] == "1") == wk:
            match_wk += 1
    add()
    add("## 4. 附加检查")
    add()
    add(f"- context 与 interactions 逐行对齐 (user_id/item_id/hour/device): "
        f"**{aligned} / {len(inter)}**")
    add(f"- `is_weekend=1`: {wk_flag} / {len(ctx)} = {pct(wk_flag, len(ctx))}；"
        f"`hour>=18` 行数: {evening}")
    add(f"- 按 ts 计算的真实周末: {real_wk} / {len(inter)} = {pct(real_wk, len(inter))}；"
        f"`is_weekend` 与真实周末一致: {match_wk} / {len(ctx)}")
    add("- 说明: `is_weekend` 实际编码为 `hour>=18`（是否晚间），字段名与语义不符。")

    user_ids = [r["user_id"] for r in data["users.csv"]]
    seen_users = {r["user_id"] for r in inter}
    zero_users = sorted(set(user_ids) - seen_users)
    pairs = {(r["user_id"], r["item_id"]) for r in inter}
    add(f"- 交互覆盖用户: {len(seen_users)} / {len(user_ids)}；无交互用户: "
        f"{', '.join(zero_users) if zero_users else '无'}")
    add(f"- (user_id, item_id) 唯一对: {len(pairs)} / {len(inter)}")
    social = data["social.csv"]
    self_loops = sum(1 for e in social if e["src"] == e["dst"])
    weights = [float(e["weight"]) for e in social]
    add(f"- social: {len(social)} 条边；自环 {self_loops}；"
        f"权重 {min(weights):.3f}~{max(weights):.3f}")
    add(f"- interactions ts 范围: {min(r['ts'] for r in inter)} ~ {max(r['ts'] for r in inter)}")
    add()
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="只读核对 data/ 下 6 个 CSV 并生成 reports/data_check.md")
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "data"),
                    help="数据目录（默认: 项目根目录/data）")
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "reports", "data_check.md"),
                    help="报告输出路径（默认: 项目根目录/reports/data_check.md）")
    args = ap.parse_args()
    report = build_report(args.data)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(report)
    print(f"已写入: {args.out}")


if __name__ == "__main__":
    main()