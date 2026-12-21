"""
消融实验汇总：读取 outputs/ 下各实验的 *_summary.json，生成对比表 + 训练曲线图。
用法：
    .venv\Scripts\python.exe crack_seg\scripts\summarize.py
"""
import os
import sys
import json
import glob
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")

# 只保留正式的四组消融实验，排除临时测速等
KEEP = ["baseline", "bridge", "sass", "sass_bridge"]

# 图表标签用英文，避免 matplotlib 默认字体缺中文导致乱码方块
LABELS = {
    "baseline": "Baseline (U-Net)",
    "bridge": "+ Bridge loss (TPCS)",
    "sass": "+ SASS",
    "sass_bridge": "+ SASS + Bridge",
}
# 报告用中文对照表
LABELS_CN = {
    "baseline": "基线 (U-Net)",
    "bridge": "+ 桥损失 (TPCS)",
    "sass": "+ 结构感知扫描 (SASS)",
    "sass_bridge": "+ SASS + 桥损失",
}


def load_summaries():
    data = {}
    for p in glob.glob(os.path.join(OUT, "*_summary.json")):
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        if d["exp_name"] in KEEP:
            data[d["exp_name"]] = d
    return data


def print_table(data):
    order = KEEP
    rows = [k for k in order if k in data]
    print("\n" + "=" * 78)
    print(f"{'实验':<28}{'arch':<20}{'桥':<6}{'mIoU':<9}{'Dice':<9}{'参数量':<10}")
    print("-" * 78)
    for k in rows:
        d = data[k]
        print(f"{LABELS_CN.get(k, k):<28}{d['arch']:<20}"
              f"{('是' if d['use_bridge'] else '否'):<6}"
              f"{d['best_miou']:<9.4f}{d['final_dice']:<9.4f}{d['n_params']:<10,}")
    print("=" * 78 + "\n")


def plot_curves(data):
    """画所有实验的 mIoU 训练曲线，叠加在一张图上。"""
    plt.figure(figsize=(9, 5))
    for name, d in data.items():
        hist = d.get("history", [])
        if not hist:
            continue
        xs = [h["epoch"] for h in hist]
        ys = [h["miou"] for h in hist]
        plt.plot(xs, ys, marker="o", markersize=3, label=LABELS.get(name, name))
    plt.xlabel("Epoch")
    plt.ylabel("mIoU")
    plt.title("Ablation study: validation mIoU")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUT, "ablation_miou_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[图] 训练曲线: {path}")


def plot_bar(data):
    """画最佳 mIoU 柱状对比图。"""
    order = KEEP
    names = [k for k in order if k in data]
    vals = [data[k]["best_miou"] for k in names]
    labels = [LABELS.get(k, k) for k in names]
    # 中国习惯：相对基线提升用红色，下降用绿色
    base = vals[0] if vals else 0
    colors = ["#888780"] + [("#C0392B" if v >= base else "#2E8B57") for v in vals[1:]]
    plt.figure(figsize=(9, 5))
    bars = plt.bar(labels, vals, color=colors)
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.4f}",
                 ha="center", va="bottom", fontsize=10)
    plt.ylabel("Best mIoU")
    plt.title("Ablation study: best mIoU comparison")
    plt.ylim(0, max(vals) * 1.25 if vals else 1)
    plt.xticks(rotation=15, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUT, "ablation_best_miou_bar.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[图] 柱状对比: {path}")


def write_csv(data):
    order = KEEP
    names = [k for k in order if k in data]
    path = os.path.join(OUT, "ablation_table.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["实验", "架构", "桥损失", "最佳mIoU", "最终Dice", "参数量"])
        for k in names:
            d = data[k]
            w.writerow([LABELS_CN.get(k, k), d["arch"], "是" if d["use_bridge"] else "否",
                        f"{d['best_miou']:.4f}", f"{d['final_dice']:.4f}", d["n_params"]])
    print(f"[表] 消融表: {path}")


if __name__ == "__main__":
    data = load_summaries()
    if not data:
        print("未找到任何 *_summary.json，请先跑实验。")
        sys.exit(1)
    print_table(data)
    write_csv(data)
    plot_curves(data)
    plot_bar(data)
    print("\n完成。所有结果在 outputs/ 下。")
