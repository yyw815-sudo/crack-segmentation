"""生成连通性对比图（clDice + 断裂差），并更新消融表加入 clDice 列。"""
import os, sys, json, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
EXPS = ["baseline", "bridge", "sass", "sass_bridge", "sass_v2", "sass_bridge_v2", "sass_v3", "sass_v4", "sass_v4b"]
CN = {"baseline": "Baseline", "bridge": "+Bridge", "sass": "v1+SASS",
      "sass_bridge": "v1+SASS+Bridge", "sass_v2": "v2+SASS", "sass_bridge_v2": "v2+SASS+Bridge",
      "sass_v3": "v3 Deep-Combine", "sass_v4": "v4 Topology-Guided", "sass_v4b": "v4b Fixed-Flow"}

res = json.load(open(os.path.join(OUT, "connectivity_results.json"), encoding="utf-8"))
names = [CN[e] for e in EXPS]
cld = [res[e]["cldice"] for e in EXPS]
gap = [res[e]["cc_gap"] for e in EXPS]

base = cld[0]
colors = ["#888780"] + [("#C0392B" if v >= base else "#2E8B57") for v in cld[1:]]

fig, ax = plt.subplots(figsize=(11, 5.5))
bars = ax.bar(names, cld, color=colors)
for b, v in zip(bars, cld):
    ax.text(b.get_x()+b.get_width()/2, v+0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=10)
# 标注 v2 超过桥损失基线
ax.axhline(y=0.8249, color="#185FA5", linestyle="--", linewidth=1, alpha=0.7)
ax.text(len(names)-0.5, 0.8255, "bridge 0.8249", color="#185FA5", fontsize=9, ha="right")
ax.set_ylabel("clDice (higher = more connected)")
ax.set_title("Connectivity comparison on test set (237 images) - v4b fixed information flow")
ax.set_ylim(min(cld)-0.03, max(cld)+0.035)
ax.grid(axis="y", alpha=0.3)
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
p = os.path.join(OUT, "ablation_cldice_bar.png")
plt.savefig(p, dpi=150)
plt.close()
print("[图] clDice 对比:", p)

# 更新消融表，加入 clDice 和断裂差两列
summ = {}
for e in EXPS:
    summ[e] = json.load(open(os.path.join(OUT, f"{e}_summary.json"), encoding="utf-8"))
table_p = os.path.join(OUT, "ablation_table.csv")
with open(table_p, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["实验", "架构", "桥损失", "最佳mIoU", "最终Dice", "clDice", "断裂差", "参数量"])
    lbl = {"baseline":"基线 (U-Net)", "bridge":"+ 桥损失 (TPCS)",
           "sass":"v1 + 结构感知扫描", "sass_bridge":"v1 + SASS + 桥损失",
           "sass_v2":"v2 修正 + 结构感知扫描", "sass_bridge_v2":"v2 修正 + SASS + 桥损失",
           "sass_v3":"v3 深结合 (拓扑引导门控+随堂测验+细分支加权+混合数据)",
           "sass_v4":"v4 拓扑引导三序列 (分叉监督+出口软clDice+混合数据)",
           "sass_v4b":"v4b 修正信息流 (扫描后特征重算中深层+混合数据)"}
    for e in EXPS:
        s, r = summ[e], res[e]
        w.writerow([lbl[e], s["arch"], "是" if s["use_bridge"] else "否",
                    f"{s['best_miou']:.4f}", f"{s['final_dice']:.4f}",
                    f"{r['cldice']:.4f}", f"{r['cc_gap']:+.2f}", s["n_params"]])
print("[表] 已更新:", table_p)
