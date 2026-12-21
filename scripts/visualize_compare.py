"""
生成推理对比图：同一批测试图上，原图 / 真值 / 四组预测并排显示，
便于红框标注断裂处的改善，作为报告最直观的拓扑证据。

用法：
    .venv\Scripts\python.exe crack_seg\scripts\visualize_compare.py
"""
import os
import sys
import json
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.config import load_config
from models.factory import build_model
from data.dataset import CrackDataset

torch.set_num_threads(4)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_PATH = os.path.join(ROOT, "configs", "config.yaml")
OUT = os.path.join(ROOT, "outputs")
EXPS = ["baseline", "bridge", "sass_v2", "sass_v3", "sass_v4", "sass_v4b"]


def main():
    cfg = load_config(CFG_PATH)
    cfg.data.img_size = 256
    ds = CrackDataset(cfg.data.val_list, img_size=256, augment=False)
    # 取前 3 张做对比
    n_show = 3
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    # 加载四组模型
    models = {}
    for exp in EXPS:
        ckpt = os.path.join(OUT, f"{exp}_best.pth")
        summ = json.load(open(os.path.join(OUT, f"{exp}_summary.json"), encoding="utf-8"))
        c = load_config(CFG_PATH)
        c.data.img_size = 256
        c.model.arch = summ["arch"]
        c.model.base_channels = summ["base_channels"]
        m = build_model(c).to("cpu")
        sd = torch.load(ckpt, map_location="cpu")
        for k in m.state_dict():
            if k not in sd and k.endswith("res_scale"):
                sd[k] = torch.tensor(1.0)
        m.load_state_dict(sd, strict=True)
        m.eval()
        models[exp] = m

    titles = ["Input", "Ground truth"] + EXPS
    fig, axes = plt.subplots(n_show, len(titles), figsize=(16, 3 * n_show))
    for row, (img, lab, path) in enumerate(loader):
        if row >= n_show:
            break
        # 原图
        arr = img[0].permute(1, 2, 0).numpy()
        axes[row, 0].imshow(arr)
        axes[row, 0].set_title(titles[0])
        # 真值
        gt = lab[0, 0].numpy()
        axes[row, 1].imshow(gt, cmap="gray")
        axes[row, 1].set_title(titles[1])
        # 四组预测
        with torch.no_grad():
            for col, exp in enumerate(EXPS, start=2):
                logits = models[exp](img)
                pred = (torch.sigmoid(logits) > 0.5)[0, 0].numpy()
                axes[row, col].imshow(pred, cmap="gray")
                axes[row, col].set_title(titles[col])
        for ax in axes[row]:
            ax.axis("off")

    plt.tight_layout()
    path = os.path.join(OUT, "prediction_compare.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[图] 推理对比: {path}")


if __name__ == "__main__":
    main()
