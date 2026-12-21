"""
连通性评价（关键证据）：加载四组最佳权重，在测试集上计算：
  - mIoU / Dice   ：区域重叠指标（实验一学的，看不出连通性）
  - clDice        ：连通性指标（Shit 2021，看骨架重合，越高越连通）
  - 断裂数         ：预测掩膜的连通域数量（越接近真值越好）
  - 连通域差距     ：预测连通域数 - 真值连通域数（>0 表示预测断裂更多）

用法：
    .venv\Scripts\python.exe crack_seg\scripts\evaluate_connectivity.py
说明：为了在 CPU 上快速完成，用 128 尺寸、全部测试图（237 张）。
"""
import os
import sys
import json
import numpy as np
import torch
from PIL import Image
from skimage.morphology import skeletonize, dilation, disk
from skimage.measure import label as cc_label

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import load_config
from models.factory import build_model
from data.dataset import CrackDataset

torch.set_num_threads(4)

CFG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "configs", "config.yaml")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
EXPS = ["baseline", "bridge", "sass", "sass_bridge", "sass_v2", "sass_bridge_v2", "sass_v3", "sass_v4", "sass_v4b"]
EVAL_SIZE = 128   # 连通性评价统一尺寸，快


def cl_dice(pred_mask, gt_mask, pred_skel, gt_skel):
    """
    标准 clDice（Shit et al. 2021）：
      TPC = |S(P) ∩ G| / |S(P)|   预测骨架落在真值区域内的比例
      TPR = |S(G) ∩ P| / |S(G)|   真值骨架落在预测区域内的比例
      clDice = 2·TPC·TPR / (TPC+TPR)
    取值范围 0~1，越高表示拓扑连通性越好。
    """
    eps = 1e-6
    p, g = pred_mask.astype(bool), gt_mask.astype(bool)
    sp, sg = pred_skel.astype(bool), gt_skel.astype(bool)
    tpc = np.logical_and(sp, g).sum() / (sp.sum() + eps)
    tpr = np.logical_and(sg, p).sum() / (sg.sum() + eps)
    return 2.0 * tpc * tpr / (tpc + tpr + eps) if (tpc + tpr) > 0 else 0.0


def n_components(mask):
    """连通域数量（8 邻域）。"""
    lab = cc_label(mask, connectivity=2)
    return int(lab.max())


def main():
    cfg = load_config(CFG_PATH)
    cfg.data.img_size = EVAL_SIZE
    # 用测试集（索引文件 test.txt）
    ds = CrackDataset(cfg.data.val_list, img_size=EVAL_SIZE, augment=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    print(f"[信息] 评价样本: {len(ds)} 张 | 尺寸 {EVAL_SIZE}")

    # 预算每图的真值骨架与连通域（四组共用，避免重复计算）
    gt_cache = []
    for img, lab, path in loader:
        m = lab[0, 0].numpy() > 0.5
        sk = skeletonize(m)
        gt_cache.append(dict(mask=m, skel=sk, cc=n_components(m)))

    results = {}
    for exp in EXPS:
        ckpt = os.path.join(OUT, f"{exp}_best.pth")
        if not os.path.exists(ckpt):
            print(f"[跳过] {exp}: 无权重 {ckpt}")
            continue
        # 每组按自己的架构构建模型（从 summary.json 读真实 arch，避免架构不匹配）
        summ_path = os.path.join(OUT, f"{exp}_summary.json")
        with open(summ_path, "r", encoding="utf-8") as f:
            summ = json.load(f)
        c = load_config(CFG_PATH)
        c.data.img_size = EVAL_SIZE
        c.model.arch = summ["arch"]
        c.model.base_channels = summ["base_channels"]
        model = build_model(c).to("cpu")
        sd = torch.load(ckpt, map_location="cpu")
        # 兼容旧版权重：v1 没有 res_scale 参数，补 1.0（等价旧行为：纯残差）
        for k in model.state_dict():
            if k not in sd and k.endswith("res_scale"):
                sd[k] = torch.tensor(1.0)
        model.load_state_dict(sd, strict=True)
        model.eval()

        TP = FP = FN = 0
        cldices, cc_gap = [], []
        with torch.no_grad():
            for idx, (img, lab, path) in enumerate(loader):
                logits = model(img)
                pred = (torch.sigmoid(logits) > 0.5)[0, 0].numpy()
                gt = gt_cache[idx]["mask"]
                tp = np.logical_and(pred, gt).sum()
                fp = np.logical_and(pred, ~gt).sum()
                fn = np.logical_and(~pred, gt).sum()
                TP += tp; FP += fp; FN += fn

                psk = skeletonize(pred)
                cldices.append(cl_dice(pred, gt, psk, gt_cache[idx]["skel"]))
                cc_gap.append(n_components(pred) - gt_cache[idx]["cc"])

        iou = TP / (TP + FP + FN) if (TP + FP + FN) else 0.0
        dice = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) else 0.0
        results[exp] = dict(
            miou=float(iou),
            dice=float(dice),
            cldice=float(np.mean(cldices)),
            cc_gap=float(np.mean(cc_gap)),
            n=len(ds),
        )
        print(f"[完成] {exp:<12} mIoU={iou:.4f} Dice={dice:.4f} "
              f"clDice={np.mean(cldices):.4f} 断裂差={np.mean(cc_gap):+.2f}")

    outp = os.path.join(OUT, "connectivity_results.json")
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[存档] {outp}")


if __name__ == "__main__":
    main()
