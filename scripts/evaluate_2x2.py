"""
2×2 消融统一评价：在测试集上算 mIoU / Dice / Precision / Recall / clDice /
断裂差 / 连通分量数量。评价流程与历史 evaluate_ablation.py 完全一致
（同一测试集 test.txt、尺寸 128、阈值 0.5、无后处理、标准 clDice），
仅在其基础上新增 Precision / Recall / 连通分量数，且结果写入独立文件
outputs/2x2/results_2x2.json，不触碰历史 ablation_connectivity.json。

用法：
  .venv/Scripts/python.exe crack_seg/scripts/evaluate_2x2.py --exps D_on_on A_off_off B_on_off C_off_on
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
from skimage.morphology import skeletonize
from skimage.measure import label as cc_label

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import load_config
from models.factory import build_model
from data.dataset import CrackDataset

torch.set_num_threads(4)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "2x2")
CFG_DIR = os.path.join(ROOT, "configs", "2x2")
CFG_BASE = os.path.join(ROOT, "configs", "config.yaml")
EVAL_SIZE = 128
RESULT_JSON = os.path.join(OUT, "results_2x2.json")


def cl_dice(pred_mask, gt_mask, pred_skel, gt_skel):
    eps = 1e-6
    p, g = pred_mask.astype(bool), gt_mask.astype(bool)
    sp, sg = pred_skel.astype(bool), gt_skel.astype(bool)
    tpc = np.logical_and(sp, g).sum() / (sp.sum() + eps)
    tpr = np.logical_and(sg, p).sum() / (sg.sum() + eps)
    return 2.0 * tpc * tpr / (tpc + tpr + eps) if (tpc + tpr) > 0 else 0.0


def n_components(mask):
    return int(cc_label(mask, connectivity=2).max())


def load_result():
    if os.path.exists(RESULT_JSON):
        with open(RESULT_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True)
    ap.add_argument("--size", type=int, default=EVAL_SIZE)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    base = load_config(CFG_BASE)
    base.data.img_size = args.size
    ds = CrackDataset(base.data.val_list, img_size=args.size, augment=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    print(f"[信息] 评价样本 {len(ds)} 张 | 尺寸 {args.size}", flush=True)

    gt_cache = []
    for img, lab, path in loader:
        m = lab[0, 0].numpy() > 0.5
        gt_cache.append(dict(mask=m, skel=skeletonize(m), cc=n_components(m)))

    results = load_result()
    for exp in args.exps:
        ckpt = os.path.join(OUT, f"{exp}_best.pth")
        if not os.path.exists(ckpt):
            print(f"[跳过] {exp}: 无权重 {ckpt}", flush=True)
            continue
        cfg_path = os.path.join(CFG_DIR, f"{exp}.yaml")
        if not os.path.exists(cfg_path):
            cfg_path = CFG_BASE
        c = load_config(cfg_path)
        c.data.img_size = args.size
        model = build_model(c).to("cpu")
        sd = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(sd, strict=True)
        model.eval()

        TP = FP = FN = 0
        cldices = []
        pred_ccs, gt_ccs = [], []
        with torch.no_grad():
            for idx, (img, lab, path) in enumerate(loader):
                logits = model(img)
                pred = (torch.sigmoid(logits) > 0.5)[0, 0].numpy()
                gt = gt_cache[idx]["mask"]
                TP += np.logical_and(pred, gt).sum()
                FP += np.logical_and(pred, ~gt).sum()
                FN += np.logical_and(~pred, gt).sum()
                psk = skeletonize(pred)
                cldices.append(cl_dice(pred, gt, psk, gt_cache[idx]["skel"]))
                pred_ccs.append(n_components(pred))
                gt_ccs.append(gt_cache[idx]["cc"])

        miou = TP / (TP + FP + FN) if (TP + FP + FN) else 0.0
        dice = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) else 0.0
        precision = TP / (TP + FP) if (TP + FP) else 0.0
        recall = TP / (TP + FN) if (TP + FN) else 0.0
        pred_cc_m, gt_cc_m = float(np.mean(pred_ccs)), float(np.mean(gt_ccs))
        results[exp] = dict(
            miou=float(miou), dice=float(dice),
            precision=float(precision), recall=float(recall),
            cldice=float(np.mean(cldices)),
            cc_gap=pred_cc_m - gt_cc_m,
            pred_cc=pred_cc_m, gt_cc=gt_cc_m,
            n=len(ds),
        )
        print(f"[完成] {exp:<12} mIoU={miou:.4f} Dice={dice:.4f} P={precision:.4f} "
              f"R={recall:.4f} clDice={np.mean(cldices):.4f} "
              f"断裂差={pred_cc_m - gt_cc_m:+.2f} 预测CC={pred_cc_m:.2f} 真值CC={gt_cc_m:.2f}",
              flush=True)
        with open(RESULT_JSON, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[存档] {RESULT_JSON}", flush=True)


if __name__ == "__main__":
    main()
