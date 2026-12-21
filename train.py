"""
训练入口。
用法：
    python train.py --config configs/config.yaml --exp-name baseline

每个实验用自己的 exp-name，权重和指标分开存到 outputs/，互不覆盖。
"""
import os
import sys
import csv
import json
import argparse
import time
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import load_config
from utils.seed import set_seed
from utils.metrics import MetricAccumulator
from data.dataset import build_dataloaders
from data.skeleton import generate_skeleton_labels, generate_junction_labels
from models.factory import build_model
from losses.losses import SegmentationLoss


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/config.yaml")
    ap.add_argument("--exp-name", type=str, default="exp",
                    help="实验名，用于区分不同消融实验的权重与指标文件")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    exp = args.exp_name
    set_seed(cfg.train.seed)
    # 限制线程数：CPU 上开满 22 线程反而因争抢变慢，4 线程通常最快最稳
    torch.set_num_threads(4)
    device = torch.device(cfg.train.device)
    print(f"[信息] 实验: {exp} | 设备: {device} | 架构: {cfg.model.arch} | "
          f"use_bridge: {getattr(cfg.loss, 'use_bridge', False)}")

    # 数据
    train_loader, val_loader = build_dataloaders(cfg)
    print(f"[信息] 训练样本: {len(train_loader.dataset)} | 验证样本: {len(val_loader.dataset)}")

    # 模型 / 损失 / 优化器
    model = build_model(cfg).to(device)
    criterion = SegmentationLoss(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                                  weight_decay=cfg.train.weight_decay)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[信息] 模型参数量: {n_params:,}")
    oracle_guidance = getattr(cfg.model, "oracle_guidance", False)
    junction_cluster = getattr(cfg.data, "junction_cluster", False)
    junction_soft = getattr(cfg.data, "junction_soft", False)
    if oracle_guidance:
        print("[信息] oracle 模式：使用真值分叉图作为浅层扫描引导")

    out_dir = cfg.output.dir
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, f"{exp}_best.pth")
    csv_path = os.path.join(out_dir, f"{exp}_history.csv")
    json_path = os.path.join(out_dir, f"{exp}_summary.json")

    best_iou = 0.0
    history = []
    csv_f = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_f)
    writer.writerow(["epoch", "loss", "miou", "dice"])

    diag_f, diag_writer = None, None
    if getattr(cfg.model, "diagnose", False):
        diag_path = os.path.join(out_dir, f"{exp}_diagnostics.csv")
        diag_f = open(diag_path, "w", newline="", encoding="utf-8")
        diag_writer = csv.writer(diag_f)
        diag_writer.writerow(["epoch", "gate_main", "gate_cross", "gate_junction",
                              "cos_main_cross", "cos_main_junction", "cos_cross_junction"])

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        running_loss = 0.0
        epoch_diag = []
        t0 = time.time()
        for images, labels, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.train.epochs}", leave=False):
            images, labels = images.to(device), labels.to(device)

            # 老师 TPCS / v4：需要时生成骨架、桥标签、分叉标签
            bridge = None
            skeleton = None
            junction = None
            need_topology = (getattr(cfg.loss, "use_bridge", False)
                             or getattr(cfg.loss, "use_aux_cldice", False)
                             or getattr(cfg.loss, "junction_weight", 0.0) > 0
                             or oracle_guidance)
            if need_topology:
                skeleton, bridge = generate_skeleton_labels(labels)
                skeleton, bridge = skeleton.to(device), bridge.to(device)
            if getattr(cfg.loss, "junction_weight", 0.0) > 0 or oracle_guidance:
                junction = generate_junction_labels(labels, skeleton=skeleton,
                                                    cluster=junction_cluster,
                                                    soft=junction_soft).to(device)

            guidance_override = junction if oracle_guidance else None
            logits = model(images, guidance_override=guidance_override)

            # 【v3/v4】随堂测验：读取浅层扫描块出口检查头；中层读分叉热力图
            aux = getattr(getattr(model, "shallow_processor", None), "aux_logits", None)
            junction_logits = getattr(model, "junction_logits", None)
            loss = criterion(logits, labels, bridge, skeleton=skeleton,
                             aux_logits=aux, junction=junction,
                             junction_logits=junction_logits)

            if diag_writer is not None:
                sp = getattr(model, "shallow_processor", None)
                gw = getattr(sp, "gate_weights", None)
                cos = getattr(sp, "branch_cos", None)
                vals = [None] * 6
                if gw is not None:
                    g = gw.detach().mean(dim=0).cpu().tolist()
                    vals[0] = g[0]
                    if len(g) > 1:
                        vals[1] = g[1]
                    if len(g) > 2:
                        vals[2] = g[2]
                if cos:
                    vals[3] = cos.get("main_cross")
                    vals[4] = cos.get("main_junction")
                    vals[5] = cos.get("cross_junction")
                epoch_diag.append(vals)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        avg_loss = running_loss / len(train_loader.dataset)

        if diag_writer is not None and epoch_diag:
            means = []
            for col in range(6):
                vs = [v[col] for v in epoch_diag if v[col] is not None]
                means.append(round(float(np.mean(vs)), 4) if vs else "")
            diag_writer.writerow([epoch] + means)
            diag_f.flush()

        # 验证
        if epoch % cfg.train.val_every == 0:
            miou, mdice = evaluate(model, val_loader, device, cfg)
            print(f"Epoch {epoch:03d} | loss {avg_loss:.4f} | mIoU {miou:.4f} | "
                  f"Dice {mdice:.4f} | {time.time()-t0:.1f}s")
            writer.writerow([epoch, f"{avg_loss:.6f}", f"{miou:.6f}", f"{mdice:.6f}"])
            csv_f.flush()
            history.append(dict(epoch=epoch, loss=avg_loss, miou=miou, dice=mdice))
            if miou > best_iou:
                best_iou = miou
                if cfg.train.save_best:
                    torch.save(model.state_dict(), ckpt_path)
                    print(f"  -> 已保存最佳模型 (mIoU={miou:.4f})")
        else:
            print(f"Epoch {epoch:03d} | loss {avg_loss:.4f} | {time.time()-t0:.1f}s")
            writer.writerow([epoch, f"{avg_loss:.6f}", "", ""])
            csv_f.flush()

    csv_f.close()
    if diag_f is not None:
        diag_f.close()
    final = history[-1] if history else dict(loss=0, miou=0, dice=0)
    summary = dict(
        exp_name=exp,
        arch=cfg.model.arch,
        use_bridge=getattr(cfg.loss, "use_bridge", False),
        oracle_guidance=oracle_guidance,
        junction_cluster=junction_cluster,
        junction_soft=junction_soft,
        junction_guidance_weight=getattr(cfg.model, "junction_guidance_weight", 0.6),
        num_branches=getattr(cfg.model, "num_branches", 3),
        img_size=cfg.data.img_size,
        epochs=cfg.train.epochs,
        batch_size=cfg.train.batch_size,
        base_channels=cfg.model.base_channels,
        n_params=n_params,
        best_miou=best_iou,
        final_loss=final.get("loss", 0),
        final_miou=final.get("miou", 0),
        final_dice=final.get("dice", 0),
        history=history,
    )
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[完成] {exp} 最佳 mIoU: {best_iou:.4f} | 最终 Dice: {final.get('dice', 0):.4f}")
    print(f"[存档] 指标: {csv_path} / {json_path} | 权重: {ckpt_path if cfg.train.save_best else '未保存'}")


def evaluate(model, loader, device, cfg):
    model.eval()
    acc = MetricAccumulator()
    with torch.no_grad():
        for images, labels, _ in loader:
            images = images.to(device)
            logits = model(images)
            preds = (torch.sigmoid(logits) > 0.5).float().cpu().numpy()
            labs = labels.numpy()
            for i in range(preds.shape[0]):
                acc.update(labs[i, 0], preds[i, 0])
    r = acc.result()
    return r["iou"], r["dice"]


if __name__ == "__main__":
    main()
