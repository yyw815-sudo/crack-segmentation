"""
推理 / 可视化入口。
用法:
    python predict.py --config configs/config.yaml --image E:/code/实训/DeepCrack/test_img/xxx.jpg
不传 --image 时，自动取验证集前 N 张批量出图。
"""
import os
import sys
import argparse
import numpy as np
import torch
from PIL import Image
import torchvision.transforms.functional as TF

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import load_config
from models.factory import build_model
from data.dataset import CrackDataset


def load_model(cfg, device):
    model = build_model(cfg).to(device)
    ckpt = os.path.join(cfg.output.dir, "best_model.pth")
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"[信息] 已加载权重: {ckpt}")
    else:
        print("[警告] 未找到 best_model.pth，使用随机初始化（先训练再推理）")
    model.eval()
    return model


def predict_one(model, image_path, cfg, device):
    img = Image.open(image_path).convert("RGB")
    orig_size = img.size
    x = TF.resize(img, (cfg.data.img_size, cfg.data.img_size),
                  interpolation=TF.InterpolationMode.BILINEAR)
    x = TF.to_tensor(x).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        pred = torch.sigmoid(logits)[0, 0].cpu().numpy()
    # 还原到原尺寸
    mask = Image.fromarray((pred * 255).astype(np.uint8)).resize(orig_size)
    return np.array(mask)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/config.yaml")
    ap.add_argument("--image", type=str, default=None)
    ap.add_argument("--num", type=int, default=5, help="无 --image 时出图的张数")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device(cfg.train.device)
    model = load_model(cfg, device)

    vis_dir = os.path.join(cfg.output.dir, "visualization")
    os.makedirs(vis_dir, exist_ok=True)

    if args.image:
        paths = [args.image]
    else:
        ds = CrackDataset(cfg.data.val_list, cfg.data.img_size, augment=False)
        paths = [s[0] for s in ds.samples[:args.num]]

    for p in paths:
        mask = predict_one(model, p, cfg, device)
        name = os.path.splitext(os.path.basename(p))[0]
        out = os.path.join(vis_dir, f"{name}_pred.png")
        Image.fromarray(mask).save(out)
        print(f"[输出] {out}")


if __name__ == "__main__":
    main()
