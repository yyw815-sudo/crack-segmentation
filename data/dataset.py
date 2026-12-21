"""
裂缝分割数据集读取器。
直接读取实验二生成的 train.txt / test.txt（每行：图像绝对路径 标签绝对路径）。
"""
import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class CrackDataset(Dataset):
    def __init__(self, list_file, img_size=512, augment=False, max_samples=None):
        self.samples = []
        self.img_size = img_size
        self.augment = augment
        with open(list_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                img_path, lab_path = parts[0], parts[1]
                # 兼容标签文件不存在时跳过
                if os.path.exists(img_path) and os.path.exists(lab_path):
                    self.samples.append((img_path, lab_path))
        # 快速模式：只取前 N 个样本（做趋势性消融验证用）
        if max_samples is not None and max_samples > 0:
            self.samples = self.samples[:max_samples]
        if len(self.samples) == 0:
            raise RuntimeError(f"索引文件 {list_file} 中没有有效样本，请检查路径")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, lab_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        label = Image.open(lab_path).convert("L")

        # 同步缩放（图像用双线性，标签用最近邻，避免插值产生非法类别值）
        image = TF.resize(image, (self.img_size, self.img_size),
                          interpolation=TF.InterpolationMode.BILINEAR)
        label = TF.resize(label, (self.img_size, self.img_size),
                          interpolation=TF.InterpolationMode.NEAREST)

        image = TF.to_tensor(image)                      # [3,H,W], 0~1
        lab_np = np.array(label)
        # 二值化：>127 视为裂缝(1)，否则背景(0)
        lab_bin = (lab_np > 127).astype(np.float32)
        label = torch.from_numpy(lab_bin).unsqueeze(0)   # [1,H,W]

        # ===== 数据增强（训练时可开启，轻量版：翻转）=====
        if self.augment:
            if np.random.rand() < 0.5:
                image = torch.flip(image, dims=[2])
                label = torch.flip(label, dims=[2])
            if np.random.rand() < 0.5:
                image = torch.flip(image, dims=[1])
                label = torch.flip(label, dims=[1])

        return image, label, img_path


def build_dataloaders(cfg):
    from torch.utils.data import DataLoader
    max_train = getattr(cfg.data, "max_train_samples", None)
    max_val = getattr(cfg.data, "max_val_samples", None)
    train_ds = CrackDataset(cfg.data.train_list, cfg.data.img_size, augment=True,
                            max_samples=max_train)
    val_ds = CrackDataset(cfg.data.val_list, cfg.data.img_size, augment=False,
                          max_samples=max_val)
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True,
                              num_workers=cfg.data.num_workers, pin_memory=cfg.data.pin_memory)
    val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False,
                            num_workers=cfg.data.num_workers, pin_memory=cfg.data.pin_memory)
    return train_loader, val_loader
