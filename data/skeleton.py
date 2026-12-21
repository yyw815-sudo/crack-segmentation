"""
骨架 / 桥标签生成（老师 TPCS 模块的核心数据层）。
- 骨架标签 skeleton：用形态学细化得到的裂纹中心线（1 像素宽）
- 桥标签   bridge  ：把骨架膨胀一圈得到的容错区域
作用：训练时逼模型在骨架附近连续激活，让细裂纹不断、分叉不丢。
"""
import torch
import numpy as np
from skimage.morphology import skeletonize, dilation, disk
from scipy.ndimage import label, center_of_mass, gaussian_filter


def generate_skeleton_labels(mask_batch: torch.Tensor, bridge_radius: int = 1):
    """
    输入: mask_batch  [B,1,H,W] 的二值标签
    输出: skeleton    [B,1,H,W] 骨架标签
          bridge      [B,1,H,W] 桥标签（骨架膨胀）
    """
    skeletons, bridges = [], []
    masks = mask_batch.detach().cpu().numpy()
    for i in range(masks.shape[0]):
        m = masks[i, 0] > 0.5
        # 形态学细化 -> 中心线
        sk = skeletonize(m)
        # 膨胀 -> 桥（加宽一圈，容错）
        br = dilation(sk, disk(bridge_radius))
        skeletons.append(sk.astype(np.float32))
        bridges.append(br.astype(np.float32))
    sk_t = torch.from_numpy(np.stack(skeletons)[:, None])   # [B,1,H,W]
    br_t = torch.from_numpy(np.stack(bridges)[:, None])
    return sk_t, br_t


def generate_junction_labels(mask_batch: torch.Tensor, skeleton=None, radius: int = 1,
                             cluster: bool = False, soft: bool = False, sigma: float = 1.5):
    """
    【v4 新增；v4b+ 可选修正】从骨架提取分叉点标签。
    基础定义：骨架上 8 邻域内邻居数 >= 3 的像素。
    - cluster=False 保持旧行为：所有候选像素都作为正样本；
    - cluster=True  把相邻候选像素聚类成一个分叉节点，只保留各簇质心，
      避免一个真实分叉被标成多个像素，也减少斜线/弯曲处的误标；
    - soft=True     膨胀后生成高斯软热力图，给辅助头更平滑的监督目标。
    默认两项均为 False，保证旧实验可复现。
    """
    if skeleton is not None:
        sk_batch = skeleton.detach().cpu().numpy()[:, 0] > 0.5
    else:
        sk_batch = (mask_batch.detach().cpu().numpy()[:, 0] > 0.5)
        sk_batch = np.stack([skeletonize(m) for m in sk_batch])

    junctions = []
    for sk in sk_batch:
        h, w = sk.shape
        padded = np.pad(sk, 1, mode="constant")
        n = np.zeros((h, w), dtype=np.int16)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                n += padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        j = sk & (n >= 3)

        if cluster and np.any(j):
            lab, num = label(j, structure=np.ones((3, 3), dtype=int))
            centers = center_of_mass(j, lab, list(range(1, num + 1)))
            j_centers = np.zeros_like(j)
            for cy, cx in centers:
                yi = int(np.clip(round(cy), 0, h - 1))
                xi = int(np.clip(round(cx), 0, w - 1))
                j_centers[yi, xi] = True
            j = j_centers

        if radius > 0:
            j = dilation(j, disk(radius))

        if soft:
            heat = gaussian_filter(j.astype(np.float32), sigma=sigma)
            peak = heat.max()
            if peak > 0:
                heat = heat / peak
            junctions.append(heat)
        else:
            junctions.append(j.astype(np.float32))

    jt = torch.from_numpy(np.stack(junctions)[:, None])
    return jt


if __name__ == "__main__":
    # 小测试：一条断裂的竖线，看骨架是否连通
    m = np.zeros((16, 16), dtype=np.float32)
    m[2:8, 8] = 1
    m[9:14, 8] = 1
    t = torch.from_numpy(m[None, None])
    sk, br = generate_skeleton_labels(t)
    print("骨架像素数:", int(sk.sum()), " 桥像素数:", int(br.sum()))
