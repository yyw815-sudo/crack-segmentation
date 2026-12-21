"""
损失函数集合。
- DiceLoss / BCE：基础分割损失
- FocalLoss：缓解裂缝正负样本极不平衡（综述里的痛点①）
- BridgeLoss：老师 TPCS 的拓扑连通监督
- clDiceLoss：另一种拓扑损失（可选创新点，需 soft skeleton）
- ThinWeightedBCE：【v3】细分支加权 BCE——骨架像素罚最重、裂纹像素次之
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.morphology import skeletonize


def soft_dice(pred, target, smooth=1.0):
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    inter = (pred * target).sum()
    return (2 * inter + smooth) / (pred.sum() + target.sum() + smooth)


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred) if pred.min() < 0 or pred.max() > 1 else pred
        return 1 - soft_dice(pred, target, self.smooth)


class SoftClDiceLoss(nn.Module):
    """
    【v4·出口拓扑一致性】可微软 clDice。
    用可微的软形态学骨架近似 S(P)，与真值骨架 S(G) 计算
      TPC = |S(P) ∩ G| / |S(P)|, TPR = |S(G) ∩ P| / |S(G)|
      loss = 1 - 2·TPC·TPR/(TPC+TPR)
    比普通桥 BCE 更接近最终评价口径，直接塑造扫描模块输出特征。
    """
    def __init__(self, iter_=3, eps=1e-6):
        super().__init__()
        self.iter_ = iter_
        self.eps = eps

    @staticmethod
    def soft_erode(img):
        # 非对称 kernel 不能用 padding=1（1×3 方向会报错），先手动 pad 再池化
        p1 = -F.max_pool2d(-F.pad(img, (0, 0, 1, 1)), (3, 1), 1, 0)
        p2 = -F.max_pool2d(-F.pad(img, (1, 1, 0, 0)), (1, 3), 1, 0)
        return torch.min(p1, p2)

    @classmethod
    def soft_open(cls, img):
        return F.max_pool2d(cls.soft_erode(img), (3, 3), 1, 1)

    @classmethod
    def soft_skel(cls, img, iter_=3):
        img1 = cls.soft_open(img)
        skel = F.relu(img - img1)
        for _ in range(iter_):
            img = cls.soft_erode(img)
            img1 = cls.soft_open(img)
            delta = F.relu(img - img1)
            skel = skel + F.relu(delta - skel * delta)
        return skel

    def forward(self, pred_prob, target, skeleton):
        sp = self.soft_skel(pred_prob, self.iter_)
        tpc = (sp * target).sum() / (sp.sum() + self.eps)
        tpr = (skeleton * pred_prob).sum() / (skeleton.sum() + self.eps)
        cldice = 2.0 * tpc * tpr / (tpc + tpr + self.eps)
        return 1.0 - cldice


class BCEDiceLoss(nn.Module):
    """BCE + Dice 组合，最常用的分割基线损失。"""
    def __init__(self, bce_weight=1.0, dice_weight=1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, target):
        bce = self.bce(logits, target)
        dice = DiceLoss()(torch.sigmoid(logits), target)
        return self.bce_weight * bce + self.dice_weight * dice


class FocalLoss(nn.Module):
    """Focal Loss：聚焦难分样本，缓解裂缝像素占比低的问题。"""
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p = torch.sigmoid(logits)
        pt = p * target + (1 - p) * (1 - target)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()


class BridgeLoss(nn.Module):
    """
    老师 TPCS 的桥损失：BCE(预测, 桥标签)。
    强制模型在骨架附近连续激活 -> 细裂纹不断、分叉不丢。
    """
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, bridge_label):
        return self.bce(logits, bridge_label)


class ThinWeightedBCE(nn.Module):
    """
    【v3·细分支加权】治"细裂纹漏检"：按像素重要性加权 BCE。
      - 普通像素权重 1
      - 裂纹像素权重 crack_weight（默认 3）
      - 骨架像素（1 像宽中心线，细裂纹的主体）权重 skeleton_weight（默认 8）
    骨架逐样本用 skimage.skeletonize 现算（256×256 单张 ~1ms，可忽略）。
    """
    def __init__(self, crack_weight=3.0, skeleton_weight=8.0):
        super().__init__()
        self.cw = crack_weight
        self.sw = skeleton_weight

    @torch.no_grad()
    def _weight_map(self, target):
        # target: [B,1,H,W] 二值掩码 -> 权重图 [B,1,H,W]
        t = target[:, 0].detach().cpu().numpy()
        w = np.ones(t.shape, dtype=np.float32)
        for i in range(t.shape[0]):
            m = t[i] > 0.5
            w[i][m] = self.cw
            if m.any():
                sk = skeletonize(m)
                w[i][sk] = self.sw
        return torch.from_numpy(w).unsqueeze(1).to(target.device)

    def forward(self, logits, target):
        w = self._weight_map(target)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        return (bce * w).mean()


class ThinWeightedBCEDice(nn.Module):
    """【v3】细分支加权 BCE + Dice 组合（与 BCEDiceLoss 对等，只是 BCE 带权重）。"""
    def __init__(self, crack_weight=3.0, skeleton_weight=8.0, dice_weight=1.0):
        super().__init__()
        self.wbce = ThinWeightedBCE(crack_weight, skeleton_weight)
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        return self.wbce(logits, target) + self.dice_weight * DiceLoss()(torch.sigmoid(logits), target)


class SegmentationLoss(nn.Module):
    """
    总损失：主分割(BCE+Dice) + 桥损失(可选) + clDice(可选)。
    【v3 新增】
    - thin_weighted=True 时主 BCE 换成细分支加权版；
    - aux_logits 不为 None 时（随堂测验），对 SASS 出口的检查头输出额外算桥监督，
      桥标签自动下采样到检查头分辨率。该检查头仅训练期存在，推理无成本。
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        # 【2×2 消融】拓扑监督总开关：False 时一次关闭全部四项拓扑损失——
        #   ① 主桥 loss ② 随堂桥 loss ③ 软 clDice ④ junction BCE。
        # 默认 True 保持历史行为。注意：这只关"监督"，不删模型里的 junction_head，
        # 分叉热力图仍由中层产生并上采样参与浅层扫描引导，对比才公平。
        self.topo_supervision = getattr(cfg.loss, "topo_supervision", True)
        topo_on = self.topo_supervision
        thin = getattr(cfg.loss, "thin_weighted", False)
        self.seg = (ThinWeightedBCEDice(getattr(cfg.loss, "crack_weight", 3.0),
                                        getattr(cfg.loss, "skeleton_weight", 8.0),
                                        cfg.loss.dice_weight)
                    if thin else
                    BCEDiceLoss(cfg.loss.bce_weight, cfg.loss.dice_weight))
        self.bridge = BridgeLoss() if (topo_on and getattr(cfg.loss, "use_bridge", False)) else None
        self.focal = FocalLoss()
        self.aux_weight = getattr(cfg.loss, "aux_quiz_weight", 0.3) if topo_on else 0.0

        # 【v4】出口软 clDice：让扫描模块输出直接被拓扑指标塑造
        self.aux_cldice = (SoftClDiceLoss()
                           if (topo_on and getattr(cfg.loss, "use_aux_cldice", False)) else None)
        self.aux_cldice_weight = getattr(cfg.loss, "aux_cldice_weight", 0.0)
        # 【v4】分叉热力图监督：中层辅助头预测骨架分叉点
        self.junction_weight = (getattr(cfg.loss, "junction_weight", 0.0) if topo_on else 0.0)
        self.junction_pos_weight = getattr(cfg.loss, "junction_pos_weight", 1.0)

    def forward(self, logits, target, bridge=None, skeleton=None,
                aux_logits=None, junction=None, junction_logits=None):
        loss = self.seg(logits, target)
        if self.bridge is not None and bridge is not None:
            loss = loss + self.cfg.loss.bridge_weight * self.bridge(logits, bridge)

        # 随堂测验（v3 保留）：出口特征当场对照"不许断笔"的标准
        if self.bridge is not None and aux_logits is not None and bridge is not None:
            if aux_logits.shape[-2:] != bridge.shape[-2:]:
                bridge_aux = F.interpolate(bridge, size=aux_logits.shape[-2:], mode="nearest")
            else:
                bridge_aux = bridge
            loss = loss + self.aux_weight * self.bridge(aux_logits, bridge_aux)

        # 【v4】随堂拓扑测验：对扫描模块出口算软 clDice，而非只看桥 BCE
        if self.aux_cldice is not None and aux_logits is not None and skeleton is not None:
            pred = torch.sigmoid(aux_logits)
            if pred.shape[-2:] != target.shape[-2:]:
                tgt_aux = F.interpolate(target, size=pred.shape[-2:], mode="nearest")
                sk_aux = F.interpolate(skeleton, size=pred.shape[-2:], mode="nearest")
            else:
                tgt_aux, sk_aux = target, skeleton
            loss = loss + self.aux_cldice_weight * self.aux_cldice(pred, tgt_aux, sk_aux)

        # 【v4】分叉热力图监督：正样本少，给分叉像素加 pos_weight
        if self.junction_weight > 0 and junction_logits is not None and junction is not None:
            if junction_logits.shape[-2:] != junction.shape[-2:]:
                jt = F.interpolate(junction, size=junction_logits.shape[-2:], mode="nearest")
            else:
                jt = junction
            pos_w = torch.tensor(self.junction_pos_weight, dtype=jt.dtype, device=jt.device)
            loss = loss + self.junction_weight * F.binary_cross_entropy_with_logits(
                junction_logits, jt, pos_weight=pos_w
            )
        return loss
