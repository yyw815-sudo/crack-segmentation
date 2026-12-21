"""
结构感知状态空间模块 —— 本项目的核心创新实现。

方法链（对应论文方法章节）：
  1) 结构张量估计方向场 θ(x,y)：裂纹的走向（梯度方向旋转 90°）
  2) 结构感知排序 SASS：按 θ 把 2D 像素排成一维序列，使同一条裂纹上的像素在序列里相邻
  3) 序列过 SSM：信息沿裂纹连续传递（不会被背景打断）
  4) 逆排序还原回 2D

分叉感知（branch-aware）：再排一条"垂直方向"序列，两条序列各自过 SSM，
用可学习门控逐像素融合——分叉处两个方向的信息都能拿到。

工程说明：
- argsort 产生的是索引（无梯度需求），gather/scatter 是可微的，SSM 参数梯度正常回传。
- 只改"像素排序"这条数据通路，不碰 SSM 数学内核（本科可控边界）。
- 纯 PyTorch，CPU 可跑，无需 mamba_ssm / CUDA。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------
# 基础 SSM 块（教学级简化：深度可分离 1D 卷积 + 选择性门控）
# ------------------------------------------------------------
class SimpleSSM(nn.Module):
    """x: [B, L, C] -> [B, L, C]，沿序列轴 L 做一维卷积 + 门控。"""
    def __init__(self, dim, d_state=16, dropout=0.0):
        super().__init__()
        self.in_proj = nn.Linear(dim, dim * 2)
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        # 收敛稳定：残差分支初始缩放很小，训练初期接近恒等映射，逐步学 SASS 修正
        self.res_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x, gate = self.in_proj(x).chunk(2, dim=-1)
        x = self.conv(x.transpose(1, 2)).transpose(1, 2)   # 沿序列方向卷积
        x = F.silu(x) * torch.sigmoid(gate)                # 选择性门控
        return residual + self.res_scale * self.dropout(self.out_proj(x))


# ------------------------------------------------------------
# 方向场估计（结构张量法）
# ------------------------------------------------------------
def _sobel(gray):
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                      dtype=gray.dtype, device=gray.device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]],
                      dtype=gray.dtype, device=gray.device).view(1, 1, 3, 3)
    return F.conv2d(gray, kx, padding=1), F.conv2d(gray, ky, padding=1)


def estimate_orientation(x):
    """
    用结构张量估计每像素的裂纹走向。
    x: [B,C,H,W] 或 [B,1,H,W]
    return: theta [B,1,H,W]，范围 [0, pi)，表示裂纹走向（无向）
    """
    gray = x.mean(dim=1, keepdim=True) if x.size(1) > 1 else x
    gx, gy = _sobel(gray)
    Jxx, Jxy, Jyy = gx * gx, gx * gy, gy * gy
    # 梯度主方向 = 0.5*atan2(2Jxy, Jxx-Jyy)；裂纹走向与之垂直，+pi/2
    theta = 0.5 * torch.atan2(2 * Jxy, Jxx - Jyy) + math.pi / 2
    theta = theta % math.pi                      # 归一到 [0, pi)
    return theta


# ------------------------------------------------------------
# 结构感知排序 / 逆排序
# ------------------------------------------------------------
def structure_aware_order(theta, K=4):
    """
    按方向场把像素排成一维序列。
    theta: [B,1,H,W] 裂纹走向(弧度)
    return: order [B, L]，每行是该 batch 的像素线性索引(row-major)
    """
    B, _, H, W = theta.shape
    th = theta[:, 0]                                   # [B,H,W]
    bucket = (th / math.pi * K).long().clamp(0, K - 1)  # 量化到 K 个方向桶
    orders = []
    for b in range(B):
        segs = []
        for k in range(K):
            ys, xs = torch.nonzero(bucket[b] == k, as_tuple=True)
            if xs.numel() == 0:
                continue
            ang = (k + 0.5) * math.pi / K               # 该桶代表方向
            proj = xs.float() * math.cos(ang) + ys.float() * math.sin(ang)
            keep = torch.argsort(proj)                  # 沿裂纹走向排序
            segs.append(ys[keep] * W + xs[keep])
        orders.append(torch.cat(segs))
    return torch.stack(orders)                         # [B,L]


def structure_aware_order_local(theta, K=4, win=16):
    """
    【v2 修正版】局部窗口结构感知排序 + 窗口间蛇形连接。
    问题背景：v1 把全图同方向像素排在一起，远处同方向像素会混进同一序列，
             信息沿裂纹传递被噪声打断。
    v2 做法：把图切成 win×win 小窗口，窗口内按方向分桶排序（保裂纹走向），
             窗口之间按蛇形顺序连接（保空间连续、跨窗口信息不断）。
    theta: [B,1,H,W]
    return: order [B, L]
    """
    B, _, H, W = theta.shape
    th = theta[:, 0]
    bucket = (th / math.pi * K).long().clamp(0, K - 1)
    orders = []
    for b in range(B):
        win_seqs = []
        wy_idx = 0
        for y0 in range(0, H, win):
            row = []
            for x0 in range(0, W, win):
                y1, x1 = min(y0 + win, H), min(x0 + win, W)
                segs = []
                for k in range(K):
                    sub = bucket[b, y0:y1, x0:x1] == k
                    ys, xs = torch.nonzero(sub, as_tuple=True)
                    if xs.numel() == 0:
                        continue
                    ang = (k + 0.5) * math.pi / K
                    proj = xs.float() * math.cos(ang) + ys.float() * math.sin(ang)
                    keep = torch.argsort(proj)
                    gy, gx = ys[keep] + y0, xs[keep] + x0
                    segs.append(gy * W + gx)
                if segs:
                    row.append(torch.cat(segs))
            # 蛇形：偶数行正序，奇数行逆序，避免窗口边界处序列跳变
            if wy_idx % 2 == 1:
                row = row[::-1]
            win_seqs.extend(row)
            wy_idx += 1
        orders.append(torch.cat(win_seqs))
    return torch.stack(orders)


def orientation_dispersion(theta, win=9):
    """
    【v3 新增·拓扑引导门控的输入】局部方向散乱度。
    原理：把每像素方向视为单位向量（用 2θ 消除 0/pi 歧义），局部窗口内求平均合成向量长度 R。
      - 直裂纹段：窗口内方向一致 -> R 接近 1 -> 散乱度低
      - 分叉口：两支方向不同 -> 合成向量抵消 -> R 小 -> 散乱度高
    所以散乱度 d = 1 - R 就是免费的"岔路口探测器"，无需训练、零参数。
    theta: [B,1,H,W] -> return [B,1,H,W]，值域 [0,1]，越大越像分叉。
    """
    c2 = torch.cos(2 * theta)                            # 2倍角：theta 与 theta+pi 同向
    s2 = torch.sin(2 * theta)
    mx = F.avg_pool2d(c2, win, stride=1, padding=win // 2, count_include_pad=False)
    my = F.avg_pool2d(s2, win, stride=1, padding=win // 2, count_include_pad=False)
    coherence = torch.sqrt(mx * mx + my * my).clamp(0, 1)
    return 1 - coherence


def structure_aware_order_local_junction(theta, junction, K=4, win=16, junction_weight=0.6):
    """
    【v4 新增·三序列之三分叉中心序列】
    在 v2 局部窗口方向排序的基础上，把预测的分叉热力图作为排序先验：
      - 分叉响应高的像素在序列里排得更靠前；
      - 同一方向桶内仍按投影坐标排序，保证沿裂纹连续；
      - 窗口之间仍用蛇形连接，保证空间邻域不断裂。
    这样第三条序列会从岔路口向主干/细支扩散，专门保护分叉处的信息。
    theta    : [B,1,H,W] 裂纹走向
    junction : [B,1,H,W] 分叉热力图（0~1，越大越像分叉）
    return   : order [B,L]
    """
    B, _, H, W = theta.shape
    th = theta[:, 0]
    bucket = (th / math.pi * K).long().clamp(0, K - 1)
    jmap = junction[:, 0]
    orders = []
    for b in range(B):
        win_seqs = []
        wy_idx = 0
        for y0 in range(0, H, win):
            row = []
            for x0 in range(0, W, win):
                y1, x1 = min(y0 + win, H), min(x0 + win, W)
                segs = []
                sub_j = jmap[b, y0:y1, x0:x1]
                for k in range(K):
                    sub = bucket[b, y0:y1, x0:x1] == k
                    ys, xs = torch.nonzero(sub, as_tuple=True)
                    if xs.numel() == 0:
                        continue
                    ang = (k + 0.5) * math.pi / K
                    proj = xs.float() * math.cos(ang) + ys.float() * math.sin(ang)
                    pmin, pmax = proj.min(), proj.max()
                    proj_norm = (proj - pmin) / (pmax - pmin + 1e-6)
                    jv = sub_j[ys, xs]
                    sort_key = proj_norm - junction_weight * jv
                    keep = torch.argsort(sort_key)
                    gy, gx = ys[keep] + y0, xs[keep] + x0
                    segs.append(gy * W + gx)
                if segs:
                    row.append(torch.cat(segs))
            if wy_idx % 2 == 1:
                row = row[::-1]
            win_seqs.extend(row)
            wy_idx += 1
        orders.append(torch.cat(win_seqs))
    return torch.stack(orders)


def apply_order(x, order):
    """[B,C,H,W] -> [B,L,C]，按 order 重排像素。gather 可微。"""
    b, c, h, w = x.shape
    xf = x.reshape(b, c, -1)
    idx = order.unsqueeze(1).expand(-1, c, -1)
    return torch.gather(xf, 2, idx).transpose(1, 2)


def restore_order(seq, order, shape):
    """[B,L,C] -> [B,C,H,W]，逆排序还原。scatter 可微。"""
    b, l, c = seq.shape
    s = seq.transpose(1, 2)                            # [B,C,L]
    out = torch.zeros(b, c, shape[0] * shape[1], dtype=s.dtype, device=s.device)
    idx = order.unsqueeze(1).expand(-1, c, -1)
    out.scatter_(2, idx, s)
    return out.reshape(b, c, shape[0], shape[1])


def structure_aware_scan(x, direction_map=None, K=4):
    """
    对外的 SASS 接口（保留兼容）。
    x: [B,C,H,W]; direction_map: 可选的外部方向图 [B,1,H,W]
    return: [B,L,C] 结构感知排序后的序列
    """
    theta = direction_map if direction_map is not None else estimate_orientation(x)
    order = structure_aware_order(theta, K)
    return apply_order(x, order)


# ------------------------------------------------------------
# 结构感知 Mamba 块（可插进 U-Net 瓶颈）
# ------------------------------------------------------------
class StructureAwareMambaBlock2D(nn.Module):
    """
    主方向 SASS + 分叉感知（垂直方向 SASS + 可学习门控融合）。
    这是论文里"双重保证连通 + 分叉感知扫描"的代码落点。
    """
    def __init__(self, channels, K=4, branch_aware=True, d_state=16, mode="local", win=16,
                 topo_guided=False, quiz=False):
        super().__init__()
        self.K = K
        self.branch_aware = branch_aware
        self.mode = mode          # 'local'(v2修正) 或 'global'(v1旧版)
        self.win = win
        self.ssm_main = SimpleSSM(channels, d_state)
        # 【v3·招数一】拓扑引导门控：方向散乱度作为开关的额外输入（军师通道）
        self.topo_guided = topo_guided
        # 【v3·招数二】随堂测验：出口加 1x1 小检查头，训练时对输出做桥监督
        self.quiz = quiz
        if self.quiz:
            self.quiz_head = nn.Conv2d(channels, 1, kernel_size=1)
        self.aux_logits = None    # 每次 forward 后存放检查头输出，训练循环读取
        if branch_aware:
            self.ssm_cross = SimpleSSM(channels, d_state)
            # 创新点：可学习门控，网络自己学"直裂纹信主方向、分叉处信垂直方向"
            # v3: 拓扑引导版把散乱度(1维)也喂给开关，开关从瞎猜变成有依据
            gate_in = channels * 2 + (1 if topo_guided else 0)
            self.gate = nn.Sequential(
                nn.Linear(gate_in, channels),
                nn.Sigmoid(),
            )

    def _order(self, theta):
        if self.mode == "local":
            return structure_aware_order_local(theta, self.K, self.win)
        return structure_aware_order(theta, self.K)

    def forward(self, x):
        b, c, h, w = x.shape
        theta = estimate_orientation(x)                       # [B,1,H,W]

        # --- 主方向序列 ---
        order_main = self._order(theta)
        seq_main = apply_order(x, order_main)
        out_main = self.ssm_main(seq_main)                    # [B,L,C]

        if self.branch_aware:
            # --- 垂直方向序列（抓分叉的另一支）---
            theta_cross = (theta + math.pi / 2) % math.pi
            order_cross = self._order(theta_cross)
            seq_cross = apply_order(x, order_cross)
            out_cross = self.ssm_cross(seq_cross)
            # 两套序列顺序不同，先把 cross 还原到 2D 再按 main 顺序重排，才能逐像素对齐
            cross_2d = restore_order(out_cross, order_cross, (h, w))
            out_cross_aligned = apply_order(cross_2d, order_main)
            # 【v3】拓扑引导：散乱度图对齐到主方向序列，作为开关第三路输入
            if self.topo_guided:
                disp = orientation_dispersion(theta)           # [B,1,H,W]
                disp_seq = apply_order(disp, order_main)       # [B,L,1]
                g = self.gate(torch.cat([out_main, out_cross_aligned, disp_seq], dim=-1))
            else:
                g = self.gate(torch.cat([out_main, out_cross_aligned], dim=-1))
            out_seq = g * out_main + (1 - g) * out_cross_aligned
        else:
            out_seq = out_main

        out = restore_order(out_seq, order_main, (h, w))

        # 【v3】随堂测验：检查头当场"涂一遍"，训练循环据此对桥标签算分
        if self.quiz:
            self.aux_logits = self.quiz_head(out)              # [B,1,h,w]
        else:
            self.aux_logits = None

        return out


class TopologyGuidedScanBlock2D(nn.Module):
    """
    【v4 核心块】拓扑引导的三序列扫描。
    与 v3 的区别：
      1. 双序列 -> 三序列：主方向 / 垂直方向 / 分叉中心序列；
      2. 门控从 sigmoid 二选一 -> softmax 三选一，并多看一路分叉热力图；
      3. 分叉热力图来自上一层（中层）预测，或本层方向散乱度代理；
      4. 可选分叉辅助头（junction_head）和出口随堂头（quiz_head）；
      5. num_branches=1/2/3 控制扫描路数，diagnose=True 记录门控权重与分支余弦相似度。
    分叉辅助头在中层产生监督信号，上采样后指导浅层第三条序列的排序，
    形成"高层拓扑 -> 低层扫描"的自上而下引导。guidance_override 支持传入真值
    分叉图做 oracle 对照实验，用于区分"引导本身是否有效"与"分叉预测是否可靠"。
    """
    def __init__(self, channels, K=4, win=16, d_state=16,
                 junction_head=False, quiz=False, use_guidance=False,
                 junction_weight=0.6, num_branches=3, diagnose=False):
        super().__init__()
        self.K = K
        self.win = win
        self.junction_head_flag = junction_head
        self.quiz = quiz
        self.use_guidance = use_guidance
        self.junction_weight = junction_weight
        self.num_branches = int(num_branches)
        self.diagnose = diagnose

        self.ssm_main = SimpleSSM(channels, d_state)
        self.ssm_cross = SimpleSSM(channels, d_state) if self.num_branches >= 2 else None
        self.ssm_junction = SimpleSSM(channels, d_state) if self.num_branches >= 3 else None

        gate_in = channels * self.num_branches + 2
        self.gate = nn.Sequential(nn.Linear(gate_in, self.num_branches))

        self.quiz_head = nn.Conv2d(channels, 1, kernel_size=1) if quiz else None
        self.junction_head = nn.Conv2d(channels, 1, kernel_size=1) if junction_head else None
        self.aux_logits = None
        self.junction_logits = None
        self.gate_weights = None
        self.branch_cos = None

    def _junction_map(self, theta, guidance, h, w):
        if guidance is None or not self.use_guidance:
            return orientation_dispersion(theta)
        if guidance.shape[-2:] != (h, w):
            guidance = F.interpolate(guidance, size=(h, w), mode="bilinear", align_corners=False)
        if guidance.min() < 0 or guidance.max() > 1:
            guidance = torch.sigmoid(guidance)
        return guidance

    def forward(self, x, guidance=None, guidance_override=None):
        b, c, h, w = x.shape
        theta = estimate_orientation(x)
        if guidance_override is not None:
            guidance = guidance_override
        junction = self._junction_map(theta, guidance, h, w)

        # --- 序列一：主方向 ---
        order_main = structure_aware_order_local(theta, self.K, self.win)
        seq_main = apply_order(x, order_main)
        out_main = self.ssm_main(seq_main)
        outs = [out_main]

        # --- 序列二：垂直方向（抓分叉的另一支）---
        if self.num_branches >= 2:
            theta_cross = (theta + math.pi / 2) % math.pi
            order_cross = structure_aware_order_local(theta_cross, self.K, self.win)
            seq_cross = apply_order(x, order_cross)
            out_cross = self.ssm_cross(seq_cross)
            cross_2d = restore_order(out_cross, order_cross, (h, w))
            outs.append(apply_order(cross_2d, order_main))

        # --- 序列三：分叉中心序列（从岔路口向两支扩散）---
        if self.num_branches >= 3:
            order_junction = structure_aware_order_local_junction(
                theta, junction, self.K, self.win, self.junction_weight
            )
            seq_junction = apply_order(x, order_junction)
            out_junction = self.ssm_junction(seq_junction)
            junction_2d = restore_order(out_junction, order_junction, (h, w))
            outs.append(apply_order(junction_2d, order_main))

        # --- 多路门控：方向 / 垂直 / 分叉中心 + 两个拓扑证据通道 ---
        disp_seq = apply_order(orientation_dispersion(theta), order_main)
        junc_seq = apply_order(junction, order_main)
        evidence = torch.cat(outs + [disp_seq, junc_seq], dim=-1)
        gate_w = torch.softmax(self.gate(evidence), dim=-1)
        out_seq = gate_w[..., 0:1] * outs[0]
        for i in range(1, self.num_branches):
            out_seq = out_seq + gate_w[..., i:i+1] * outs[i]

        out = restore_order(out_seq, order_main, (h, w))

        if self.diagnose:
            with torch.no_grad():
                self.gate_weights = gate_w.detach().mean(dim=1)
                cos = {}
                if self.num_branches >= 2:
                    cos["main_cross"] = F.cosine_similarity(outs[0], outs[1], dim=-1).mean().item()
                if self.num_branches >= 3:
                    cos["main_junction"] = F.cosine_similarity(outs[0], outs[2], dim=-1).mean().item()
                    cos["cross_junction"] = F.cosine_similarity(outs[1], outs[2], dim=-1).mean().item()
                self.branch_cos = cos

        self.aux_logits = self.quiz_head(out) if self.quiz else None
        self.junction_logits = self.junction_head(out) if self.junction_head_flag else None
        return out


class MambaBlock2D(nn.Module):
    """普通 raster 扫描的 Mamba 块（老师方向基线，用于消融对照）。"""
    def __init__(self, channels, d_state=16):
        super().__init__()
        self.ssm = SimpleSSM(channels, d_state)

    def forward(self, x):
        b, c, h, w = x.shape
        seq = x.flatten(2).transpose(1, 2)
        seq = self.ssm(seq)
        return seq.transpose(1, 2).reshape(b, c, h, w)


if __name__ == "__main__":
    x = torch.randn(2, 16, 32, 32)
    m = StructureAwareMambaBlock2D(16, K=4, branch_aware=True)
    out = m(x)
    print("SASS-Mamba 输出形状:", out.shape)

    # 验证 1：排序-还原可逆
    theta = estimate_orientation(x)
    o = structure_aware_order(theta, 4)
    rec = restore_order(apply_order(x, o), o, (32, 32))
    print("排序还原误差:", (rec - x).abs().max().item())

    # 验证 2：梯度能回传到 SSM 参数
    loss = out.mean()
    loss.backward()
    grads = [p.grad.abs().sum().item() for p in m.ssm_main.parameters() if p.grad is not None]
    print("SSM 参数梯度非零:", all(g > 0 for g in grads), "| 梯度量级:", round(sum(grads), 4))
