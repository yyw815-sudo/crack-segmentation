"""模型工厂：根据配置创建不同架构。"""
import torch.nn as nn
from .unet import UNet
from .mamba_block import (MambaBlock2D, StructureAwareMambaBlock2D,
                          TopologyGuidedScanBlock2D)


def build_model(cfg):
    """
    arch:
      'unet'              -> 纯 CNN 基线
      'unet_mamba'        -> U-Net + 普通 Mamba（老师方向长距离建模，对照）
      'unet_mamba_sass'   -> v1 旧版：瓶颈层 SASS（已验证效果不佳）
      'unet_sass_v2'      -> v2 修正：浅层 e2 局部窗口蛇形 SASS + 分叉门控（推荐）
    """
    arch = cfg.model.arch
    b = cfg.model.base_channels
    common = dict(in_channels=cfg.model.in_channels,
                  out_channels=cfg.model.out_channels,
                  base_channels=b)
    junction_weight = getattr(cfg.model, "junction_guidance_weight", 0.6)
    num_branches = getattr(cfg.model, "num_branches", 3)
    diagnose = getattr(cfg.model, "diagnose", False)

    if arch == "unet":
        return UNet(**common)

    # 瓶颈通道数 = b*16（经过 4 次下采样）
    bottleneck_ch = b * 16

    if arch == "unet_mamba":
        proc = MambaBlock2D(bottleneck_ch)
        return UNet(bottleneck_processor=proc, **common)

    if arch == "unet_mamba_sass":
        # v1 旧版：瓶颈层全局排序（保留作对照）
        proc = StructureAwareMambaBlock2D(bottleneck_ch, K=4, branch_aware=True, mode="global")
        return UNet(bottleneck_processor=proc, **common)

    if arch == "unet_sass_v2":
        # 【v2 修正核心】浅层 e2(b*2 通道, 128×128) 做局部窗口蛇形 SASS
        # 浅层保留裂纹走向 + 局部窗口避免远处像素混入 + 窗口间蛇形保空间连续
        shallow_ch = b * 2
        proc = StructureAwareMambaBlock2D(shallow_ch, K=4, branch_aware=True,
                                           mode="local", win=16)
        return UNet(shallow_processor=proc, **common)

    if arch == "unet_sass_v3":
        # 【v3 深结合核心】在 v2 基础上加两招，让 SASS 与桥监督真正交换信息：
        #   招数一 topo_guided：方向散乱度(岔路口探测器)喂给门控——老师思想"哪里易断重点保护"
        #                      变成开关的实际输入（军师通道）
        #   招数二 quiz：SASS 出口加 1x1 检查头，训练时随堂桥监督——期末打分变随堂纠偏
        shallow_ch = b * 2
        proc = StructureAwareMambaBlock2D(shallow_ch, K=4, branch_aware=True,
                                           mode="local", win=16,
                                           topo_guided=True, quiz=True)
        return UNet(shallow_processor=proc, **common)

    if arch == "unet_sass_v4":
        # 【v4 深结合升级】中层先学分叉 -> 上采样指导浅层三序列扫描；
        # 浅层出口保留随堂桥测验，中层出口加分叉热力图监督。
        mid_ch = b * 4          # e3: 64×64
        shallow_ch = b * 2      # e2: 128×128
        mid = TopologyGuidedScanBlock2D(
            mid_ch, K=4, win=8, junction_head=True,
            quiz=False, use_guidance=False,
            junction_weight=junction_weight, num_branches=3, diagnose=diagnose,
        )
        shallow = TopologyGuidedScanBlock2D(
            shallow_ch, K=4, win=16, junction_head=False,
            quiz=True, use_guidance=True,
            junction_weight=junction_weight, num_branches=num_branches, diagnose=diagnose,
        )
        return UNet(shallow_processor=shallow, mid_processor=mid, **common)

    if arch == "unet_sass_v4b":
        # 【v4b 修正版】与 v4 同结构/同损失，但修正编码器语义：
        # 中层特征从"已经过浅层三序列扫描的 e2"重算，保留 v3 的浅层信息流。
        mid_ch = b * 4
        shallow_ch = b * 2
        mid = TopologyGuidedScanBlock2D(
            mid_ch, K=4, win=8, junction_head=True,
            quiz=False, use_guidance=False,
            junction_weight=junction_weight, num_branches=3, diagnose=diagnose,
        )
        shallow = TopologyGuidedScanBlock2D(
            shallow_ch, K=4, win=16, junction_head=False,
            quiz=True, use_guidance=True,
            junction_weight=junction_weight, num_branches=num_branches, diagnose=diagnose,
        )
        return UNet(shallow_processor=shallow, mid_processor=mid,
                    recompute_mid_from_shallow=True, **common)

    if arch == "unet_sass_2x2":
        # 【2×2 消融专用架构】结构固定为"单主分支"对照：
        #   中层：保持三路扫描 + Junction Head，仅作分叉热力图探测器（历史语义不变）；
        #   浅层：只保留 Main 主方向扫描，不引入 cross / junction 融合结果；
        #         但保留 use_guidance=True 的 Junction Guidance 输入与方向/排序逻辑，
        #         与历史 branch_main_only 实现一致。
        # 跨层特征重算由 cfg.model.recompute_mid 显式控制（默认 True = v4b 路径）。
        mid_ch = b * 4
        shallow_ch = b * 2
        recompute = getattr(cfg.model, "recompute_mid", True)
        mid = TopologyGuidedScanBlock2D(
            mid_ch, K=4, win=8, junction_head=True,
            quiz=False, use_guidance=False,
            junction_weight=junction_weight, num_branches=3, diagnose=diagnose,
        )
        shallow = TopologyGuidedScanBlock2D(
            shallow_ch, K=4, win=16, junction_head=False,
            quiz=True, use_guidance=True,
            junction_weight=junction_weight, num_branches=1, diagnose=diagnose,
        )
        return UNet(shallow_processor=shallow, mid_processor=mid,
                    recompute_mid_from_shallow=recompute, **common)

    raise ValueError(f"未知架构: {arch}")
