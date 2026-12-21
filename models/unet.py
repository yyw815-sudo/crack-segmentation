"""
U-Net 基线（纯 CNN）——先跑通它，作为一切创新的 baseline。
后面接 Mamba / 结构感知扫描都在这个骨架上改。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels=in_ch, out_channels=out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=out_ch, out_channels=out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base_channels=32,
                 bottleneck_processor=None, shallow_processor=None, mid_processor=None,
                 recompute_mid_from_shallow=False):
        super().__init__()
        b = base_channels
        # 可插拔瓶颈处理器：传 Mamba/SASS 块做长距离建模；基线为 None
        self.bottleneck_processor = bottleneck_processor
        # 【v2 修正】浅层处理器：作用在 e2(128×128)，裂纹走向在此尺度仍清晰
        self.shallow_processor = shallow_processor
        # 【v4 新增】中层处理器：作用在 e3(64×64)，先产分叉热力图，再自上而下指导浅层扫描
        self.mid_processor = mid_processor
        # 【v4b 修正】中层特征是否从"已过浅层扫描的 e2"重新计算，保持与 v3 编码器语义一致
        self.recompute_mid_from_shallow = recompute_mid_from_shallow
        self.junction_logits = None
        self.enc1 = DoubleConv(in_channels, b)
        self.enc2 = DoubleConv(b, b * 2)
        self.enc3 = DoubleConv(b * 2, b * 4)
        self.enc4 = DoubleConv(b * 4, b * 8)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(b * 8, b * 16)

        self.up4 = nn.ConvTranspose2d(b * 16, b * 8, 2, stride=2)
        self.dec4 = DoubleConv(b * 16, b * 8)
        self.up3 = nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2)
        self.dec3 = DoubleConv(b * 8, b * 4)
        self.up2 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2)
        self.dec2 = DoubleConv(b * 4, b * 2)
        self.up1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)
        self.dec1 = DoubleConv(b * 2, b)

        self.head = nn.Conv2d(b, out_channels, kernel_size=1)

    def _crop_and_cat(self, x, skip):
        # 处理尺寸不完全对齐（输入非 16 倍数时）
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return torch.cat([x, skip], dim=1)

    def forward(self, x, guidance_override=None):
        self.junction_logits = None
        e1 = self.enc1(x)
        e2_raw = self.enc2(self.pool(e1))

        if self.mid_processor is not None:
            # 【v4】先在中层产分叉热力图，再上采样指导浅层 e2 的第三条序列
            e3_probe = self.mid_processor(self.enc3(self.pool(e2_raw)))
            saved_junction_logits = getattr(self.mid_processor, "junction_logits", None)
            self.junction_logits = saved_junction_logits
            guidance = None
            if saved_junction_logits is not None:
                guidance = torch.sigmoid(saved_junction_logits)
                guidance = F.interpolate(guidance, size=e2_raw.shape[-2:],
                                         mode="bilinear", align_corners=False)
            if guidance_override is not None:
                guidance = F.interpolate(guidance_override, size=e2_raw.shape[-2:],
                                         mode="bilinear", align_corners=False)
            e2 = e2_raw
            if self.shallow_processor is not None:
                e2 = self.shallow_processor(e2, guidance=guidance)

            if self.recompute_mid_from_shallow:
                # 【v4b 修正】v4 原版这里直接用了"未经浅层扫描的 e2"算出的 e3，
                # 导致中/深层特征丢掉了 v3 已有的浅层 SASS 收益。
                # v4b 从已扫描的 e2 重算 e3 并再过一次中层块，保持 v3 编码器语义。
                e3 = self.mid_processor(self.enc3(self.pool(e2)))
                self.junction_logits = saved_junction_logits
            else:
                e3 = e3_probe
        else:
            # 【v2/v3 兼容路径】浅层扫描后继续下采样
            e2 = e2_raw
            if self.shallow_processor is not None:
                e2 = self.shallow_processor(e2)
            e3 = self.enc3(self.pool(e2))

        e4 = self.enc4(self.pool(e3))
        z = self.bottleneck(self.pool(e4))
        if self.bottleneck_processor is not None:
            z = self.bottleneck_processor(z)   # Mamba / SASS：长距离 + 结构感知

        d4 = self.dec4(self._crop_and_cat(self.up4(z), e4))
        d3 = self.dec3(self._crop_and_cat(self.up3(d4), e3))
        d2 = self.dec2(self._crop_and_cat(self.up2(d3), e2))
        d1 = self.dec1(self._crop_and_cat(self.up1(d2), e1))
        return self.head(d1)   # logits [B,1,H,W]


if __name__ == "__main__":
    net = UNet(base_channels=16)
    x = torch.randn(2, 3, 512, 512)
    y = net(x)
    print("输出形状:", y.shape, " 参数量:", sum(p.numel() for p in net.parameters()))
