"""Lightweight residual Bayer-domain denoising architectures (TinyUNet & NAFNet-Lite)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)
        return ((x - mu) / torch.sqrt(var + self.eps)) * self.weight + self.bias


class _SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class _NAFBlock(nn.Module):
    """Nonlinear Activation Free block (Chen et al., ECCV 2022) tailored for CPU efficiency."""

    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2) -> None:
        super().__init__()
        dw_ch = c * dw_expand
        self.norm1 = _LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw_ch, kernel_size=1)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch)
        self.sg = _SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_ch // 2, dw_ch // 2, kernel_size=1),
        )
        self.conv3 = nn.Conv2d(dw_ch // 2, c, kernel_size=1)

        ffn_ch = c * ffn_expand
        self.norm2 = _LayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, ffn_ch, kernel_size=1)
        self.conv5 = nn.Conv2d(ffn_ch // 2, c, kernel_size=1)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        y = inp + x * self.beta

        x = self.norm2(y)
        x = self.conv4(x)
        x = self.sg(x)
        x = self.conv5(x)
        return y + x * self.gamma


class NAFNetLiteBayer(nn.Module):
    """Lightweight NAFNet residual denoiser for 5-ch (4 Bayer + sigma map) input -> 4-ch output."""

    def __init__(self, in_channels: int = 5, out_channels: int = 4, width: int = 24) -> None:
        super().__init__()
        self.intro = nn.Conv2d(in_channels, width, kernel_size=3, padding=1)
        self.enc1 = nn.Sequential(_NAFBlock(width), _NAFBlock(width))
        self.down1 = nn.Conv2d(width, width * 2, kernel_size=2, stride=2)
        self.enc2 = nn.Sequential(_NAFBlock(width * 2), _NAFBlock(width * 2))
        self.down2 = nn.Conv2d(width * 2, width * 4, kernel_size=2, stride=2)
        self.mid = nn.Sequential(_NAFBlock(width * 4), _NAFBlock(width * 4))
        self.up2 = nn.Conv2d(width * 4, width * 2, kernel_size=1)
        self.dec2 = nn.Sequential(_NAFBlock(width * 2), _NAFBlock(width * 2))
        self.up1 = nn.Conv2d(width * 2, width, kernel_size=1)
        self.dec1 = nn.Sequential(_NAFBlock(width), _NAFBlock(width))
        self.ending = nn.Conv2d(width, out_channels, kernel_size=3, padding=1)
        # Initialize final layer near zero so initial model behaves as clean identity
        nn.init.zeros_(self.ending.weight)
        nn.init.zeros_(self.ending.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input channels [:4] are normalized Bayer planes; channel 4 is noise conditioning
        base = x[:, :4]
        x0 = self.intro(x)
        e1 = self.enc1(x0)
        e2 = self.enc2(self.down1(e1))
        m = self.mid(self.down2(e2))

        d2 = F.interpolate(m, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(self.up2(d2) + e2)
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(self.up1(d1) + e1)
        return base + self.ending(d1)


class _ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyUNetBayer(nn.Module):
    """Compact 3-level residual U-Net for 5-ch Bayer+sigma input -> 4-ch output."""

    def __init__(self, in_channels: int = 5, out_channels: int = 4, base_ch: int = 24) -> None:
        super().__init__()
        self.enc1 = _ConvBlock(in_channels, base_ch)
        self.enc2 = _ConvBlock(base_ch, base_ch * 2)
        self.mid = _ConvBlock(base_ch * 2, base_ch * 4)
        self.dec2 = _ConvBlock(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.dec1 = _ConvBlock(base_ch * 2 + base_ch, base_ch)
        self.out_conv = nn.Conv2d(base_ch, out_channels, kernel_size=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = x[:, :4]
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        m = self.mid(F.avg_pool2d(e2, 2))

        d2 = F.interpolate(m, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return base + self.out_conv(d1)


MODEL_REGISTRY = {
    "nafnet_lite": NAFNetLiteBayer,
    "tiny_unet": TinyUNetBayer,
}


def build_model(arch: str, width: int = 24) -> nn.Module:
    """Instantiate a lightweight Bayer restoration model by architecture name."""
    key = arch.strip().lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model architecture {arch!r}; expected {sorted(MODEL_REGISTRY)}")
    if key == "nafnet_lite":
        return NAFNetLiteBayer(width=width)
    return TinyUNetBayer(base_ch=width)
