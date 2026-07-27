"""Custom building blocks for DL-YOLO.

Reimplements the two novel modules described in:
    "DL-YOLO: A Multi-Scale Feature Fusion Detection Algorithm for
    Low-Light Environments" (CMC, 2026) - https://doi.org/10.32604/cmc.2026.66579

  * MSF-Conv  - Multi-Scale Feature Convolution, used as a stride-2
    downsampling replacement throughout the backbone.
  * C3k2-DWR  - C3k2 with a Dilation-wise Residual (DWR) block spliced into
    its bottleneck, used in the neck.

The source paper describes both modules only in prose (see Section on
MSF-Conv / C3k2-DWR); it does not publish per-branch channel splits, the
branch-fusion operator, or the DWR dilation schedule. Every place this
file had to pick a concrete number where the paper is silent is called
out in a comment prefixed "ASSUMPTION:" and summarized in dl-yolo/README.md.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules import ADown, C3, C2f, Conv, DWConv

__all__ = ["PConv", "MSFConv", "DWR", "BottleneckDWR", "C3kDWR", "C3k2DWR"]


class PConv(nn.Module):
    """Partial Convolution (Chen et al., "Run, Don't Walk: Chasing Higher FLOPS
    for Faster Neural Networks" / FasterNet, CVPR 2023).

    Convolves only ``c1 // n_div`` of the input channels and passes the rest
    through untouched, then concatenates and (optionally) projects to `c2`
    channels. With n_div=4 this matches the paper's "r = cp/c = 1/4" ratio
    and its claim that PConv costs 1/16 of an equivalent full convolution.
    """

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1, n_div: int = 4):
        super().__init__()
        # max(..., 1): guards the RGB stem (c1=3, n_div=4 -> c1 // n_div = 0).
        self.dim_conv = max(c1 // n_div, 1)
        self.dim_untouched = c1 - self.dim_conv
        self.partial_conv = nn.Conv2d(self.dim_conv, self.dim_conv, k, s, k // 2, bias=False)
        self.proj = Conv(c1, c2, 1, 1, act=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ASSUMPTION: the paper does not specify how PConv is folded into a
        # stride-2 branch of MSF-Conv. The untouched channels are spatially
        # resized to match the strided conv output (adaptive avg pool, so it's
        # also a no-op when s=1) before concatenating.
        x1, x2 = torch.split(x, [self.dim_conv, self.dim_untouched], dim=1)
        x1 = self.partial_conv(x1)
        x2 = F.adaptive_avg_pool2d(x2, x1.shape[-2:])
        return self.proj(torch.cat((x1, x2), dim=1))


class MSFConv(nn.Module):
    """Multi-Scale Feature Convolution (MSF-Conv).

    Per the paper: "preliminary feature extraction using 3x3 Depth-wise
    Separable Convolution (DWConv), then multi-scale feature extraction
    through the parallel application of convolutional kernels of varying
    sizes (3x3 DWConv, 3x3 PConv, 5x5 DWConv) and adaptive downsampling
    (ADown) ... incorporates a residual structure with a large 5x5
    convolution kernel to mitigate vanishing gradients."

    ASSUMPTION: the paper does not state the per-branch channel split or the
    fusion operator. This implementation gives the four parallel branches
    (3x3 DWConv, 3x3 PConv, 5x5 DWConv, ADown) an equal c2/4 share and
    concatenates them - the same convention every other multi-branch block
    in Ultralytics (C3k2, SPPELAN, RepNCSPELAN4, ...) uses - and adds the
    5x5-conv residual path elementwise to the concatenated result before a
    final activation.
    """

    def __init__(self, c1: int, c2: int, n_div: int = 4):
        super().__init__()
        cb = c2 // 4
        self.stem = DWConv(c1, c1, 3, 1)  # preliminary depth-wise feature extraction
        self.branch_dw3 = DWConv(c1, cb, 3, 2)
        self.branch_pconv = PConv(c1, cb, 3, 2, n_div=n_div)
        self.branch_dw5 = DWConv(c1, cb, 5, 2)
        # ADown (Wang et al., YOLOv9) internally halves its input channels,
        # which breaks on the 3-channel RGB stem; fall back to a plain
        # strided conv there.
        self.branch_adown = ADown(c1, cb) if c1 >= 4 else Conv(c1, cb, 3, 2)
        self.residual = Conv(c1, c2, k=5, s=2, act=False)  # large-kernel residual path
        self.act = Conv.default_act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        y = torch.cat(
            (self.branch_dw3(x), self.branch_pconv(x), self.branch_dw5(x), self.branch_adown(x)),
            dim=1,
        )
        return self.act(y + self.residual(x))


class DWR(nn.Module):
    """Dilation-wise Residual block (Wei et al., "DWRSeg: Rethinking Efficient
    Acquisition of Multi-scale Contextual Information for Real-time Semantic
    Segmentation", arXiv:2212.01173), adapted into DL-YOLO's C3k2-DWR block.

    Two-step Region Residualization (RR) -> Semantic Residualization (SR):
      RR: one 3x3 conv (+BN+SiLU) producing a compact, regionally-aware
          feature map.
      SR: `len(dilations)` parallel depth-wise 3x3 convs (one per dilation
          rate) applied to the RR output, concatenated and fused back to the
          input channel count with a 1x1 conv, then added residually to the
          block's input.

    ASSUMPTION: neither the DL-YOLO paper nor the DWRSeg source we could
    retrieve publishes the exact dilation schedule. dilations=(1, 3, 5) is
    used here (the schedule most consistently cited for this exact block in
    third-party YOLOv8/v11 reproductions); pass a different `dilations`
    tuple to override.
    """

    def __init__(self, c: int, dilations: tuple[int, ...] = (1, 3, 5)):
        super().__init__()
        self.rr = Conv(c, c, 3, 1)
        n = len(dilations)
        base = c // n
        splits = [base] * n
        splits[-1] += c - base * n  # remainder channels go to the last branch
        self.sr_branches = nn.ModuleList(
            DWConv(c, s_c, 3, 1, d=d) for s_c, d in zip(splits, dilations)
        )
        self.fuse = Conv(c, c, 1, 1, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rr = self.rr(x)
        sr = torch.cat([branch(rr) for branch in self.sr_branches], dim=1)
        return x + self.fuse(sr)


class BottleneckDWR(nn.Module):
    """Ultralytics-style Bottleneck with its second 3x3 conv replaced by a DWR block."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        dilations: tuple[int, ...] = (1, 3, 5),
    ):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.dwr = DWR(c_, dilations)
        self.cv2 = Conv(c_, c2, 1, 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.dwr(self.cv1(x)))
        return x + y if self.add else y


class C3kDWR(C3):
    """C3k with its Bottleneck stack replaced by BottleneckDWR (mirrors ultralytics' C3k)."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        dilations: tuple[int, ...] = (1, 3, 5),
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(
            *(BottleneckDWR(c_, c_, shortcut, g, e=1.0, dilations=dilations) for _ in range(n))
        )


class C3k2DWR(C2f):
    """C3k2 with DWR spliced into its bottleneck path (mirrors ultralytics' C3k2).

    Like stock C3k2, `c3k=True` routes each of the `n` repeats through a
    2-deep C3kDWR block; `c3k=False` routes through a single BottleneckDWR -
    matching the paper's "some features ... processed through multiple
    C3K_DWR modules (when the parameter is set to True) or the DWR structure"
    description.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        g: int = 1,
        shortcut: bool = True,
        dilations: tuple[int, ...] = (1, 3, 5),
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3kDWR(self.c, self.c, 2, shortcut, g, dilations=dilations)
            if c3k
            else BottleneckDWR(self.c, self.c, shortcut, g, dilations=dilations)
            for _ in range(n)
        )
