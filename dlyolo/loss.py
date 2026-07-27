"""Wise-IoU v3 bounding-box loss, used by DL-YOLO in place of Ultralytics' default CIoU.

Reference: Z. Tong, Y. Chen, Z. Xu, R. Yu, "Wise-IoU: Bounding Box Regression
Loss with Dynamic Focusing Mechanism" (2023), https://arxiv.org/abs/2301.10051.
The DL-YOLO paper adopts this loss unchanged (its own description of WIoU v3
matches the original Wise-IoU paper's formulation), so this module
implements the published formula directly rather than reverse-engineering it
from DL-YOLO's prose summary.

This is deliberately kept separate from `dlyolo.modules`/`dlyolo.registry`:
the architecture converter (`dlyolo.convert`) only touches weights and layer
types, it does not change what loss a plain `ultralytics.YOLO(...).train()`
run uses (see the note on `DLYOLODetectionModel` in `dlyolo/model.py` for
why that can't be done transparently). Use `dlyolo.DLYOLO(...)` instead of
`ultralytics.YOLO(...)` to train with this loss.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.tal import bbox2dist

__all__ = ["WIoULoss", "BboxLossWIoU", "WIoUDetectionLoss"]


class WIoULoss:
    """Wise-IoU v3 loss term (replaces `bbox_iou(..., CIoU=True)` inside `BboxLoss`).

    L_WIoUv1 = R_WIoU * L_IoU, where R_WIoU is a distance-based attention
    term (detached from autograd, per the original paper, so it scales the
    gradient of L_IoU without contributing a gradient path of its own).
    beta = L_IoU / EMA(L_IoU) measures anchor quality relative to the batch
    average; the non-monotonic focusing coefficient
    r = beta / (delta * alpha^(beta - delta)) then up-weights medium-quality
    anchors and suppresses both very easy and very poor ones.
    L_WIoUv3 = r * L_WIoUv1.
    """

    def __init__(self, alpha: float = 1.9, delta: float = 3.0, momentum: float = 0.9995):
        self.alpha = alpha
        self.delta = delta
        self.momentum = momentum
        self.iou_mean: torch.Tensor | None = None  # running mean of L_IoU, lazily initialized on first batch

    def __call__(self, pred_bboxes: torch.Tensor, target_bboxes: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
        """`pred_bboxes`, `target_bboxes`: (N, 4) xyxy. Returns per-box WIoU-v3 loss, shape (N, 1)."""
        b1_x1, b1_y1, b1_x2, b1_y2 = pred_bboxes.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = target_bboxes.chunk(4, -1)
        w1, h1 = (b1_x2 - b1_x1).clamp_(min=eps), (b1_y2 - b1_y1).clamp_(min=eps)
        w2, h2 = (b2_x2 - b2_x1).clamp_(min=eps), (b2_y2 - b2_y1).clamp_(min=eps)

        inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp_(0) * (
            b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)
        ).clamp_(0)
        union = w1 * h1 + w2 * h2 - inter + eps
        l_iou = 1.0 - inter / union

        cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
        ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)
        cx1, cy1 = (b1_x1 + b1_x2) / 2, (b1_y1 + b1_y2) / 2
        cx2, cy2 = (b2_x1 + b2_x2) / 2, (b2_y1 + b2_y2) / 2
        with torch.no_grad():
            r_wiou = torch.exp(((cx2 - cx1) ** 2 + (cy2 - cy1) ** 2) / (cw**2 + ch**2 + eps).clamp_(min=eps))
        l_wiou_v1 = r_wiou * l_iou

        with torch.no_grad():
            iou_mean = self._update_mean(l_iou)
            beta = l_iou / (iou_mean + eps)
            r = beta / (self.delta * self.alpha ** (beta - self.delta))

        return r * l_wiou_v1

    def _update_mean(self, l_iou: torch.Tensor) -> torch.Tensor:
        batch_mean = l_iou.mean().detach()
        if self.iou_mean is None:
            self.iou_mean = batch_mean
        else:
            self.iou_mean = self.momentum * self.iou_mean + (1 - self.momentum) * batch_mean
        # A near-zero running mean (e.g. an early batch of only easy/duplicate
        # anchors) would make beta = l_iou / iou_mean blow up and collapse
        # alpha**(beta-delta) to +/-inf, silently zeroing r for every anchor in
        # the *next* batch regardless of its actual quality. Floor it so beta
        # stays a meaningful "times worse than average" ratio.
        return self.iou_mean.clamp(min=1e-2)


class BboxLossWIoU(BboxLoss):
    """`ultralytics.utils.loss.BboxLoss` with its IoU term replaced by WIoU v3."""

    def __init__(self, reg_max: int = 16, alpha: float = 1.9, delta: float = 3.0, momentum: float = 0.9995):
        super().__init__(reg_max)
        self.wiou = WIoULoss(alpha, delta, momentum)

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        imgsz: torch.Tensor,
        stride: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        loss_iou = (self.wiou(pred_bboxes[fg_mask], target_bboxes[fg_mask]) * weight).sum() / target_scores_sum

        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            target_ltrb = bbox2dist(anchor_points, target_bboxes)
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2] /= imgsz[1]
            target_ltrb[..., 1::2] /= imgsz[0]
            pred_dist = pred_dist * stride
            pred_dist[..., 0::2] /= imgsz[1]
            pred_dist[..., 1::2] /= imgsz[0]
            loss_dfl = (
                F.l1_loss(pred_dist[fg_mask], target_ltrb[fg_mask], reduction="none").mean(-1, keepdim=True) * weight
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum

        return loss_iou, loss_dfl


class WIoUDetectionLoss(v8DetectionLoss):
    """`v8DetectionLoss` with `BboxLossWIoU` instead of the stock CIoU-based `BboxLoss`."""

    def __init__(
        self,
        model: nn.Module,
        tal_topk: int = 10,
        tal_topk2: int | None = None,
        wiou_alpha: float = 1.9,
        wiou_delta: float = 3.0,
        wiou_momentum: float = 0.9995,
    ):
        super().__init__(model, tal_topk, tal_topk2)
        self.bbox_loss = BboxLossWIoU(self.reg_max, wiou_alpha, wiou_delta, wiou_momentum).to(self.device)
