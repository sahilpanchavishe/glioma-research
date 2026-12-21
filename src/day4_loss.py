"""Locked Day 4 bounded class-weighted Dice plus cross-entropy loss."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def dice_ce_loss(logits: torch.Tensor, target: torch.Tensor, weights=(0.2, 1., 1., 1., 1.)):
    if logits.ndim != 4 or logits.shape[1] != 5 or target.shape != (logits.shape[0], *logits.shape[-2:]):
        raise ValueError("invalid logits/target shape")
    if target.min() < 0 or target.max() > 4:
        raise ValueError("unexpected class")
    if len(weights) != 5 or min(weights) <= 0 or max(weights)/min(weights) > 5.0001:
        raise ValueError("class weights exceed locked 5:1 bound")
    w = torch.tensor(weights, dtype=logits.dtype, device=logits.device)
    ce = F.cross_entropy(logits, target, weight=w)
    probs = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(target, 5).permute(0, 3, 1, 2)
    terms = []
    for label in (1, 2, 3, 4):
        if one_hot[:, label].sum() > 0:
            intersection = (probs[:, label]*one_hot[:, label]).sum()
            denominator = probs[:, label].sum()+one_hot[:, label].sum()
            terms.append((2*intersection+1e-5)/(denominator+1e-5))
    dice = 1-torch.stack(terms).mean() if terms else logits.new_tensor(0.)
    loss = 0.5*ce + 0.5*dice
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
    return loss
