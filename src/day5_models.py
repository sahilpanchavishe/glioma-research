"""Matched Day 5 temporal arms. The arms differ only in how earlier visits enter.

current          same network, history always absent (same parameters as convgru)
early            Day 4 B2 idea: latest earlier visit concatenated at the input
convgru          standard ConvGRU memory at the bottleneck, no timing
convgru_dt_input control: elapsed time is an extra gate input, unconstrained effect
dt_convgru       proposed: memory multiplied by exp(-rate * log(1 + days/unit)) before each update
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from preprocessing import ConvBlock, TinyUNet

ARMS = ("current", "early", "convgru", "convgru_dt_input", "dt_convgru")
USES_TIME = ("convgru_dt_input", "dt_convgru")


class ConvGRUCell(torch.nn.Module):
    def __init__(self, channels, time_input=False):
        super().__init__()
        extra = 1 if time_input else 0
        self.time_input = time_input
        self.gates = torch.nn.Conv2d(2*channels+extra, 2*channels, 3, padding=1)
        self.candidate = torch.nn.Conv2d(2*channels+extra, channels, 3, padding=1)

    def forward(self, x, h, log_time):
        extra = [log_time[:, None, None, None].expand(-1, 1, *x.shape[-2:])] if self.time_input else []
        z, r = torch.sigmoid(self.gates(torch.cat([x, h]+extra, 1))).chunk(2, 1)
        new = torch.tanh(self.candidate(torch.cat([x, r*h]+extra, 1)))
        return (1-z)*h+z*new


class TemporalUNet(torch.nn.Module):
    def __init__(self, arm, classes=5, base=8, unit_days=30.0):
        super().__init__()
        if arm not in ("current", "convgru", "convgru_dt_input", "dt_convgru"):
            raise ValueError(arm)
        self.arm, self.unit = arm, float(unit_days)
        self.enc1, self.enc2, self.bottom = ConvBlock(12, base), ConvBlock(base, 2*base), ConvBlock(2*base, 4*base)
        self.pool = torch.nn.MaxPool2d(2)
        self.cell = ConvGRUCell(4*base, time_input=arm == "convgru_dt_input")
        if arm == "dt_convgru":
            self.raw_rate = torch.nn.Parameter(torch.full((4*base,), -2.0))  # softplus -> 0.127
        self.up2 = torch.nn.ConvTranspose2d(4*base, 2*base, 2, stride=2)
        self.dec2 = ConvBlock(4*base, 2*base)
        self.up1 = torch.nn.ConvTranspose2d(2*base, base, 2, stride=2)
        self.dec1 = ConvBlock(2*base, base)
        self.head = torch.nn.Conv2d(base, classes, 1)

    def encode(self, x):
        a = self.enc1(x)
        b = self.enc2(self.pool(a))
        return a, b, self.bottom(self.pool(b))

    def decay(self, days):
        """Per-channel retention in (0, 1]; 1 at zero days and never increasing with time."""
        return torch.exp(-F.softplus(self.raw_rate)[None]*torch.log1p(days/self.unit)[:, None])

    def forward(self, images, days, present):
        batch, visits = images.shape[:2]
        if self.arm == "current":
            images, present, days = images[:, -1:], present[:, :0], days[:, :0]
            visits = 1
        a, b, c = self.encode(images.reshape(batch*visits, *images.shape[2:]))
        c = c.reshape(batch, visits, *c.shape[1:])
        h = torch.zeros_like(c[:, 0])
        elapsed = days.new_zeros(batch)
        for k in range(visits):
            here = present[:, k] if k < visits-1 else torch.ones_like(elapsed)
            if self.arm == "dt_convgru":
                h_in = h*self.decay(elapsed)[:, :, None, None]
            else:
                h_in = h
            updated = self.cell(c[:, k], h_in, torch.log1p(elapsed/self.unit))
            keep = here[:, None, None, None]
            h = keep*updated+(1-keep)*h  # padded slots leave memory untouched
            if k < visits-1:
                elapsed = days[:, k]*here
        a = a.reshape(batch, visits, *a.shape[1:])[:, -1]
        b = b.reshape(batch, visits, *b.shape[1:])[:, -1]
        d = self.dec2(torch.cat((self.up2(h), b), 1))
        return self.head(self.dec1(torch.cat((self.up1(d), a), 1)))


class EarlyFusion(torch.nn.Module):
    """Uses only the latest earlier visit; zeros when there is none."""

    def __init__(self, classes=5, base=8):
        super().__init__()
        self.net = TinyUNet(input_channels=24, classes=classes, base=base)

    def forward(self, images, days, present):
        previous = images[:, -2] if images.shape[1] > 1 else torch.zeros_like(images[:, -1])
        return self.net(torch.cat((previous, images[:, -1]), 1))


class CurrentTiny(torch.nn.Module):
    """The exact Day 4 B1 network, used in the collapse diagnosis."""

    def __init__(self, classes=5, base=8):
        super().__init__()
        self.net = TinyUNet(input_channels=12, classes=classes, base=base)

    def forward(self, images, days, present):
        return self.net(images[:, -1])


def build(arm, config):
    base = config["base_width"]
    if arm == "b1_day4":
        return CurrentTiny(base=base)
    if arm == "early":
        return EarlyFusion(base=base)
    return TemporalUNet(arm, base=base, unit_days=config["temporal"]["elapsed_unit_days"])
