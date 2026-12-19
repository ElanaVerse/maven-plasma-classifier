"""Neural-network architectures used by the MAVEN plasma classifier.

The module intentionally contains only model definitions. Calling
``build_model`` returns a randomly initialized network unless a checkpoint is
loaded separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _softmax_probs(logits: torch.Tensor, dim: int = 1) -> torch.Tensor:
    return F.softmax(logits, dim=dim)


def _activation(name: str) -> nn.Module:
    name = (name or "relu").lower()
    if name == "gelu":
        return nn.GELU()
    return nn.ReLU(inplace=True)


def _norm2d(kind: str, channels: int) -> nn.Module:
    kind = (kind or "batch").lower()
    if kind in ("batch", "bn", "batchnorm"):
        return nn.BatchNorm2d(channels)
    if kind in ("group", "gn", "groupnorm"):
        groups = 8 if channels >= 64 else 4 if channels >= 32 else 2
        return nn.GroupNorm(groups, channels)
    raise ValueError(f"Unknown normalization: {kind}")


class ConvBlock(nn.Module):
    def __init__(
        self,
        c_in: int,
        c_out: int,
        *,
        kernel_size: int = 3,
        norm: str = "batch",
        act: str = "relu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        padding = (int(kernel_size) - 1) // 2
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=kernel_size, padding=padding, bias=False)
        self.norm = _norm2d(norm, c_out)
        self.act = _activation(act)
        self.drop = nn.Dropout2d(dropout) if dropout and dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.norm(self.conv(x))))


class ResidualBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int = 3,
        norm: str = "batch",
        act: str = "relu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.b1 = ConvBlock(
            channels,
            channels,
            kernel_size=kernel_size,
            norm=norm,
            act=act,
            dropout=dropout,
        )
        self.b2 = ConvBlock(
            channels,
            channels,
            kernel_size=kernel_size,
            norm=norm,
            act=act,
            dropout=0.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.b2(self.b1(x))


@dataclass
class CNN2DConfig:
    num_classes: int = 3
    in_channels: int = 1
    channels: Tuple[int, int, int] = (16, 32, 64)
    blocks_per_stage: int = 2
    kernel_size: int = 3
    norm: Literal["batch", "group"] = "batch"
    act: Literal["relu", "gelu"] = "relu"
    dropout: float = 0.1
    use_intermediate_pool: bool = False
    pool_kernel: Tuple[int, int] = (2, 2)


class CNN2DClassifier(nn.Module):
    """2D CNN for a time-energy matrix.

    Expected input shape is ``(N, 50, 48)`` or ``(N, 1, 50, 48)``.
    """

    def __init__(self, cfg: CNN2DConfig) -> None:
        super().__init__()
        self.cfg = cfg

        c_in = int(cfg.in_channels)
        layers = []
        for stage_idx, c_out in enumerate(cfg.channels):
            layers.append(
                ConvBlock(
                    c_in,
                    c_out,
                    kernel_size=cfg.kernel_size,
                    norm=cfg.norm,
                    act=cfg.act,
                    dropout=cfg.dropout,
                )
            )
            for _ in range(max(0, int(cfg.blocks_per_stage) - 1)):
                layers.append(
                    ResidualBlock(
                        c_out,
                        kernel_size=cfg.kernel_size,
                        norm=cfg.norm,
                        act=cfg.act,
                        dropout=cfg.dropout,
                    )
                )
            if cfg.use_intermediate_pool and stage_idx < len(cfg.channels) - 1:
                layers.append(nn.MaxPool2d(kernel_size=cfg.pool_kernel))
            c_in = c_out

        self.backbone = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(cfg.channels[-1], cfg.num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if x.dim() != 4:
            raise RuntimeError(f"Expected input shape (N,W,48) or (N,1,W,48), got {tuple(x.shape)}")

        feat = self.backbone(x)
        feat = self.gap(feat).flatten(1)
        logits = self.head(feat)
        return {"logits": logits, "probs": _softmax_probs(logits)}


@dataclass
class MLPConfig:
    input_dim: int = 48
    num_classes: int = 3
    hidden_dims: Tuple[int, int] = (256, 128)
    dropout: float = 0.1
    activation: str = "relu"
    batchnorm: bool = True


class MLPClassifier(nn.Module):
    """MLP baseline.

    For the original MLP, use ``input_dim=48`` and pass ``(N,48)`` spectra.
    For MLP-window50, use ``input_dim=2400`` and pass ``(N,50,48)``; the
    window is flattened inside ``forward``.
    """

    def __init__(self, cfg: MLPConfig) -> None:
        super().__init__()
        self.cfg = cfg

        layers = []
        in_dim = int(cfg.input_dim)
        for hidden_dim in cfg.hidden_dims:
            layers.append(nn.Linear(in_dim, int(hidden_dim)))
            if cfg.batchnorm:
                layers.append(nn.BatchNorm1d(int(hidden_dim)))
            layers.append(nn.GELU() if cfg.activation.lower() == "gelu" else nn.ReLU())
            if cfg.dropout and cfg.dropout > 0:
                layers.append(nn.Dropout(float(cfg.dropout)))
            in_dim = int(hidden_dim)

        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, int(cfg.num_classes))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x.dim() == 3:
            if x.size(1) == 1:
                x = x.squeeze(1)
            else:
                x = x.reshape(x.size(0), -1)
        elif x.dim() > 3:
            x = x.reshape(x.size(0), -1)

        logits = self.head(self.backbone(x))
        return {"logits": logits, "probs": torch.softmax(logits, dim=-1)}


def build_model(
    arch: str,
    *,
    num_classes: int = 3,
    input_dim: Optional[int] = None,
    window: int = 50,
    energy_channels: int = 48,
) -> nn.Module:
    """Build an untrained classifier.

    Parameters
    ----------
    arch:
        ``cnn2d``, ``mlp``, or ``mlp_window50``.
    num_classes:
        Number of output classes. The public checkpoint uses three classes:
        SW, MSH, and MSP.
    input_dim:
        Optional MLP input dimension. If omitted, it is inferred from ``arch``.
    """

    key = arch.lower().replace("-", "_")
    if key in ("cnn", "cnn2d"):
        return CNN2DClassifier(CNN2DConfig(num_classes=int(num_classes)))
    if key in ("mlp", "mlp_baseline"):
        return MLPClassifier(
            MLPConfig(
                input_dim=int(input_dim or energy_channels),
                num_classes=int(num_classes),
            )
        )
    if key in ("mlp_window", "mlp_window50", "mlp_50x48"):
        return MLPClassifier(
            MLPConfig(
                input_dim=int(input_dim or (window * energy_channels)),
                num_classes=int(num_classes),
            )
        )
    raise ValueError(f"Unknown architecture: {arch}")
