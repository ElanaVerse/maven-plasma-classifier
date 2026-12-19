#!/usr/bin/env python3
"""Instantiate the untrained model architectures and print parameter counts."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from maven_plasma_classifier.models import build_model


def count_parameters(model: torch.nn.Module) -> int:
    return sum(int(p.numel()) for p in model.parameters())


def main() -> None:
    configs = [
        ("mlp", (2, 48)),
        ("cnn2d", (2, 50, 48)),
        ("mlp_window50", (2, 50, 48)),
    ]
    for arch, shape in configs:
        model = build_model(arch, num_classes=3)
        x = torch.zeros(*shape)
        with torch.no_grad():
            y = model(x)
        print(f"{arch:12s} params={count_parameters(model):8d} input={shape} logits={tuple(y['logits'].shape)}")


if __name__ == "__main__":
    main()
