"""Checkpoint loading and inference helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .models import build_model
from .preprocess import PreprocessConfig, preprocess_mat_file


class ArrayDataset(Dataset):
    def __init__(self, x: np.ndarray) -> None:
        self.x = np.asarray(x)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.from_numpy(np.asarray(self.x[idx]).copy()).float()


def extract_state_dict(obj) -> Dict[str, torch.Tensor]:
    if isinstance(obj, dict):
        for key in ("model_state", "state_dict", "model_state_dict", "model", "net", "network"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
        if any(torch.is_tensor(v) for v in obj.values()):
            return obj
    raise RuntimeError("Cannot extract a PyTorch state_dict from checkpoint")


def load_checkpoint_model(
    checkpoint: str | Path,
    *,
    arch: str = "cnn2d",
    device: str | torch.device = "cpu",
    num_classes: Optional[int] = None,
) -> torch.nn.Module:
    path = Path(checkpoint)
    dev = torch.device(device)
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        ckpt = torch.load(path, map_location="cpu")

    if num_classes is None:
        if isinstance(ckpt, dict) and "num_classes" in ckpt:
            num_classes = int(ckpt["num_classes"])
        else:
            num_classes = 3

    model = build_model(arch, num_classes=int(num_classes))
    state_dict = extract_state_dict(ckpt)
    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.to(dev)
    model.eval()
    return model


def _select_input(preprocessed: Dict[str, np.ndarray], arch: str) -> np.ndarray:
    key = arch.lower().replace("-", "_")
    if key in ("cnn", "cnn2d", "mlp_window", "mlp_window50", "mlp_50x48"):
        return preprocessed["spec_window"]
    if key in ("mlp", "mlp_baseline"):
        return preprocessed["spec_center"]
    raise ValueError(f"Unknown architecture: {arch}")


@torch.no_grad()
def predict_array(
    model: torch.nn.Module,
    x: np.ndarray,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 1024,
    num_workers: int = 0,
) -> Dict[str, np.ndarray]:
    dev = torch.device(device)
    loader = DataLoader(
        ArrayDataset(x),
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=(dev.type == "cuda"),
        drop_last=False,
    )

    logits_all = []
    for batch in loader:
        batch = batch.to(dev, non_blocking=True)
        out = model(batch)
        logits = out["logits"] if isinstance(out, dict) else out
        logits_all.append(logits.detach().cpu())
    logits = torch.cat(logits_all, dim=0)
    probs = torch.softmax(logits, dim=1).numpy().astype(np.float32)
    pred = np.argmax(probs, axis=1).astype(np.int64)
    return {"logits": logits.numpy().astype(np.float32), "probs": probs, "pred": pred}


def predict_mat_file(
    mat_path: str | Path,
    *,
    checkpoint: str | Path,
    arch: str = "cnn2d",
    device: str | torch.device = "cpu",
    batch_size: int = 1024,
    num_workers: int = 0,
    preprocess_config: Optional[PreprocessConfig] = None,
) -> Dict[str, np.ndarray]:
    prep = preprocess_mat_file(mat_path, config=preprocess_config)
    model = load_checkpoint_model(checkpoint, arch=arch, device=device)
    pred = predict_array(
        model,
        _select_input(prep, arch),
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    out = {
        "ID": prep["ID"],
        "center_index": prep["center_index"],
        "probs": pred["probs"],
        "pred": pred["pred"],
    }
    if "time_center" in prep:
        out["time_center"] = prep["time_center"]
    return out
