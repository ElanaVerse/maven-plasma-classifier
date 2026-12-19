#!/usr/bin/env python3
"""Run plasma-region classification for one MAVEN-style MATLAB file."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib_cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
(ROOT / ".matplotlib_cache").mkdir(parents=True, exist_ok=True)
(ROOT / ".cache").mkdir(parents=True, exist_ok=True)

from maven_plasma_classifier.inference import load_checkpoint_model, predict_array
from maven_plasma_classifier.plotting import plot_classification
from maven_plasma_classifier.preprocess import CLASS_NAMES, PreprocessConfig, preprocess_mat_file
from maven_plasma_classifier.region_tables import write_region_lists


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def select_input(prep: dict, arch: str) -> np.ndarray:
    key = arch.lower().replace("-", "_")
    if key in ("cnn", "cnn2d", "mlp_window", "mlp_window50", "mlp_50x48"):
        return prep["spec_window"]
    if key in ("mlp", "mlp_baseline"):
        return prep["spec_center"]
    raise ValueError(f"Unknown architecture: {arch}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input MATLAB file with ion_spec and optional time/Bxyz.")
    ap.add_argument("--checkpoint", required=True, help="PyTorch checkpoint.")
    ap.add_argument("--arch", default="cnn2d", choices=["cnn2d", "mlp", "mlp_window50"])
    ap.add_argument("--output-dir", default="outputs")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="cuda", help="cuda or cpu. Falls back to CPU if CUDA is unavailable.")
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-gap-sec", type=float, default=40.0)
    ap.add_argument("--threshold", type=float, default=1e4)
    ap.add_argument("--up-threshold", type=float, default=1e7)
    args = ap.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    input_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem.replace("_demo", "")

    cfg = PreprocessConfig(
        window=int(args.window),
        stride=int(args.stride),
        max_gap_sec=float(args.max_gap_sec),
        threshold=float(args.threshold),
        up_threshold=float(args.up_threshold),
    )
    prep = preprocess_mat_file(input_path, config=cfg)
    model = load_checkpoint_model(args.checkpoint, arch=args.arch, device=device)
    pred_out = predict_array(
        model,
        select_input(prep, args.arch),
        device=device,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
    )

    result = {
        "ID": prep["ID"],
        "center_index": prep["center_index"],
        "probs": pred_out["probs"],
        "pred": pred_out["pred"].astype(np.int32),
    }
    if "time_center" in prep:
        result["time_center"] = prep["time_center"]

    npz_path = out_dir / f"{stem}_{args.arch}_predictions.npz"
    mat_path = out_dir / f"{stem}_{args.arch}_predictions.mat"
    png_path = out_dir / f"{stem}_{args.arch}_classification.png"
    region_dir = out_dir / f"{stem}_{args.arch}_region_lists"

    np.savez(npz_path, **result)
    sio.savemat(
        mat_path,
        {
            "ID": result["ID"].astype(str),
            "time_center": result.get("time_center", np.asarray([], dtype=np.float64)),
            "probs": result["probs"],
            "pred": result["pred"],
            "center_index": result["center_index"],
        },
    )
    plot_classification(
        raw_spec_sorted=prep["raw_spec_sorted"],
        center_index=prep["center_index"],
        pred=result["pred"],
        probs=result["probs"],
        time_sorted=prep.get("time_sorted"),
        out_png=png_path,
        title=f"{stem} {args.arch} plasma-region classification",
    )
    stats = write_region_lists(
        ids=result["ID"],
        pred=result["pred"],
        time_center=result.get("time_center"),
        out_dir=region_dir,
    )

    summary = {
        "input": str(input_path),
        "checkpoint": str(Path(args.checkpoint)),
        "arch": args.arch,
        "device": device,
        "class_mapping": {str(i): name for i, name in enumerate(CLASS_NAMES)},
        "n_samples": int(result["pred"].shape[0]),
        "prediction_counts": {
            CLASS_NAMES[i]: int((result["pred"] == i).sum()) for i in range(len(CLASS_NAMES))
        },
        "outputs": {
            "npz": str(npz_path),
            "mat": str(mat_path),
            "figure": str(png_path),
            "region_lists": str(region_dir),
        },
        "region_stats": stats,
    }
    save_json(summary, out_dir / f"{stem}_{args.arch}_summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
