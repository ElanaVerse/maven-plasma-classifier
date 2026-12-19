"""Preprocess one MAVEN-style MATLAB file for classifier inference."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.io as sio


CLASS_NAMES = ("SW", "MSH", "MSP")

ENERGY_EV = np.asarray(
    [
        23244.7871,
        20114.4707,
        17405.7070,
        15061.7227,
        13033.3994,
        11278.2246,
        9759.4141,
        8445.1387,
        7307.8535,
        6323.7236,
        5472.1240,
        4735.2070,
        4097.5283,
        3545.7246,
        3068.2310,
        2655.0400,
        2297.4924,
        1988.0950,
        1720.3633,
        1488.6863,
        1288.2087,
        1114.7290,
        964.6112,
        834.7095,
        722.3013,
        625.0308,
        540.8594,
        468.0233,
        404.9958,
        350.4560,
        303.2610,
        262.4216,
        227.0820,
        196.5014,
        170.0391,
        147.1403,
        127.3253,
        110.1787,
        95.3412,
        82.5019,
        71.3916,
        61.7774,
        53.4580,
        46.2590,
        40.0294,
        34.6387,
        29.9740,
        25.9375,
    ],
    dtype=np.float64,
)


DATE_RE = re.compile(r"(\d{8})")


@dataclass
class PreprocessConfig:
    window: int = 50
    stride: int = 1
    max_gap_sec: float = 40.0
    spec_key: str = "ion_spec"
    b_key: str = "Bxyz"
    time_key: str = "time"
    threshold: float = 1.0e4
    up_threshold: float = 1.0e7


def infer_date_code(path: Path, explicit_date: Optional[str] = None) -> str:
    if explicit_date:
        return explicit_date
    match = DATE_RE.search(path.name)
    if match:
        return match.group(1)
    return "00000000"


def _load_required_array(mat: Dict, key: str, path: Path) -> np.ndarray:
    if key not in mat:
        public_keys = [k for k in mat.keys() if not k.startswith("__")]
        raise KeyError(f"Missing key '{key}' in {path}. Available keys: {public_keys}")
    return np.asarray(mat[key])


def _sort_by_time(
    spec: np.ndarray,
    b: Optional[np.ndarray],
    time: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
    n = int(spec.shape[0])
    order = np.arange(n, dtype=np.int64)
    if time is not None:
        time = np.asarray(time).reshape(-1).astype(np.float64)
        if time.shape[0] != n:
            raise RuntimeError(f"time length {time.shape[0]} does not match spectra length {n}")
        order = np.argsort(time)
        time = time[order]
    spec = spec[order]
    if b is not None:
        b = b[order]
    return spec, b, time, order


def _iter_window_slices(time_center_source: Optional[np.ndarray], n: int, cfg: PreprocessConfig):
    half = int(cfg.window) // 2
    if time_center_source is None:
        segments = [np.arange(n, dtype=np.int64)]
    else:
        t_abs = np.asarray(time_center_source, dtype=np.float64) * 86400.0
        cuts = np.where(np.diff(t_abs) > float(cfg.max_gap_sec))[0] + 1
        segments = np.split(np.arange(n, dtype=np.int64), cuts)

    for seg in segments:
        if seg.size < int(cfg.window):
            continue
        for start in range(0, seg.size - int(cfg.window) + 1, int(cfg.stride)):
            sl = seg[start : start + int(cfg.window)]
            center = int(sl[half])
            yield center, sl


def preprocess_mat_file(
    mat_path: str | Path,
    *,
    date_code: Optional[str] = None,
    config: Optional[PreprocessConfig] = None,
) -> Dict[str, np.ndarray]:
    """Load and preprocess one day of spectra.

    The input MATLAB file must contain ``ion_spec`` with shape ``(T,48)``.
    ``time`` is recommended and is preserved as MATLAB datenum in the output.
    ``Bxyz`` is optional for inference; it is carried through only when present.
    """

    path = Path(mat_path)
    cfg = config or PreprocessConfig()
    mat = sio.loadmat(path)

    spec_raw = _load_required_array(mat, cfg.spec_key, path).astype(np.float32)
    if spec_raw.ndim != 2 or spec_raw.shape[1] != 48:
        raise RuntimeError(f"Expected {cfg.spec_key} shape (T,48), got {spec_raw.shape}")

    b_raw = None
    if cfg.b_key in mat:
        b_raw = np.asarray(mat[cfg.b_key], dtype=np.float32)
        if b_raw.shape[0] != spec_raw.shape[0]:
            raise RuntimeError(f"{cfg.b_key} length does not match {cfg.spec_key}")

    time_raw = None
    if cfg.time_key in mat:
        time_raw = np.asarray(mat[cfg.time_key]).reshape(-1).astype(np.float64)

    spec_raw, b_raw, time_raw, sorted_index = _sort_by_time(spec_raw, b_raw, time_raw)

    spec_log = np.maximum(spec_raw, float(cfg.threshold))
    spec_log = np.minimum(spec_log, float(cfg.up_threshold))
    spec_log = np.log10(np.clip(spec_log, 1e-12, None)).astype(np.float32)

    date = infer_date_code(path, date_code)
    ids = []
    centers = []
    windows = []
    center_spec = []
    center_b = []
    center_time = []

    for center, sl in _iter_window_slices(time_raw, spec_log.shape[0], cfg):
        ids.append(f"{date}_{center:06d}")
        centers.append(center)
        windows.append(spec_log[sl, :])
        center_spec.append(spec_log[center, :])
        if b_raw is not None:
            center_b.append(b_raw[center, :])
        if time_raw is not None:
            center_time.append(time_raw[center])

    if not windows:
        raise RuntimeError(f"No valid windows found in {path}; try a smaller window or gap threshold.")

    out = {
        "spec_window": np.stack(windows, axis=0).astype(np.float32),
        "spec_center": np.stack(center_spec, axis=0).astype(np.float32),
        "ID": np.asarray(ids, dtype="<U32"),
        "center_index": np.asarray(centers, dtype=np.int64),
        "sorted_index": sorted_index.astype(np.int64),
        "energy_eV": ENERGY_EV.copy(),
        "raw_spec_sorted": spec_raw.astype(np.float32),
    }
    if center_b:
        out["B_center"] = np.stack(center_b, axis=0).astype(np.float32)
    if center_time:
        out["time_center"] = np.asarray(center_time, dtype=np.float64)
        out["time_sorted"] = np.asarray(time_raw, dtype=np.float64)
    return out
