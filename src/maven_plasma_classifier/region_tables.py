"""Convert point predictions into contiguous region intervals."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np

from .preprocess import CLASS_NAMES


ID_RE = re.compile(r"^(\d{8})_(\d+)$")


def matlab_datenum_to_datetime(value: float) -> datetime:
    ordinal = int(value)
    frac = float(value) % 1.0
    return datetime.fromordinal(ordinal) + timedelta(days=frac) - timedelta(days=366)


def format_time(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d/%H:%M:%S")


def parse_ids(ids: Iterable[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    days = []
    frames = []
    ok = []
    for raw in ids:
        match = ID_RE.match(str(raw).strip())
        if match is None:
            days.append("")
            frames.append(-1)
            ok.append(False)
        else:
            days.append(match.group(1))
            frames.append(int(match.group(2)))
            ok.append(True)
    return np.asarray(days, dtype=object), np.asarray(frames, dtype=np.int64), np.asarray(ok, dtype=bool)


def write_region_lists(
    *,
    ids: np.ndarray,
    pred: np.ndarray,
    out_dir: str | Path,
    time_center: np.ndarray | None = None,
    cadence_sec: float = 30.0,
) -> Dict[str, Dict[str, int]]:
    """Write one text file per region with start/end/duration intervals."""

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ids = np.asarray(ids).astype(str)
    pred = np.asarray(pred, dtype=np.int64).reshape(-1)
    if ids.shape[0] != pred.shape[0]:
        raise RuntimeError("ID and pred lengths differ")
    if time_center is not None:
        time_center = np.asarray(time_center, dtype=np.float64).reshape(-1)
        if time_center.shape[0] != pred.shape[0]:
            raise RuntimeError("time_center and pred lengths differ")

    days, frames, ok = parse_ids(ids)
    ids = ids[ok]
    pred = pred[ok]
    days = days[ok]
    frames = frames[ok]
    if time_center is not None:
        time_center = time_center[ok]

    handles = {name: open(out / f"{name}_list.txt", "w", encoding="utf-8") for name in CLASS_NAMES}
    stats = {name: {"rows": 0, "fragments": 0} for name in CLASS_NAMES}
    global_index = {name: 0 for name in CLASS_NAMES}

    try:
        for day in sorted(set(days.tolist())):
            mask = days == day
            frame_day = frames[mask]
            pred_day = pred[mask]
            t_day = time_center[mask] if time_center is not None else None
            order = np.argsort(frame_day)
            frame_day = frame_day[order]
            pred_day = pred_day[order]
            if t_day is not None:
                t_day = t_day[order]

            frame_break = np.r_[True, np.diff(frame_day) > 1]
            for class_id, name in enumerate(CLASS_NAMES):
                is_region = pred_day == class_id
                stats[name]["rows"] += int(is_region.sum())
                starts = np.where(is_region & np.r_[True, (~is_region[:-1]) | frame_break[1:]])[0]
                ends = np.where(is_region & np.r_[(~is_region[1:]) | frame_break[1:], True])[0]
                stats[name]["fragments"] += int(starts.size)
                for start, end in zip(starts, ends):
                    if t_day is not None:
                        t1 = matlab_datenum_to_datetime(float(t_day[start]))
                        t2 = matlab_datenum_to_datetime(float(t_day[end]))
                    else:
                        base = datetime.strptime(str(day), "%Y%m%d")
                        t1 = base + timedelta(seconds=float(frame_day[start]) * cadence_sec)
                        t2 = base + timedelta(seconds=float(frame_day[end]) * cadence_sec)
                    hours = (t2 - t1).total_seconds() / 3600.0
                    handles[name].write(
                        f"{global_index[name]:6d} {format_time(t1)} {format_time(t2)} {hours:8.4f}\n"
                    )
                    global_index[name] += 1
    finally:
        for handle in handles.values():
            handle.close()

    return stats
