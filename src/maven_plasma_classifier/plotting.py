"""Plotting helpers for one-day inference output."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from .preprocess import CLASS_NAMES, ENERGY_EV


REGION_LINE_COLORS = {
    "SW": "#d73027",
    "MSH": "#fdae61",
    "MSP": "#4575b4",
    "UNK": "#f7f7f7",
}
REGION_FILL_COLORS = {
    "SW": "#e88982",
    "MSH": "#f6c89a",
    "MSP": "#86a9d8",
    "UNK": "#f7f7f7",
}
REGION_CMAP = ListedColormap([REGION_FILL_COLORS[name] for name in CLASS_NAMES])
REGION_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], REGION_CMAP.N)


def matlab_datenum_to_datetime(values: np.ndarray) -> np.ndarray:
    out = []
    for value in np.asarray(values, dtype=np.float64).reshape(-1):
        ordinal = int(value)
        frac = float(value) % 1.0
        out.append(datetime.fromordinal(ordinal) + timedelta(days=frac) - timedelta(days=366))
    return np.asarray(out, dtype=object)


def plot_classification(
    *,
    raw_spec_sorted: np.ndarray,
    center_index: np.ndarray,
    pred: np.ndarray,
    probs: np.ndarray,
    out_png: str | Path,
    time_sorted: Optional[np.ndarray] = None,
    title: Optional[str] = None,
) -> None:
    """Save a one-day spectrogram plus predicted classes/probabilities."""

    raw = np.asarray(raw_spec_sorted, dtype=np.float32)
    log_spec = np.log10(np.clip(raw, 1.0, None))
    center_index = np.asarray(center_index, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float32)

    if time_sorted is not None:
        x_full = matlab_datenum_to_datetime(np.asarray(time_sorted))
        x_center = x_full[center_index]
        use_dates = True
    else:
        x_full = np.arange(raw.shape[0])
        x_center = center_index
        use_dates = False

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10.8, 7.6),
        dpi=180,
        sharex=True,
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.075, right=0.88, bottom=0.09, top=0.96, hspace=0.18)
    ax_spec, ax_prob, ax_pred = axes

    y = ENERGY_EV
    order = np.argsort(y)
    mesh = ax_spec.pcolormesh(
        x_full,
        y[order],
        log_spec[:, order].T,
        shading="auto",
        cmap="jet",
    )
    ax_spec.set_yscale("log")
    ax_spec.set_ylabel("Ion Energy")
    ax_spec.set_title("Ion Spectra", fontsize=9, pad=3)
    spec_pos = ax_spec.get_position()
    cax = fig.add_axes([0.895, spec_pos.y0, 0.016, spec_pos.height])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label("log10 intensity", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    for class_id, name in enumerate(CLASS_NAMES):
        color = REGION_FILL_COLORS[name]
        for start, end in _prediction_segments(x_center, pred == class_id):
            ax_prob.axvspan(start, end, color=color, alpha=0.23, linewidth=0)
    for idx, name in enumerate(CLASS_NAMES):
        ax_prob.plot(x_center, probs[:, idx], linewidth=1.0, color=REGION_LINE_COLORS[name], label=name)
    ax_prob.set_ylim(-0.02, 1.02)
    ax_prob.set_ylabel("P")
    ax_prob.set_title("CNN Probability", fontsize=9, pad=3)
    ax_prob.legend(loc="upper right", frameon=True, fontsize=8)

    _plot_prediction_strip(ax_pred, x_center, pred)
    ax_pred.set_title("CNN Prediction", fontsize=9, pad=3)
    ax_pred.set_yticks([])
    ax_pred.set_xlabel(_x_label(use_dates, title))

    if use_dates:
        locator = mdates.AutoDateLocator(minticks=4, maxticks=6)
        for ax in axes:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            ax.xaxis.set_major_locator(locator)
    plt.setp(ax_spec.get_xticklabels(), visible=False)
    plt.setp(ax_prob.get_xticklabels(), visible=False)
    for ax in axes:
        ax.grid(True, alpha=0.2)
    _draw_region_key(ax_pred)
    _panel_label(ax_spec, "1")
    _panel_label(ax_prob, "2")
    _panel_label(ax_pred, "3")

    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def _x_label(use_dates: bool, title: Optional[str]) -> str:
    if not use_dates:
        return "Frame"
    day = ""
    if title:
        for token in str(title).split():
            if len(token) == 8 and token.isdigit():
                day = token
                break
    return f"UTC Time ({day})" if day else "UTC Time"


def _prediction_segments(x_values: np.ndarray, mask: np.ndarray):
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return
    starts = np.where(mask & np.r_[True, ~mask[:-1]])[0]
    ends = np.where(mask & np.r_[~mask[1:], True])[0]
    for start, end in zip(starts, ends):
        yield x_values[start], x_values[end]


def _plot_prediction_strip(ax, x_center: np.ndarray, pred: np.ndarray) -> None:
    x_center = np.asarray(x_center)
    pred = np.asarray(pred, dtype=np.int64)
    if x_center.dtype == object:
        xnum = mdates.date2num(list(x_center))
        ax.xaxis_date()
    else:
        xnum = x_center.astype(float)
    if xnum.size == 1:
        edges = np.asarray([xnum[0] - 0.5, xnum[0] + 0.5])
    else:
        mid = 0.5 * (xnum[:-1] + xnum[1:])
        first = xnum[0] - (mid[0] - xnum[0])
        last = xnum[-1] + (xnum[-1] - mid[-1])
        edges = np.r_[first, mid, last]
    ax.pcolormesh(edges, [0.0, 1.0], pred[np.newaxis, :], cmap=REGION_CMAP, norm=REGION_NORM, shading="flat")
    ax.set_ylim(0.0, 1.0)


def _draw_region_key(ax) -> None:
    names = ["SW", "MSH", "MSP", "UNK"]
    x0 = 0.78
    y0 = 0.82
    dy = 0.085
    ax.add_patch(
        plt.Rectangle(
            (x0 - 0.035, y0 - 3.0 * dy - 0.04),
            0.22,
            0.32,
            transform=ax.transAxes,
            facecolor="white",
            edgecolor="0.85",
            lw=0.4,
            alpha=0.82,
            zorder=5,
        )
    )
    for idx, name in enumerate(names):
        y = y0 - idx * dy
        ax.add_patch(
            plt.Rectangle(
                (x0, y - 0.02),
                0.035,
                0.04,
                transform=ax.transAxes,
                color=REGION_FILL_COLORS[name],
                ec="0.6",
                lw=0.4,
                zorder=6,
            )
        )
        ax.text(x0 + 0.05, y, name, transform=ax.transAxes, va="center", ha="left", fontsize=8, zorder=6)


def _panel_label(ax, label: str) -> None:
    ax.text(
        0.015,
        0.93,
        label,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        color="0.15",
        bbox={"boxstyle": "square,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
    )
