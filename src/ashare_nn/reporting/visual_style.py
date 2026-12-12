# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Shared visual contract for the English strategy report."""

from __future__ import annotations

from pathlib import Path

from matplotlib import rcParams
from matplotlib.dates import DateFormatter, YearLocator
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, PercentFormatter

COLORS = {
    "strategy": "#1F4E79",
    "benchmark": "#9AA0A6",
    "excess": "#2A9D8F",
    "drawdown": "#C95A5A",
    "positive": "#2A9D8F",
    "negative": "#C95A5A",
    "long": "#3F6FA5",
    "short": "#C77C4A",
    "cash": "#A7A9AC",
    "grid": "#D9DDE3",
    "text": "#1F2933",
    "secondary_text": "#667085",
    "background": "#FFFFFF",
}

EXPORT_DPI = 280
WIDE_FIGSIZE = (14.0, 8.0)
DASHBOARD_FIGSIZE = (15.0, 8.5)


def apply_visual_style() -> None:
    """Apply the restrained visual style shared by every report figure."""

    rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Inter",
                "Aptos",
                "Arial",
                "DejaVu Sans",
                "Liberation Sans",
            ],
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.labelsize": 10.5,
            "axes.labelcolor": COLORS["secondary_text"],
            "axes.edgecolor": COLORS["grid"],
            "axes.linewidth": 0.8,
            "xtick.color": COLORS["secondary_text"],
            "ytick.color": COLORS["secondary_text"],
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "text.color": COLORS["text"],
            "figure.facecolor": COLORS["background"],
            "axes.facecolor": COLORS["background"],
            "legend.frameon": False,
            "legend.fontsize": 10,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        }
    )


def style_time_axis(axis: object, *, percent: bool = False) -> None:
    """Apply the shared time-series axis treatment."""

    axis.xaxis.set_major_locator(YearLocator())
    axis.xaxis.set_major_formatter(DateFormatter("%Y"))
    axis.grid(axis="y", color=COLORS["grid"], linewidth=0.8, alpha=0.72)
    axis.grid(axis="x", visible=False)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color(COLORS["grid"])
    axis.spines["bottom"].set_color(COLORS["grid"])
    if percent:
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))


def add_title(
    fig: Figure,
    title: str,
    subtitle: str | None,
    *,
    title_y: float = 0.975,
) -> None:
    """Add a consistent left-aligned title and subtitle."""

    fig.suptitle(
        title,
        x=0.075,
        y=title_y,
        ha="left",
        va="top",
        fontsize=21,
        fontweight="bold",
        color=COLORS["text"],
    )
    if subtitle:
        fig.text(
            0.075,
            title_y - 0.05,
            subtitle,
            ha="left",
            va="top",
            fontsize=10.5,
            color=COLORS["secondary_text"],
        )


def nav_formatter(value: float, _position: int) -> str:
    """Format normalized wealth values."""

    return f"{value:.2f}x"


NAV_FORMATTER = FuncFormatter(nav_formatter)


def export_figure(
    fig: Figure,
    output_root: Path,
    stem: str,
    *,
    pad_inches: float = 0.1,
) -> tuple[Path, Path]:
    """Export one figure as a high-resolution PNG and vector SVG."""

    output_root.mkdir(parents=True, exist_ok=True)
    png_path = output_root / f"{stem}.png"
    svg_path = output_root / f"{stem}.svg"
    metadata = {"Creator": "JKP133 Visual Report"}
    fig.savefig(
        png_path,
        dpi=EXPORT_DPI,
        bbox_inches="tight",
        pad_inches=pad_inches,
        facecolor=COLORS["background"],
        metadata=metadata,
    )
    fig.savefig(
        svg_path,
        bbox_inches="tight",
        pad_inches=pad_inches,
        facecolor=COLORS["background"],
        metadata=metadata,
    )
    fig.clear()
    return png_path, svg_path
