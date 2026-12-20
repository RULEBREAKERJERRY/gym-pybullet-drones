"""Shared CSV loading and plot styles for the course analysis scripts."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

INK, GRAY = "#102C46", "#4B6075"


def style():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next(
        (
            f
            for f in (
                "PingFang SC",
                "Hiragino Sans GB",
                "Noto Sans CJK SC",
                "Microsoft YaHei",
                "Arial Unicode MS",
            )
            if f in fonts
        ),
        "sans-serif",
    )
    # WSL can read the host fonts even when fontconfig has not indexed them.
    windows_font = Path("/mnt/c/Windows/Fonts/msyh.ttc")
    if cjk == "sans-serif" and windows_font.is_file():
        font_manager.fontManager.addfont(windows_font)
        bold = windows_font.with_name("msyhbd.ttc")
        if bold.is_file():
            font_manager.fontManager.addfont(bold)
        cjk = font_manager.FontProperties(fname=windows_font).get_name()
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", cjk],
            "font.size": 11,
            "text.color": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 13,
            "axes.titlelocation": "left",
            "axes.titlepad": 13,
            "axes.labelcolor": GRAY,
            "axes.axisbelow": True,
            "axes.unicode_minus": False,
            "grid.color": "#DFE7EF",
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 7,
            "ytick.major.pad": 6,
            "svg.fonttype": "path",
            **{f"axes.spines.{side}": False for side in ("top", "right", "left", "bottom")},
        }
    )


def panels(title, subtitle):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.15))
    fig.subplots_adjust(left=0.075, right=0.96, bottom=0.21, top=0.70, wspace=0.22)
    fig.text(0.032, 0.893, title, fontsize=19, weight="semibold")
    fig.text(0.033, 0.802, subtitle, color=GRAY, fontsize=11.3)
    return fig, axes


def save(fig, path, note):
    fig.text(0.033, 0.042, note, fontsize=10.4, color=GRAY)
    for ext in ("png", "svg"):
        fig.savefig(path.with_suffix("." + ext), dpi=180, facecolor="white")
    plt.close(fig)
