# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Draw the PPT-ready internal tactile residual controller flow."""

# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import os
from pathlib import Path


os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


DEFAULT_OUTPUT_PREFIX = (
    Path(__file__).resolve().parents[2] / "outputs" / "ppt" / "tactile_residual_algorithm"
)
FONT_PATH = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")

COLORS = {
    "canvas": "#F8FAFC",
    "white": "#FFFFFF",
    "ink": "#17212B",
    "muted": "#52606D",
    "line": "#82909E",
    "blue": "#2F6B9A",
    "blue_fill": "#EAF2F8",
    "teal": "#25827B",
    "teal_fill": "#E7F4F1",
    "green": "#2D7D46",
    "green_fill": "#EAF5ED",
    "amber": "#B96F0B",
    "amber_fill": "#FFF3DC",
    "red": "#B74747",
    "red_fill": "#FBECEC",
    "gray": "#667482",
    "gray_fill": "#EEF2F5",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args(argv)


def _panel(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    title: str,
    english: str,
    lines: tuple[str, ...],
    color: str,
    fill: str,
    title_size: float = 13.4,
    body_size: float = 9.2,
    dashed: bool = False,
) -> None:
    panel = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.015,rounding_size=0.07",
        linewidth=1.5,
        edgecolor=color,
        facecolor=fill,
        linestyle="--" if dashed else "-",
        zorder=2,
    )
    ax.add_patch(panel)
    ax.add_patch(
        Rectangle(
            (x, y + height - 0.08),
            width,
            0.08,
            linewidth=0,
            facecolor=color,
            zorder=3,
        )
    )
    ax.text(
        x + 0.16,
        y + height - 0.25,
        title,
        fontsize=title_size,
        fontweight="bold",
        color=COLORS["ink"],
        va="top",
        zorder=4,
    )
    ax.text(
        x + 0.16,
        y + height - 0.52,
        english,
        fontsize=8.4,
        color=COLORS["muted"],
        va="top",
        zorder=4,
    )
    line_y = y + height - 0.79
    spacing = 0.23
    for line in lines:
        ax.text(
            x + 0.16,
            line_y,
            line,
            fontsize=body_size,
            color=COLORS["ink"],
            va="top",
            zorder=4,
        )
        line_y -= spacing


def _arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = COLORS["line"],
    dashed: bool = False,
    curve: float = 0.0,
    linewidth: float = 1.8,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=15,
            linewidth=linewidth,
            linestyle="--" if dashed else "-",
            color=color,
            connectionstyle=f"arc3,rad={curve}",
            shrinkA=2,
            shrinkB=2,
            zorder=1,
        )
    )


def _stage_label(ax, x: float, number: str, title: str, color: str) -> None:
    circle = plt.Circle((x, 7.75), 0.18, facecolor=color, edgecolor="none", zorder=4)
    ax.add_patch(circle)
    ax.text(
        x,
        7.75,
        number,
        fontsize=9,
        color=COLORS["white"],
        ha="center",
        va="center",
        fontweight="bold",
        zorder=5,
    )
    ax.text(
        x + 0.27,
        7.75,
        title,
        fontsize=10.5,
        color=COLORS["muted"],
        va="center",
        fontweight="bold",
    )


def _lane(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    title: str,
    color: str,
    fill: str,
) -> None:
    lane = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.01,rounding_size=0.06",
        linewidth=1.1,
        edgecolor=color,
        facecolor=fill,
        zorder=0,
        alpha=0.62,
    )
    ax.add_patch(lane)
    ax.text(
        x + 0.15,
        y + height - 0.16,
        title,
        fontsize=9.2,
        color=color,
        fontweight="bold",
        va="top",
    )


def draw(output_prefix: Path, dpi: int) -> tuple[Path, Path]:
    font_family = "sans-serif"
    if FONT_PATH.is_file():
        font_manager.fontManager.addfont(FONT_PATH)
        font_family = font_manager.FontProperties(fname=FONT_PATH).get_name()
    plt.rcParams.update(
        {
            "font.family": font_family,
            "axes.unicode_minus": False,
            "svg.fonttype": "path",
        }
    )

    fig, ax = plt.subplots(figsize=(16, 9))
    fig.patch.set_facecolor(COLORS["canvas"])
    ax.set_facecolor(COLORS["canvas"])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    ax.text(
        0.55,
        8.55,
        "触觉残差控制器内部算法流程",
        fontsize=25,
        fontweight="bold",
        color=COLORS["ink"],
        va="center",
    )
    ax.text(
        0.57,
        8.14,
        "Per-finger temporal features, physics-informed slip confidence, and bounded residual generation",
        fontsize=11.3,
        color=COLORS["muted"],
        va="center",
    )
    ax.text(
        15.38,
        8.50,
        "MuJoCo V3.2 / V3.3",
        fontsize=10.3,
        color=COLORS["green"],
        ha="right",
        va="center",
        fontweight="bold",
    )
    ax.text(
        15.38,
        8.16,
        "第一版已完成并验证",
        fontsize=9.5,
        color=COLORS["muted"],
        ha="right",
        va="center",
    )

    _stage_label(ax, 0.68, "1", "输入与保护", COLORS["blue"])
    _stage_label(ax, 3.52, "2", "逐指表征", COLORS["teal"])
    _stage_label(ax, 9.95, "3", "状态估计", COLORS["green"])
    _stage_label(ax, 12.60, "4", "残差决策", COLORS["amber"])
    _stage_label(ax, 14.92, "5", "安全输出", COLORS["red"])

    _panel(
        ax,
        0.55,
        5.55,
        2.25,
        1.58,
        title="双手触觉帧",
        english="Bilateral Tactile Frame",
        lines=("Left / Right × 16 channels", "normalized Fn", "raw normal Fn + tangent Ft"),
        color=COLORS["blue"],
        fill=COLORS["blue_fill"],
        body_size=8.8,
    )
    _panel(
        ax,
        0.55,
        3.55,
        2.25,
        1.42,
        title="输入保护",
        english="Input Guard",
        lines=("shape / finite / timestamp", "异常手：Gate = 0", "清空历史与 residual"),
        color=COLORS["red"],
        fill=COLORS["red_fill"],
        body_size=8.8,
    )
    _panel(
        ax,
        0.55,
        1.52,
        2.25,
        1.42,
        title="通道到手指映射",
        english="Finger Grouping",
        lines=("thumb / index / middle", "ring / little", "双手状态完全独立"),
        color=COLORS["teal"],
        fill=COLORS["teal_fill"],
        body_size=8.8,
    )
    _arrow(ax, (1.67, 5.55), (1.67, 4.97), color=COLORS["blue"])
    _arrow(ax, (1.67, 3.55), (1.67, 2.94), color=COLORS["teal"])

    _lane(
        ax,
        3.25,
        4.82,
        6.35,
        2.30,
        title="A. 法向力时间历史支路  /  Temporal Normal-force Branch",
        color=COLORS["blue"],
        fill=COLORS["blue_fill"],
    )
    _panel(
        ax,
        3.48,
        5.18,
        1.72,
        1.52,
        title="历史缓存",
        english="History Buffer",
        lines=("Deque length H", "控制降采样", "每手独立 reset"),
        color=COLORS["blue"],
        fill=COLORS["white"],
        title_size=12.3,
        body_size=8.5,
    )
    _panel(
        ax,
        5.55,
        5.18,
        1.80,
        1.52,
        title="逐指统计",
        english="Finger Statistics",
        lines=("Force: current", "Slope: linear fit", "Std: temporal variation"),
        color=COLORS["blue"],
        fill=COLORS["white"],
        title_size=12.3,
        body_size=8.2,
    )
    _panel(
        ax,
        7.70,
        5.18,
        1.66,
        1.52,
        title="动态证据",
        english="Dynamic Evidence",
        lines=("over-force", "rapid rise", "force drop / low force"),
        color=COLORS["blue"],
        fill=COLORS["white"],
        title_size=12.3,
        body_size=8.3,
    )
    _arrow(ax, (5.20, 5.94), (5.55, 5.94), color=COLORS["blue"])
    _arrow(ax, (7.35, 5.94), (7.70, 5.94), color=COLORS["blue"])

    _lane(
        ax,
        3.25,
        2.00,
        6.35,
        2.30,
        title="B. 物理滑移置信度支路  /  Physics-informed Slip Branch",
        color=COLORS["teal"],
        fill=COLORS["teal_fill"],
    )
    _panel(
        ax,
        3.48,
        2.36,
        1.72,
        1.52,
        title="接触力聚合",
        english="Force Aggregation",
        lines=("ΣFn per finger", "ΣFt per finger", "minimum Fn guard"),
        color=COLORS["teal"],
        fill=COLORS["white"],
        title_size=12.3,
        body_size=8.3,
    )
    _panel(
        ax,
        5.55,
        2.36,
        1.80,
        1.52,
        title="摩擦利用率",
        english="Friction Utilization",
        lines=("r = ΣFt / max(ΣFn, ε)", "onset → full scale", "ratio_score ∈ [0, 1]"),
        color=COLORS["teal"],
        fill=COLORS["white"],
        title_size=12.3,
        body_size=8.1,
    )
    _panel(
        ax,
        7.70,
        2.36,
        1.66,
        1.52,
        title="滑移置信度",
        english="Slip Confidence",
        lines=("ratio × force-drop", "fast attack", "slow EMA release"),
        color=COLORS["teal"],
        fill=COLORS["white"],
        title_size=12.3,
        body_size=8.3,
    )
    _arrow(ax, (5.20, 3.12), (5.55, 3.12), color=COLORS["teal"])
    _arrow(ax, (7.35, 3.12), (7.70, 3.12), color=COLORS["teal"])

    _arrow(
        ax,
        (2.80, 2.23),
        (3.48, 5.50),
        color=COLORS["blue"],
        curve=-0.20,
        linewidth=1.7,
    )
    _arrow(
        ax,
        (2.80, 2.23),
        (3.48, 3.10),
        color=COLORS["teal"],
        curve=0.10,
        linewidth=1.7,
    )

    _panel(
        ax,
        10.00,
        5.48,
        2.15,
        1.42,
        title="双手 Gate",
        english="Bilateral Hysteresis Gate",
        lines=("max tactile ≥ gate_on", "连续低于 gate_off 后释放", "Left / Right independent"),
        color=COLORS["green"],
        fill=COLORS["green_fill"],
        title_size=12.5,
        body_size=8.3,
    )
    _panel(
        ax,
        10.00,
        3.47,
        2.15,
        1.42,
        title="自适应增益",
        english="Adaptive Gain",
        lines=("由逐指 Std 连续计算", "仅缩放正向 closing", "稳定接触时 gain ≈ 1"),
        color=COLORS["green"],
        fill=COLORS["green_fill"],
        title_size=12.5,
        body_size=8.3,
    )
    _panel(
        ax,
        10.00,
        1.65,
        2.15,
        1.42,
        title="滑移状态",
        english="Slip State",
        lines=("confidence ≥ threshold", "可选 confirm / release", "置信度缩放补抓量"),
        color=COLORS["green"],
        fill=COLORS["green_fill"],
        title_size=12.5,
        body_size=8.3,
    )

    _arrow(
        ax,
        (9.36, 5.94),
        (10.00, 6.10),
        color=COLORS["blue"],
        curve=0.08,
    )
    _arrow(
        ax,
        (7.20, 5.18),
        (10.00, 4.18),
        color=COLORS["green"],
        curve=0.10,
        dashed=True,
    )
    _arrow(
        ax,
        (9.36, 3.12),
        (10.00, 2.18),
        color=COLORS["teal"],
        curve=-0.08,
    )

    _panel(
        ax,
        12.60,
        3.28,
        2.30,
        3.38,
        title="逐指规则优先级",
        english="Per-finger Rule Priority",
        lines=(
            "1  over-force / rapid rise",
            "    → negative open_delta",
            "2  slip confidence active",
            "    → close_delta × confidence",
            "3  contacted but low force",
            "    → positive close_delta",
            "4  otherwise → 0",
        ),
        color=COLORS["amber"],
        fill=COLORS["amber_fill"],
        title_size=12.7,
        body_size=8.5,
    )
    _arrow(ax, (12.15, 6.10), (12.60, 5.90), color=COLORS["green"])
    _arrow(ax, (12.15, 4.18), (12.60, 4.85), color=COLORS["green"])
    _arrow(ax, (12.15, 2.18), (12.60, 3.85), color=COLORS["green"])

    _panel(
        ax,
        15.10,
        4.37,
        0.55,
        1.55,
        title="",
        english="",
        lines=(),
        color=COLORS["red"],
        fill=COLORS["red_fill"],
    )
    ax.text(
        15.375,
        5.62,
        "6D",
        fontsize=11.8,
        fontweight="bold",
        color=COLORS["red"],
        ha="center",
        va="center",
        rotation=90,
        zorder=5,
    )
    ax.text(
        15.375,
        4.96,
        "RESIDUAL",
        fontsize=7.2,
        color=COLORS["red"],
        ha="center",
        va="center",
        rotation=90,
        zorder=5,
    )
    _arrow(ax, (14.90, 4.98), (15.10, 4.98), color=COLORS["amber"])

    output_band = FancyBboxPatch(
        (12.60, 1.22),
        3.05,
        1.38,
        boxstyle="round,pad=0.015,rounding_size=0.07",
        linewidth=1.4,
        edgecolor=COLORS["red"],
        facecolor=COLORS["white"],
        linestyle="--",
        zorder=2,
    )
    ax.add_patch(output_band)
    ax.text(
        12.80,
        2.37,
        "外部动作融合与安全层",
        fontsize=11.5,
        fontweight="bold",
        color=COLORS["ink"],
        va="center",
    )
    ax.text(
        12.80,
        2.04,
        "Δa_hand = [0, thumb, index, middle, ring, little]",
        fontsize=7.0,
        color=COLORS["muted"],
        va="center",
    )
    ax.text(
        12.80,
        1.70,
        "a_exec = Safety(a_nom + gate × Δa_hand)",
        fontsize=8.5,
        color=COLORS["red"],
        va="center",
    )
    ax.text(
        12.80,
        1.39,
        "bounds · rate limit · emergency release · safe hold",
        fontsize=6.8,
        color=COLORS["muted"],
        va="center",
    )
    _arrow(
        ax,
        (15.37, 4.37),
        (14.45, 2.60),
        color=COLORS["red"],
        curve=0.18,
        dashed=True,
    )

    formula = FancyBboxPatch(
        (3.25, 0.47),
        8.90,
        1.02,
        boxstyle="round,pad=0.012,rounding_size=0.06",
        linewidth=1.2,
        edgecolor=COLORS["gray"],
        facecolor=COLORS["white"],
        zorder=2,
    )
    ax.add_patch(formula)
    ax.text(
        3.50,
        1.23,
        "滑移置信度第一版",
        fontsize=10.6,
        fontweight="bold",
        color=COLORS["ink"],
        va="center",
    )
    ax.text(
        3.50,
        0.87,
        "c_inst = ratio_score × (0.35 + 0.65 × drop_score)",
        fontsize=9.4,
        color=COLORS["teal"],
        va="center",
    )
    ax.text(
        8.28,
        0.87,
        "c_t = fast attack / slow-release EMA(c_inst)",
        fontsize=9.4,
        color=COLORS["green"],
        va="center",
    )
    ax.text(
        0.58,
        0.28,
        "控制原则：过力优先松开；可信滑移触发补抓；低力只对已接触手指恢复；所有正向修正受 adaptive gain 与安全层约束。",
        fontsize=9.5,
        color=COLORS["muted"],
        va="center",
    )

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    svg_path = output_prefix.with_suffix(".svg")
    png_path = output_prefix.with_suffix(".png")
    fig.savefig(svg_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return svg_path, png_path


def main() -> None:
    args = parse_args()
    svg_path, png_path = draw(args.output_prefix, args.dpi)
    print(f"Saved editable algorithm SVG to {svg_path}")
    print(f"Saved PPT-ready algorithm PNG to {png_path}")


if __name__ == "__main__":
    main()
