# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Draw the PPT-ready slow-fast GR00T + bilateral tactile architecture."""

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
    Path(__file__).resolve().parents[2] / "outputs" / "ppt" / "fast_slow_system_architecture"
)
FONT_PATH = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")

COLORS = {
    "canvas": "#F7F9FC",
    "ink": "#17212B",
    "muted": "#5B6876",
    "line": "#82909E",
    "blue": "#2F6FA3",
    "blue_fill": "#EAF2F9",
    "teal": "#23867E",
    "teal_fill": "#E7F4F1",
    "amber": "#B87513",
    "amber_fill": "#FFF3DE",
    "red": "#BD4A4A",
    "red_fill": "#FBECEC",
    "green": "#2E7D4A",
    "green_fill": "#EAF5ED",
    "gray": "#667684",
    "gray_fill": "#EEF2F5",
    "purple": "#7256A6",
    "purple_fill": "#F0ECF8",
    "white": "#FFFFFF",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=DEFAULT_OUTPUT_PREFIX,
        help="Output path without suffix. Both SVG and PNG are written.",
    )
    parser.add_argument("--dpi", type=int, default=240)
    return parser.parse_args(argv)


def _rounded_rect(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    edge: str,
    fill: str,
    linewidth: float = 1.4,
    dashed: bool = False,
    radius: float = 0.07,
    zorder: int = 1,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        linewidth=linewidth,
        edgecolor=edge,
        facecolor=fill,
        linestyle=(0, (5, 3)) if dashed else "-",
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _band(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    title: str,
    english: str,
    frequency: str,
    color: str,
    fill: str,
) -> None:
    _rounded_rect(
        ax,
        x,
        y,
        width,
        height,
        edge=color,
        fill=fill,
        linewidth=1.35,
        radius=0.08,
        zorder=0,
    )
    ax.add_patch(
        Rectangle(
            (x, y + height - 0.34),
            width,
            0.34,
            linewidth=0,
            facecolor=color,
            zorder=1,
        )
    )
    ax.text(
        x + 0.20,
        y + height - 0.17,
        title,
        fontsize=12.5,
        fontweight="bold",
        color=COLORS["white"],
        va="center",
        zorder=3,
    )
    ax.text(
        x + 2.70,
        y + height - 0.17,
        english,
        fontsize=9.2,
        color=COLORS["white"],
        alpha=0.92,
        va="center",
        zorder=3,
    )
    pill_width = max(1.10, len(frequency) * 0.105 + 0.35)
    _rounded_rect(
        ax,
        x + width - pill_width - 0.14,
        y + height - 0.285,
        pill_width,
        0.23,
        edge=COLORS["white"],
        fill=COLORS["white"],
        linewidth=0.8,
        radius=0.10,
        zorder=2,
    )
    ax.text(
        x + width - pill_width / 2 - 0.14,
        y + height - 0.17,
        frequency,
        fontsize=8.5,
        fontweight="bold",
        color=color,
        ha="center",
        va="center",
        zorder=3,
    )


def _node(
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
    dashed: bool = False,
    badge: str | None = None,
    badge_color: str | None = None,
    title_size: float = 11.2,
) -> None:
    _rounded_rect(
        ax,
        x,
        y,
        width,
        height,
        edge=color,
        fill=fill,
        linewidth=1.5,
        dashed=dashed,
        radius=0.065,
        zorder=2,
    )
    ax.add_patch(
        Rectangle(
            (x, y + height - 0.075),
            width,
            0.075,
            linewidth=0,
            facecolor=color,
            zorder=3,
        )
    )
    ax.text(
        x + 0.13,
        y + height - 0.24,
        title,
        fontsize=title_size,
        fontweight="bold",
        color=COLORS["ink"],
        va="top",
        zorder=4,
    )
    ax.text(
        x + 0.13,
        y + height - 0.48,
        english,
        fontsize=7.5,
        color=COLORS["muted"],
        va="top",
        zorder=4,
    )
    line_y = y + height - 0.73
    for line in lines:
        ax.text(
            x + 0.13,
            line_y,
            line,
            fontsize=8.0,
            color=COLORS["ink"],
            va="top",
            zorder=4,
        )
        line_y -= 0.22
    if badge:
        badge_width = max(0.66, len(badge) * 0.12 + 0.24)
        badge_edge = badge_color or color
        _rounded_rect(
            ax,
            x + width - badge_width - 0.07,
            y + 0.07,
            badge_width,
            0.22,
            edge=badge_edge,
            fill=badge_edge,
            linewidth=0,
            radius=0.09,
            zorder=5,
        )
        ax.text(
            x + width - badge_width / 2 - 0.07,
            y + 0.18,
            badge,
            fontsize=7.1,
            color=COLORS["white"],
            ha="center",
            va="center",
            zorder=6,
        )


def _arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str,
    label: str | None = None,
    label_offset: tuple[float, float] = (0.0, 0.0),
    dashed: bool = False,
    curve: float = 0.0,
    linewidth: float = 1.9,
    zorder: int = 1,
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=linewidth,
        linestyle=(0, (5, 3)) if dashed else "-",
        color=color,
        connectionstyle=f"arc3,rad={curve}",
        shrinkA=2,
        shrinkB=2,
        zorder=zorder,
    )
    ax.add_patch(arrow)
    if label:
        ax.text(
            (start[0] + end[0]) / 2 + label_offset[0],
            (start[1] + end[1]) / 2 + label_offset[1],
            label,
            fontsize=7.7,
            color=color,
            ha="center",
            va="center",
            zorder=6,
            bbox={
                "boxstyle": "round,pad=0.14",
                "facecolor": COLORS["canvas"],
                "edgecolor": "none",
                "alpha": 0.96,
            },
        )


def _feedback_bus(ax) -> None:
    color = COLORS["teal"]
    ax.plot(
        [13.00, 12.47, 12.47, 0.95],
        [1.15, 1.15, 2.54, 2.54],
        color=color,
        linewidth=1.45,
        linestyle=(0, (5, 3)),
        zorder=1,
    )
    _arrow(
        ax,
        (0.95, 2.54),
        (0.95, 3.10),
        color=color,
        dashed=True,
        linewidth=1.45,
    )
    ax.text(
        6.80,
        2.49,
        "高频反馈：RH56 tactile + q, dq",
        fontsize=7.8,
        color=color,
        ha="center",
        va="top",
        zorder=5,
        bbox={
            "boxstyle": "round,pad=0.12",
            "facecolor": COLORS["canvas"],
            "edgecolor": "none",
        },
    )


def _legend(ax) -> None:
    x = 11.05
    y = 8.17
    ax.plot([x, x + 0.36], [y, y], color=COLORS["ink"], linewidth=2.0)
    ax.text(x + 0.46, y, "当前在线链路", fontsize=8.3, color=COLORS["muted"], va="center")
    x += 1.70
    ax.plot(
        [x, x + 0.36],
        [y, y],
        color=COLORS["purple"],
        linewidth=2.0,
        linestyle=(0, (5, 3)),
    )
    ax.text(x + 0.46, y, "待真实数据训练", fontsize=8.3, color=COLORS["muted"], va="center")


def draw(output_prefix: Path, dpi: int) -> tuple[Path, Path]:
    font_family = "sans-serif"
    if FONT_PATH.is_file():
        font_manager.fontManager.addfont(FONT_PATH)
        font_family = font_manager.FontProperties(fname=FONT_PATH).get_name()
    plt.rcParams.update(
        {
            "font.family": font_family,
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
        }
    )

    fig, ax = plt.subplots(figsize=(16, 9))
    fig.patch.set_facecolor(COLORS["canvas"])
    ax.set_facecolor(COLORS["canvas"])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    ax.text(
        0.48,
        8.60,
        "GR00T + 双手触觉残差快慢双系统架构",
        fontsize=24,
        fontweight="bold",
        color=COLORS["ink"],
        va="center",
    )
    ax.text(
        0.50,
        8.18,
        "Slow semantic planning, fast bilateral tactile refinement, and explicit safe execution",
        fontsize=10.5,
        color=COLORS["muted"],
        va="center",
    )
    _legend(ax)

    _band(
        ax,
        0.45,
        5.50,
        11.85,
        2.25,
        title="慢速语义与名义动作系统",
        english="Slow Semantic & Nominal Motion System",
        frequency="2-10 Hz",
        color=COLORS["blue"],
        fill=COLORS["blue_fill"],
    )
    _band(
        ax,
        0.45,
        2.80,
        11.85,
        2.30,
        title="快速双手触觉残差系统",
        english="Fast Bilateral Tactile Residual System",
        frequency="100-500 Hz",
        color=COLORS["teal"],
        fill=COLORS["teal_fill"],
    )
    _band(
        ax,
        0.45,
        0.52,
        11.85,
        1.80,
        title="离线学习与验证",
        english="Offline Learning & Verification",
        frequency="Cloud / Replay",
        color=COLORS["gray"],
        fill=COLORS["gray_fill"],
    )
    _band(
        ax,
        12.62,
        0.52,
        2.93,
        4.58,
        title="安全执行",
        english="",
        frequency="500 Hz+",
        color=COLORS["red"],
        fill=COLORS["red_fill"],
    )

    slow_y = 5.82
    slow_h = 1.36
    _node(
        ax,
        0.72,
        slow_y,
        2.05,
        slow_h,
        title="多模态任务输入",
        english="Task Inputs",
        lines=("Language + RGB/PICO", "robot state + tactile summary"),
        color=COLORS["blue"],
        fill=COLORS["white"],
    )
    _node(
        ax,
        3.08,
        slow_y,
        2.02,
        slow_h,
        title="GR00T 名义策略",
        english="GR00T VLA Policy",
        lines=("任务理解 / action generation", "不接收原始高频触觉"),
        color=COLORS["blue"],
        fill=COLORS["white"],
        badge="基座模型",
        badge_color=COLORS["blue"],
    )
    _node(
        ax,
        5.41,
        slow_y,
        1.87,
        slow_h,
        title="名义动作块",
        english="Nominal Action Chunk",
        lines=("arm + left/right hand", "task phase + validity"),
        color=COLORS["blue"],
        fill=COLORS["white"],
    )
    _node(
        ax,
        7.59,
        slow_y,
        2.18,
        slow_h,
        title="运动适配与 6D IK",
        english="Motion Adapter & 6D IK",
        lines=("物体相对手掌目标", "姿态 / 腰部 / 距离约束"),
        color=COLORS["blue"],
        fill=COLORS["white"],
        badge="仿真验证",
        badge_color=COLORS["green"],
        title_size=10.3,
    )
    _node(
        ax,
        10.08,
        slow_y,
        1.91,
        slow_h,
        title="异步轨迹缓冲",
        english="Action Chunk Buffer",
        lines=("timestamp + sequence ID", "插值 a_nom(t)"),
        color=COLORS["blue"],
        fill=COLORS["white"],
    )

    for start_x, end_x in ((2.77, 3.08), (5.10, 5.41), (7.28, 7.59), (9.77, 10.08)):
        _arrow(
            ax,
            (start_x, slow_y + slow_h / 2),
            (end_x, slow_y + slow_h / 2),
            color=COLORS["blue"],
            linewidth=1.7,
        )

    fast_y = 3.12
    fast_h = 1.38
    _node(
        ax,
        0.72,
        fast_y,
        1.90,
        fast_h,
        title="实时传感器",
        english="RH56 + Proprioception",
        lines=("left/right tactile", "q, dq + timestamps"),
        color=COLORS["teal"],
        fill=COLORS["white"],
    )
    _node(
        ax,
        2.92,
        fast_y,
        1.92,
        fast_h,
        title="双手时序缓存",
        english="Bilateral History",
        lines=("H-step L/R windows", "valid mask + normalization"),
        color=COLORS["teal"],
        fill=COLORS["white"],
        badge="已完成",
        badge_color=COLORS["green"],
    )
    _node(
        ax,
        5.14,
        fast_y,
        2.28,
        fast_h,
        title="触觉隐状态与残差",
        english="Encoder Eθ + Residual πφ",
        lines=("zL,zR → ΔaL,ΔaR", "GRU / TCN first version"),
        color=COLORS["purple"],
        fill=COLORS["purple_fill"],
        dashed=True,
        badge="真实数据微调",
        badge_color=COLORS["purple"],
        title_size=10.3,
    )
    _node(
        ax,
        7.72,
        fast_y,
        1.94,
        fast_h,
        title="左右手独立 Gate",
        english="Reliability-aware Gating",
        lines=("gL / gR", "contact × slip × health"),
        color=COLORS["teal"],
        fill=COLORS["white"],
        badge="仿真验证",
        badge_color=COLORS["green"],
        title_size=10.0,
    )
    _node(
        ax,
        9.96,
        fast_y,
        2.03,
        fast_h,
        title="动作融合",
        english="Residual Action Fusion",
        lines=("a_cand = a_nom +", "gL·ΔaL + gR·ΔaR"),
        color=COLORS["amber"],
        fill=COLORS["amber_fill"],
        badge="有界修正",
        badge_color=COLORS["amber"],
    )

    for start_x, end_x, color in (
        (2.62, 2.92, COLORS["teal"]),
        (4.84, 5.14, COLORS["teal"]),
        (7.42, 7.72, COLORS["purple"]),
        (9.66, 9.96, COLORS["teal"]),
    ):
        _arrow(
            ax,
            (start_x, fast_y + fast_h / 2),
            (end_x, fast_y + fast_h / 2),
            color=color,
            linewidth=1.7,
            dashed=color == COLORS["purple"],
        )

    _arrow(
        ax,
        (11.04, slow_y),
        (10.98, fast_y + fast_h),
        color=COLORS["blue"],
        label="a_nom(t)",
        label_offset=(0.42, 0.0),
        curve=-0.04,
        linewidth=1.8,
    )

    _node(
        ax,
        12.89,
        3.18,
        2.39,
        1.30,
        title="显式安全投影",
        english="Explicit Safety Projection",
        lines=("joint/rate/force limits", "timeout/fault → safe hold"),
        color=COLORS["red"],
        fill=COLORS["white"],
        badge="硬约束",
        badge_color=COLORS["red"],
        title_size=10.5,
    )
    _node(
        ax,
        12.89,
        1.79,
        2.39,
        1.04,
        title="硬件适配与伺服",
        english="G1 + RH56 Adapters",
        lines=("local command + watchdog",),
        color=COLORS["red"],
        fill=COLORS["white"],
        title_size=10.0,
    )
    _node(
        ax,
        12.89,
        0.76,
        2.39,
        0.70,
        title="G1 + RH56DFTP",
        english="Physical Robot / MuJoCo",
        lines=(),
        color=COLORS["gray"],
        fill=COLORS["white"],
        title_size=10.5,
    )
    _arrow(
        ax,
        (11.99, fast_y + fast_h / 2),
        (12.89, 3.83),
        color=COLORS["amber"],
        label="a_candidate",
        label_offset=(0.0, 0.19),
        linewidth=2.0,
    )
    _arrow(ax, (14.08, 3.18), (14.08, 2.83), color=COLORS["red"], linewidth=1.8)
    _arrow(ax, (14.08, 1.79), (14.08, 1.46), color=COLORS["red"], linewidth=1.8)

    offline_y = 0.82
    offline_items = (
        ("Replay / Log", 0.75, 1.62, COLORS["blue"], COLORS["blue_fill"]),
        ("MuJoCo + DR", 2.66, 1.74, COLORS["green"], COLORS["green_fill"]),
        ("Fault Benchmark", 4.70, 1.84, COLORS["red"], COLORS["red_fill"]),
        ("Metrics / Ablation", 6.84, 1.85, COLORS["amber"], COLORS["amber_fill"]),
        ("Cloud Training", 8.99, 1.83, COLORS["purple"], COLORS["purple_fill"]),
    )
    for label, x, width, edge, fill in offline_items:
        _rounded_rect(
            ax,
            x,
            offline_y,
            width,
            0.52,
            edge=edge,
            fill=fill,
            linewidth=1.1,
            radius=0.055,
            zorder=2,
        )
        ax.text(
            x + width / 2,
            offline_y + 0.26,
            label,
            fontsize=8.4,
            color=COLORS["ink"],
            ha="center",
            va="center",
            zorder=3,
        )
    for start_x, end_x in ((2.37, 2.66), (4.40, 4.70), (6.54, 6.84), (8.69, 8.99)):
        _arrow(
            ax,
            (start_x, offline_y + 0.26),
            (end_x, offline_y + 0.26),
            color=COLORS["gray"],
            linewidth=1.25,
        )
    _arrow(
        ax,
        (9.90, offline_y + 0.52),
        (6.30, fast_y),
        color=COLORS["purple"],
        label="weights / calibration",
        label_offset=(-0.18, 0.05),
        dashed=True,
        curve=-0.20,
        linewidth=1.45,
    )

    _feedback_bus(ax)

    ax.text(
        0.55,
        0.20,
        "在线原则：GR00T 负责“做什么”；触觉网络负责“接触后如何微调”；显式安全层决定“哪些动作允许执行”。",
        fontsize=9.2,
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
    print(f"Saved editable architecture SVG to {svg_path}")
    print(f"Saved PPT-ready architecture PNG to {png_path}")


if __name__ == "__main__":
    main()
