# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Draw the PPT-ready GR00T + tactile residual system architecture."""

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


DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[2] / "outputs" / "ppt" / "overall_architecture"
)

COLORS = {
    "canvas": "#F8FAFC",
    "ink": "#17212B",
    "muted": "#52606D",
    "line": "#8795A5",
    "blue": "#2F6B9A",
    "blue_fill": "#EAF2F8",
    "teal": "#25827B",
    "teal_fill": "#E7F4F1",
    "amber": "#B96F0B",
    "amber_fill": "#FFF3DC",
    "red": "#B74747",
    "red_fill": "#FBECEC",
    "green": "#2D7D46",
    "green_fill": "#EAF5ED",
    "gray": "#667482",
    "gray_fill": "#EEF2F5",
    "white": "#FFFFFF",
}
FONT_PATH = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output path without suffix. Both SVG and PNG are written.",
    )
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args(argv)


def _box(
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
    status: str | None = None,
    status_color: str | None = None,
    dashed: bool = False,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.015,rounding_size=0.08",
        linewidth=1.7,
        edgecolor=color,
        facecolor=fill,
        linestyle="--" if dashed else "-",
        zorder=2,
    )
    ax.add_patch(box)
    ax.add_patch(
        Rectangle(
            (x, y + height - 0.10),
            width,
            0.10,
            linewidth=0,
            facecolor=color,
            zorder=3,
        )
    )
    ax.text(
        x + 0.18,
        y + height - 0.31,
        title,
        fontsize=14.2,
        fontweight="bold",
        color=COLORS["ink"],
        va="top",
        zorder=4,
    )
    ax.text(
        x + 0.18,
        y + height - 0.62,
        english,
        fontsize=8.9,
        color=COLORS["muted"],
        va="top",
        zorder=4,
    )
    line_y = y + height - 0.95
    for line in lines:
        ax.text(
            x + 0.18,
            line_y,
            line,
            fontsize=9.5,
            color=COLORS["ink"],
            va="top",
            zorder=4,
        )
        line_y -= 0.29
    if status is not None:
        pill_color = status_color or color
        pill_width = max(0.84, 0.16 * len(status) + 0.22)
        pill = FancyBboxPatch(
            (x + width - pill_width - 0.08, y - 0.34),
            pill_width,
            0.27,
            boxstyle="round,pad=0.015,rounding_size=0.12",
            linewidth=0,
            facecolor=pill_color,
            zorder=5,
        )
        ax.add_patch(pill)
        ax.text(
            x + width - pill_width / 2 - 0.08,
            y - 0.205,
            status,
            fontsize=8.3,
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
    color: str = COLORS["line"],
    dashed: bool = False,
    curve: float = 0.0,
    linewidth: float = 2.0,
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=16,
        linewidth=linewidth,
        linestyle="--" if dashed else "-",
        color=color,
        connectionstyle=f"arc3,rad={curve}",
        shrinkA=2,
        shrinkB=2,
        zorder=1,
    )
    ax.add_patch(arrow)


def _status_legend(ax) -> None:
    items = (
        ("仿真已验证", COLORS["green"]),
        ("接口/原型完成", COLORS["amber"]),
        ("下一阶段", COLORS["gray"]),
    )
    x = 11.35
    for label, color in items:
        ax.scatter([x], [8.22], s=54, color=color, zorder=5)
        ax.text(
            x + 0.13,
            8.22,
            label,
            fontsize=9.5,
            color=COLORS["muted"],
            va="center",
        )
        x += 1.40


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
        "GR00T + 触觉残差控制器总体架构",
        fontsize=25,
        fontweight="bold",
        color=COLORS["ink"],
        va="center",
    )
    ax.text(
        0.57,
        8.12,
        "Hierarchical vision-language action policy with fast tactile correction and bounded execution",
        fontsize=11.5,
        color=COLORS["muted"],
        va="center",
    )
    _status_legend(ax)

    _box(
        ax,
        0.55,
        5.35,
        2.15,
        1.85,
        title="多模态任务输入",
        english="Task Inputs",
        lines=("语言指令 / Language", "RGB 图像 / Vision", "机器人状态 / State"),
        color=COLORS["blue"],
        fill=COLORS["blue_fill"],
    )
    _box(
        ax,
        3.20,
        5.35,
        2.55,
        1.85,
        title="高层名义策略",
        english="GR00T VLA Policy",
        lines=("语义理解与全局动作生成", "arm + hand nominal action", "仿真：scripted controller"),
        color=COLORS["blue"],
        fill=COLORS["blue_fill"],
        status="接口完成",
        status_color=COLORS["amber"],
    )
    _box(
        ax,
        9.65,
        5.35,
        2.35,
        1.85,
        title="动作融合",
        english="Action Fusion",
        lines=("a_cmd = a_nom +", "g × Δa_tac", "逐手 / 逐指 Gate"),
        color=COLORS["amber"],
        fill=COLORS["amber_fill"],
        status="仿真已验证",
        status_color=COLORS["green"],
    )
    _box(
        ax,
        12.50,
        5.35,
        2.75,
        1.85,
        title="执行安全层",
        english="Execution Safety",
        lines=("动作范围与变化率限制", "非有限值回退 / Safe hold", "过力松开与冷却机制"),
        color=COLORS["red"],
        fill=COLORS["red_fill"],
        status="仿真已验证",
        status_color=COLORS["green"],
    )

    _box(
        ax,
        0.55,
        2.55,
        2.15,
        1.80,
        title="双手触觉反馈",
        english="RH56 Tactile Feedback",
        lines=("左右手 16 通道", "法向 Fn / 切向 Ft", "MuJoCo contact mapping"),
        color=COLORS["teal"],
        fill=COLORS["teal_fill"],
        status="仿真已验证",
        status_color=COLORS["green"],
    )
    _box(
        ax,
        3.20,
        2.55,
        2.55,
        1.80,
        title="触觉时序表征",
        english="Temporal Tactile Features",
        lines=("滑动历史与逐指聚合", "Force / Slope / Std", "摩擦利用率 Ft/Fn"),
        color=COLORS["teal"],
        fill=COLORS["teal_fill"],
        status="仿真已验证",
        status_color=COLORS["green"],
    )
    _box(
        ax,
        6.25,
        2.55,
        2.90,
        1.80,
        title="触觉残差控制器",
        english="Tactile Residual Controller",
        lines=("左右手独立 Gate", "Adaptive gain", "Slip confidence / Learner"),
        color=COLORS["teal"],
        fill=COLORS["teal_fill"],
        status="第一版完成",
        status_color=COLORS["green"],
    )
    _box(
        ax,
        12.50,
        2.55,
        2.75,
        1.80,
        title="执行对象",
        english="Execution Target",
        lines=("MuJoCo G1 + RH56：已验证", "真实 G1 + RH56：待接入", "Pico 4 Ultra：待采集"),
        color=COLORS["gray"],
        fill=COLORS["gray_fill"],
        status="Sim-to-Real",
        status_color=COLORS["gray"],
        dashed=True,
    )

    _arrow(ax, (2.70, 6.28), (3.20, 6.28), color=COLORS["blue"])
    _arrow(ax, (5.75, 6.28), (9.65, 6.28), color=COLORS["blue"])
    _arrow(ax, (12.00, 6.28), (12.50, 6.28), color=COLORS["amber"])
    _arrow(ax, (13.88, 5.35), (13.88, 4.35), color=COLORS["red"])

    _arrow(ax, (2.70, 3.45), (3.20, 3.45), color=COLORS["teal"])
    _arrow(ax, (5.75, 3.45), (6.25, 3.45), color=COLORS["teal"])
    _arrow(
        ax,
        (9.15, 3.47),
        (10.25, 5.35),
        color=COLORS["teal"],
        curve=-0.12,
        linewidth=2.3,
    )

    ax.text(
        6.25,
        6.47,
        "名义动作 a_nom",
        fontsize=9.5,
        color=COLORS["blue"],
        ha="center",
    )
    ax.text(
        9.47,
        4.62,
        "Δa_tac",
        fontsize=9.5,
        color=COLORS["teal"],
        rotation=57,
        ha="center",
    )
    ax.text(
        13.10,
        4.78,
        "a_exec",
        fontsize=9.5,
        color=COLORS["red"],
        ha="left",
    )

    validation = FancyBboxPatch(
        (3.18, 0.52),
        8.82,
        1.15,
        boxstyle="round,pad=0.015,rounding_size=0.08",
        linewidth=1.4,
        edgecolor=COLORS["gray"],
        facecolor=COLORS["white"],
        zorder=2,
    )
    ax.add_patch(validation)
    ax.text(
        3.42,
        1.40,
        "验证与学习闭环  /  Verification & Learning Loop",
        fontsize=12.5,
        fontweight="bold",
        color=COLORS["ink"],
        va="center",
    )
    validation_items = (
        ("Replay / Log", 1.25, COLORS["blue_fill"], COLORS["blue"]),
        ("Fault Injection", 1.55, COLORS["red_fill"], COLORS["red"]),
        ("Metrics", 1.05, COLORS["amber_fill"], COLORS["amber"]),
        ("Domain Randomization", 1.85, COLORS["green_fill"], COLORS["green"]),
        ("Learned Residual", 1.55, COLORS["teal_fill"], COLORS["teal"]),
    )
    item_x = 3.42
    for label, width, fill, color in validation_items:
        item = FancyBboxPatch(
            (item_x, 0.74),
            width,
            0.39,
            boxstyle="round,pad=0.01,rounding_size=0.06",
            linewidth=0.9,
            edgecolor=color,
            facecolor=fill,
            zorder=3,
        )
        ax.add_patch(item)
        ax.text(
            item_x + width / 2,
            0.935,
            label,
            fontsize=9.1,
            color=COLORS["ink"],
            ha="center",
            va="center",
            zorder=4,
        )
        item_x += width + 0.14

    _arrow(
        ax,
        (12.50, 2.85),
        (11.95, 1.42),
        color=COLORS["gray"],
        curve=0.18,
        dashed=True,
        linewidth=1.5,
    )
    _arrow(
        ax,
        (7.90, 1.67),
        (7.70, 2.55),
        color=COLORS["teal"],
        dashed=True,
        linewidth=1.5,
    )
    ax.text(
        12.22,
        1.88,
        "日志",
        fontsize=8.8,
        color=COLORS["muted"],
        rotation=68,
    )
    ax.text(
        7.82,
        1.92,
        "训练 / 标定",
        fontsize=8.8,
        color=COLORS["teal"],
        ha="left",
    )

    ax.text(
        0.58,
        0.18,
        "研究核心：高层策略负责“做什么”，触觉残差负责“接触后如何稳定地做”，安全层决定“哪些动作可以执行”。",
        fontsize=10.2,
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
