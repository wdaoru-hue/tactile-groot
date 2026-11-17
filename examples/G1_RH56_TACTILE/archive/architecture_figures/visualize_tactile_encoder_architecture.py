# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Draw an IEEE two-column tactile-state encoder and residual-control figure."""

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
    Path(__file__).resolve().parents[2]
    / "outputs"
    / "paper"
    / "tactile_encoder_residual_architecture"
)
ARIAL_REGULAR = Path("/usr/share/fonts/truetype/msttcorefonts/Arial.ttf")
ARIAL_BOLD = Path("/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf")

COLORS = {
    "white": "#FFFFFF",
    "ink": "#1A1D21",
    "muted": "#5D6670",
    "line": "#66717C",
    "blue": "#2C6EAA",
    "blue_fill": "#EAF2F8",
    "teal": "#2A827A",
    "teal_fill": "#E8F4F1",
    "orange": "#C07716",
    "orange_fill": "#FFF2DD",
    "red": "#B84A4A",
    "red_fill": "#FBEAEA",
    "purple": "#7055A5",
    "purple_fill": "#F0ECF8",
    "gray_fill": "#F2F4F6",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args(argv)


def _box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    title: str,
    lines: tuple[str, ...] = (),
    edge: str,
    fill: str,
    dashed: bool = False,
    title_size: float = 7.0,
    body_size: float = 6.0,
    linewidth: float = 1.0,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.025,rounding_size=0.065",
            linewidth=linewidth,
            edgecolor=edge,
            facecolor=fill,
            linestyle=(0, (4, 2.4)) if dashed else "-",
            zorder=2,
        )
    )
    ax.text(
        x + width / 2,
        y + height - 0.22,
        title,
        fontsize=title_size,
        fontweight="bold",
        color=COLORS["ink"],
        ha="center",
        va="top",
        linespacing=1.0,
        zorder=4,
    )
    title_line_count = title.count("\n") + 1
    text_y = y + height - 0.64 - 0.25 * (title_line_count - 1)
    for line in lines:
        ax.text(
            x + width / 2,
            text_y,
            line,
            fontsize=body_size,
            color=COLORS["ink"],
            ha="center",
            va="top",
            zorder=4,
        )
        text_y -= 0.34


def _arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = COLORS["line"],
    dashed: bool = False,
    curve: float = 0.0,
    linewidth: float = 0.9,
    mutation_scale: float = 8.0,
    zorder: int = 1,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=linewidth,
            linestyle=(0, (4, 2.4)) if dashed else "-",
            color=color,
            connectionstyle=f"arc3,rad={curve}",
            shrinkA=1.5,
            shrinkB=1.5,
            zorder=zorder,
        )
    )


def _stage(ax, x: float, width: float, number: str, title: str, color: str) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, 9.12),
            0.42,
            0.42,
            boxstyle="circle,pad=0.0",
            linewidth=0,
            facecolor=color,
            zorder=3,
        )
    )
    ax.text(
        x + 0.21,
        9.33,
        number,
        fontsize=7.0,
        fontweight="bold",
        color=COLORS["white"],
        ha="center",
        va="center",
        zorder=4,
    )
    ax.text(
        x + 0.56,
        9.33,
        title,
        fontsize=7.3,
        fontweight="bold",
        color=COLORS["ink"],
        va="center",
        zorder=4,
    )
    ax.plot(
        [x, x + width],
        [8.96, 8.96],
        color=color,
        linewidth=1.2,
        solid_capstyle="round",
        zorder=1,
    )


def _tcn_stack(ax, x: float, y: float, lane_label: str) -> None:
    ax.text(
        x - 0.25,
        y + 0.39,
        lane_label,
        fontsize=6.4,
        fontweight="bold",
        color=COLORS["blue"],
        ha="right",
        va="center",
    )
    block_width = 0.62
    gap = 0.10
    for index, dilation in enumerate((1, 2, 4, 8)):
        block_x = x + index * (block_width + gap)
        ax.add_patch(
            Rectangle(
                (block_x, y),
                block_width,
                0.78,
                linewidth=0.75,
                edgecolor=COLORS["blue"],
                facecolor=COLORS["white"],
                zorder=3,
            )
        )
        ax.text(
            block_x + block_width / 2,
            y + 0.48,
            "TCN",
            fontsize=5.9,
            fontweight="bold",
            color=COLORS["ink"],
            ha="center",
            va="center",
        )
        ax.text(
            block_x + block_width / 2,
            y + 0.22,
            f"d={dilation}",
            fontsize=5.3,
            color=COLORS["muted"],
            ha="center",
            va="center",
        )
        if index < 3:
            _arrow(
                ax,
                (block_x + block_width, y + 0.39),
                (block_x + block_width + gap, y + 0.39),
                color=COLORS["blue"],
                linewidth=0.65,
                mutation_scale=5.5,
                zorder=4,
            )


def _small_head(
    ax,
    x: float,
    y: float,
    width: float,
    title: str,
    symbol: str,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            0.66,
            boxstyle="round,pad=0.015,rounding_size=0.04",
            linewidth=0.75,
            edgecolor=COLORS["teal"],
            facecolor=COLORS["white"],
            zorder=3,
        )
    )
    ax.text(
        x + 0.10,
        y + 0.41,
        title,
        fontsize=5.8,
        fontweight="bold",
        color=COLORS["ink"],
        va="center",
    )
    ax.text(
        x + width - 0.10,
        y + 0.25,
        symbol,
        fontsize=5.7,
        color=COLORS["teal"],
        ha="right",
        va="center",
    )


def _training_box(
    ax,
    x: float,
    width: float,
    *,
    title: str,
    loss: str,
    color: str,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, 0.42),
            width,
            1.34,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            linewidth=0.8,
            edgecolor=color,
            facecolor=COLORS["white"],
            linestyle=(0, (4, 2.4)),
            zorder=2,
        )
    )
    ax.text(
        x + width / 2,
        1.43,
        title,
        fontsize=6.4,
        fontweight="bold",
        color=color,
        ha="center",
        va="center",
    )
    ax.text(
        x + width / 2,
        0.85,
        loss,
        fontsize=5.4,
        color=COLORS["ink"],
        ha="center",
        va="center",
        multialignment="center",
        linespacing=1.15,
    )


def draw(output_prefix: Path, dpi: int) -> tuple[Path, Path, Path]:
    for font_path in (ARIAL_REGULAR, ARIAL_BOLD):
        if font_path.is_file():
            font_manager.fontManager.addfont(font_path)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.0,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    fig, ax = plt.subplots(figsize=(7.16, 3.58))
    fig.patch.set_facecolor(COLORS["white"])
    ax.set_facecolor(COLORS["white"])
    ax.set_xlim(0, 20.0)
    ax.set_ylim(0, 10.0)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    _stage(ax, 0.25, 3.65, "1", "Bilateral input", COLORS["line"])
    _stage(ax, 4.20, 5.20, "2", "Shared causal TCN", COLORS["blue"])
    _stage(ax, 9.65, 3.45, "3", "State heads", COLORS["teal"])
    _stage(ax, 13.38, 6.30, "4", "Residual and safety", COLORS["orange"])

    for y, side in ((5.55, "Left"), (3.45, "Right")):
        _box(
            ax,
            0.25,
            y,
            2.30,
            1.40,
            title=f"{side} history",
            lines=(
                rf"$\mathbf{{X}}^{{{side[0]}}}_{{t-H:t}}$",
                r"$[\mathbf{T},\Delta\mathbf{T},\mathbf{M},\mathbf{q},\dot{\mathbf{q}}]$",
            ),
            edge=COLORS["line"],
            fill=COLORS["gray_fill"],
            title_size=6.4,
            body_size=5.4,
        )
        _box(
            ax,
            2.85,
            y,
            1.05,
            1.40,
            title="Frame MLP",
            lines=("32-D",),
            edge=COLORS["blue"],
            fill=COLORS["blue_fill"],
            title_size=6.2,
            body_size=5.6,
        )
        _arrow(ax, (2.55, y + 0.70), (2.85, y + 0.70), mutation_scale=7.0)

    ax.add_patch(
        FancyBboxPatch(
            (4.20, 2.75),
            5.20,
            5.35,
            boxstyle="round,pad=0.025,rounding_size=0.07",
            linewidth=1.0,
            edgecolor=COLORS["blue"],
            facecolor=COLORS["blue_fill"],
            zorder=1,
        )
    )
    ax.text(
        6.80,
        7.82,
        r"Shared causal encoder  $E_{\theta}$",
        fontsize=7.2,
        fontweight="bold",
        color=COLORS["ink"],
        ha="center",
        va="top",
    )
    ax.text(
        6.80,
        7.40,
        "causal convolution  |  normalization  |  residual connection",
        fontsize=5.4,
        color=COLORS["muted"],
        ha="center",
        va="top",
    )
    _tcn_stack(ax, 5.15, 5.65, "L")
    _tcn_stack(ax, 5.15, 3.70, "R")
    ax.text(
        6.75,
        5.18,
        r"shared weights $\theta$; independent temporal buffers",
        fontsize=5.5,
        color=COLORS["blue"],
        ha="center",
        va="center",
    )
    ax.plot(
        [6.75, 6.75],
        [4.48, 5.63],
        color=COLORS["blue"],
        linewidth=0.8,
        linestyle=(0, (3, 2)),
        zorder=2,
    )
    _arrow(
        ax,
        (3.90, 6.25),
        (5.15, 6.04),
        color=COLORS["blue"],
        curve=0.06,
        mutation_scale=7.0,
    )
    _arrow(
        ax,
        (3.90, 4.15),
        (5.15, 4.09),
        color=COLORS["blue"],
        mutation_scale=7.0,
    )
    for y, side in ((6.04, "L"), (4.09, "R")):
        ax.text(
            8.78,
            y,
            rf"$\mathbf{{z}}^{{{side}}}_{{t}}$",
            fontsize=6.8,
            fontweight="bold",
            color=COLORS["blue"],
            ha="center",
            va="center",
        )

    _box(
        ax,
        9.65,
        2.75,
        3.45,
        5.35,
        title=r"Multi-task heads  $f_{\mathrm{state}}$",
        edge=COLORS["teal"],
        fill=COLORS["teal_fill"],
        title_size=7.0,
    )
    for y, title, symbol in (
        (6.42, "Force regression", r"$\hat{F}_{n},\,\hat{F}_{t}$"),
        (5.50, "Contact / slip", r"$p_c,\,p_s$"),
        (4.58, "Sensor health", r"$p_h,\,\sigma$"),
        (3.66, "Grasp stability", r"$p_{\mathrm{stable}}$"),
    ):
        _small_head(ax, 9.93, y, 2.89, title, symbol)
    _arrow(
        ax,
        (9.40, 6.04),
        (9.65, 6.04),
        color=COLORS["blue"],
        linewidth=0.85,
        mutation_scale=7.0,
    )
    _arrow(
        ax,
        (9.40, 4.09),
        (9.65, 4.09),
        color=COLORS["blue"],
        linewidth=0.85,
        mutation_scale=7.0,
    )
    ax.text(
        11.38,
        3.12,
        r"$\hat{\mathbf{s}}^{h}_{t}="
        r"[\hat{F}_{n},\hat{F}_{t},p_c,p_s,p_h,p_{\mathrm{stable}},\sigma]$",
        fontsize=5.2,
        color=COLORS["teal"],
        ha="center",
        va="bottom",
    )

    _box(
        ax,
        13.38,
        7.20,
        4.07,
        0.90,
        title="GR00T action chunk",
        lines=(r"$\mathbf{a}_{\mathrm{nom}}$",),
        edge=COLORS["purple"],
        fill=COLORS["purple_fill"],
        title_size=6.2,
        body_size=5.5,
        linewidth=0.85,
    )
    _box(
        ax,
        13.38,
        4.25,
        2.35,
        2.35,
        title=r"Residual MLP  $\pi_{\phi}$",
        lines=(
            r"$[\mathbf{z}^{h}_{t},\hat{\mathbf{s}}^{h}_{t},$",
            r"$\mathbf{a}^{h}_{\mathrm{nom}},\mathbf{q}^{h},\dot{\mathbf{q}}^{h}]$",
            r"$\rightarrow\Delta\mathbf{a}^{h}_{\mathrm{raw}}$",
        ),
        edge=COLORS["orange"],
        fill=COLORS["orange_fill"],
        title_size=6.8,
        body_size=5.5,
    )
    _box(
        ax,
        16.00,
        4.25,
        1.45,
        2.35,
        title="L/R Gate",
        lines=(
            r"$g_h=p_c\,p_s\,p_h$",
            r"$\times(1-\sigma)$",
        ),
        edge=COLORS["orange"],
        fill=COLORS["white"],
        title_size=6.2,
        body_size=5.5,
    )
    _box(
        ax,
        17.72,
        3.70,
        1.95,
        3.40,
        title="Safety projection",
        lines=(
            r"$\Pi_{\mathcal{S}}(\cdot)$",
            "joint / rate limits",
            "force / watchdog",
            r"$\rightarrow\mathbf{a}_{\mathrm{safe}}$",
        ),
        edge=COLORS["red"],
        fill=COLORS["red_fill"],
        title_size=6.5,
        body_size=5.5,
    )
    _arrow(
        ax,
        (13.10, 5.43),
        (13.38, 5.43),
        color=COLORS["teal"],
        mutation_scale=7.0,
    )
    _arrow(
        ax,
        (15.73, 5.43),
        (16.00, 5.43),
        color=COLORS["orange"],
        mutation_scale=7.0,
    )
    _arrow(
        ax,
        (17.45, 5.43),
        (17.72, 5.43),
        color=COLORS["orange"],
        mutation_scale=7.0,
    )
    _arrow(
        ax,
        (14.56, 7.20),
        (14.56, 6.60),
        color=COLORS["purple"],
        linewidth=0.85,
        mutation_scale=7.0,
    )
    _arrow(
        ax,
        (17.00, 7.20),
        (18.68, 7.10),
        color=COLORS["purple"],
        curve=-0.10,
        linewidth=0.85,
        mutation_scale=7.0,
    )
    _box(
        ax,
        13.38,
        2.72,
        6.29,
        0.62,
        title=(
            r"$\mathbf{a}_{\mathrm{cand}}=\mathbf{a}_{\mathrm{nom}}"
            r"+[g_L\Delta\mathbf{a}^{L},g_R\Delta\mathbf{a}^{R}]$"
        ),
        edge=COLORS["orange"],
        fill=COLORS["white"],
        title_size=5.4,
        linewidth=0.75,
    )
    _arrow(
        ax,
        (19.67, 5.43),
        (19.98, 5.43),
        color=COLORS["red"],
        linewidth=1.0,
        mutation_scale=7.0,
    )
    ax.plot(
        [0.25, 19.68],
        [2.28, 2.28],
        color="#B8BEC5",
        linewidth=0.65,
        linestyle=(0, (4, 3)),
        zorder=0,
    )
    ax.text(
        0.27,
        2.50,
        "ONLINE INFERENCE",
        fontsize=5.5,
        fontweight="bold",
        color=COLORS["muted"],
        ha="left",
        va="center",
    )
    ax.text(
        0.27,
        2.05,
        "OFFLINE TRAINING",
        fontsize=5.5,
        fontweight="bold",
        color=COLORS["muted"],
        ha="left",
        va="center",
    )
    ax.text(
        0.27,
        1.13,
        r"$h\in\{L,R\}$",
        fontsize=6.2,
        color=COLORS["muted"],
        ha="left",
        va="center",
    )
    _training_box(
        ax,
        4.20,
        8.90,
        title="Tactile-state encoder pretraining",
        loss=(
            r"$\mathcal{L}_{F}+\lambda_c\mathcal{L}_{contact}"
            r"+\lambda_s\mathcal{L}_{slip}+\lambda_h\mathcal{L}_{health}"
            r"+\lambda_p\mathcal{L}_{prediction}$"
        ),
        color=COLORS["teal"],
    )
    _training_box(
        ax,
        13.38,
        6.30,
        title="Residual-policy training",
        loss=(
            r"$\mathcal{L}_{res}+\lambda_{\Delta}\mathcal{L}_{smooth}$"
            "\n(imitation first; optional RL fine-tuning)"
        ),
        color=COLORS["orange"],
    )
    _arrow(
        ax,
        (11.38, 2.75),
        (11.38, 1.76),
        color=COLORS["teal"],
        dashed=True,
        linewidth=0.75,
        mutation_scale=7.0,
    )
    _arrow(
        ax,
        (14.56, 4.25),
        (14.56, 1.76),
        color=COLORS["orange"],
        dashed=True,
        linewidth=0.75,
        mutation_scale=7.0,
    )

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = output_prefix.with_suffix(".pdf")
    svg_path = output_prefix.with_suffix(".svg")
    png_path = output_prefix.with_suffix(".png")
    fig.savefig(pdf_path, facecolor=COLORS["white"])
    fig.savefig(svg_path, facecolor=COLORS["white"])
    fig.savefig(png_path, dpi=dpi, facecolor=COLORS["white"])
    plt.close(fig)
    return pdf_path, svg_path, png_path


def main() -> None:
    args = parse_args()
    pdf_path, svg_path, png_path = draw(args.output_prefix, args.dpi)
    print(f"Saved IEEE-ready PDF to {pdf_path}")
    print(f"Saved editable SVG to {svg_path}")
    print(f"Saved {args.dpi} dpi PNG to {png_path}")


if __name__ == "__main__":
    main()
