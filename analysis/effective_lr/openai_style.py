"""Small, self-contained OpenAI-inspired Matplotlib style and exporters."""

from __future__ import annotations

import base64
import os
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib as mpl
from matplotlib import font_manager


BLACK = "#111111"
MUTED = "#666666"
GRID = "#E7E7E7"
WHITE = "#FFFFFF"
BLUE = "#5477C4"
LIGHT_BLUE = "#CEDFFE"
GREEN = "#10A37F"
CORAL = "#E07A5F"
PURPLE = "#8B6FB6"

# High-contrast, color-vision-deficiency-friendly palette for the four source
# curves.  These are intentionally darker than the general-purpose accents
# above so that thin lines remain legible in print and on a white background.
SOURCE_BLUE = "#0072B2"
SOURCE_VERMILLION = "#D55E00"
SOURCE_GREEN = "#009E73"
SOURCE_PURPLE = "#6A3D9A"


def _font_path() -> Path:
    candidates = [
        os.environ.get("OPENAI_SANS_PATH", ""),
        "/volume/pt-train/users/ztgao/fonts/OpenAISans-Light.ttf",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return Path(font_manager.findfont("DejaVu Sans"))


def configure() -> tuple[str, Path]:
    font_path = _font_path()
    font_manager.fontManager.addfont(str(font_path))
    family = font_manager.FontProperties(fname=str(font_path)).get_name()
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.size": 9.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.labelcolor": BLACK,
            "axes.edgecolor": BLACK,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.color": BLACK,
            "ytick.color": BLACK,
            "legend.fontsize": 8.5,
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    return family, font_path


def style_axis(axis, *, grid: bool = True) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(direction="out", length=3.5, width=0.8)
    axis.set_axisbelow(True)
    if grid:
        axis.grid(axis="y", color=GRID, linewidth=0.7)


def panel_label(axis, label: str) -> None:
    axis.text(
        -0.12,
        1.08,
        label,
        transform=axis.transAxes,
        fontsize=10,
        fontweight="bold",
        va="top",
        ha="left",
        color=BLACK,
    )


def _embed_svg_font(svg_path: Path, family: str, font_path: Path) -> None:
    """Embed the active TTF as base64 so the SVG is portable."""
    font_data = base64.b64encode(font_path.read_bytes()).decode("ascii")
    css = (
        "<style type=\"text/css\">"
        "@font-face{"
        f"font-family:'{escape(family)}';"
        "src:url(data:font/ttf;base64,"
        f"{font_data}"
        ") format('truetype');"
        "font-weight:normal;font-style:normal;}"
        "</style>"
    )
    markup = svg_path.read_text(encoding="utf-8")
    marker = "<defs>"
    if marker in markup:
        markup = markup.replace(marker, marker + css, 1)
    else:
        markup = markup.replace(">", ">" + css, 1)
    svg_path.write_text(markup, encoding="utf-8")


def save_figure(
    figure,
    output_stem: Path,
    family: str,
    font_path: Path,
    *,
    tight: bool = True,
) -> list[Path]:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    svg_path = output_stem.with_suffix(".svg")
    pdf_path = output_stem.with_suffix(".pdf")
    png_path = output_stem.with_suffix(".png")
    save_kwargs = {"bbox_inches": "tight"} if tight else {"bbox_inches": None}
    # ``savefig.bbox`` is set to ``tight`` in the global style.  Override it in
    # a local rc context for fixed-canvas exports; otherwise Matplotlib still
    # trims each figure according to its ylabel width.
    with mpl.rc_context(
        {
            "savefig.bbox": "tight" if tight else None,
            "savefig.pad_inches": 0.12 if tight else 0.0,
        }
    ):
        figure.savefig(svg_path, **save_kwargs)
        _embed_svg_font(svg_path, family, font_path)
        figure.savefig(pdf_path, **save_kwargs)
        figure.savefig(png_path, dpi=220, **save_kwargs)
    return [svg_path, pdf_path, png_path]
