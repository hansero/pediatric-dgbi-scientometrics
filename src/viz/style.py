"""Shared publication typography, Okabe-Ito colorblind-safe palette, and multi-format export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.use("Agg")

OKABE_ITO: dict[str, str] = {
    "blue": "#0072B2",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "vermilion": "#D55E00",
    "orange": "#E69F00",
    "reddish_purple": "#CC79A7",
    "yellow": "#F0E442",
    "black": "#1A1A1A",
    "slate": "#4D4D4D",
    "light_gray": "#E5E7EB",
    "mid_gray": "#9CA3AF",
}

DISORDER_ORDER: list[str] = [
    "Colic_Only",
    "Regurgitation_Only",
    "Dyschezia_Only",
    "FuncDiarrhea_Only",
    "Multi_Disorder_Overlap",
]

DISORDER_LABELS: dict[str, str] = {
    "Colic_Only": "Infantile Colic / IDS",
    "Regurgitation_Only": "Infant Regurgitation",
    "Dyschezia_Only": "Infant Dyschezia",
    "FuncDiarrhea_Only": "Functional Diarrhea",
    "Multi_Disorder_Overlap": "Multi-Disorder / Umbrella",
}

DISORDER_SHORT_LABELS: dict[str, str] = {
    "Colic_Only": "Colic / IDS",
    "Regurgitation_Only": "Regurgitation",
    "Dyschezia_Only": "Dyschezia",
    "FuncDiarrhea_Only": "Func. Diarrhea",
    "Multi_Disorder_Overlap": "Multi-Disorder / Umbrella",
}

DISORDER_COLORS: dict[str, str] = {
    "Colic_Only": OKABE_ITO["blue"],
    "Regurgitation_Only": OKABE_ITO["orange"],
    "Dyschezia_Only": OKABE_ITO["vermilion"],
    "FuncDiarrhea_Only": OKABE_ITO["bluish_green"],
    "Multi_Disorder_Overlap": OKABE_ITO["reddish_purple"],
}

DISORDER_MARKERS: dict[str, str] = {
    "Colic_Only": "o",
    "Regurgitation_Only": "s",
    "Dyschezia_Only": "^",
    "FuncDiarrhea_Only": "D",
    "Multi_Disorder_Overlap": "P",
}

EVIDENCE_BUCKET_ORDER: list[str] = [
    "Single_Primary_Original",
    "Overlap_Primary_Original",
    "Single_Review_or_Guideline",
    "Umbrella_Overlap_Review_or_Guideline",
]

EVIDENCE_BUCKET_LABELS: dict[str, str] = {
    "Single_Primary_Original": "Single-Disorder Primary",
    "Overlap_Primary_Original": "Overlap Primary",
    "Single_Review_or_Guideline": "Single Review / Guideline",
    "Umbrella_Overlap_Review_or_Guideline": "Umbrella Overlap Review / Guideline",
}

# Dedicated non-disorder, colorblind-safe palette reserved strictly for evidence architecture
EVIDENCE_BUCKET_COLORS: dict[str, str] = {
    "Single_Primary_Original": "#1E3A5F",
    "Overlap_Primary_Original": "#8AB0D0",
    "Single_Review_or_Guideline": "#DEC98A",
    "Umbrella_Overlap_Review_or_Guideline": "#8C3B4A",
}

EVIDENCE_BUCKET_HATCHES: dict[str, str] = {
    "Single_Primary_Original": "",
    "Overlap_Primary_Original": "//",
    "Single_Review_or_Guideline": "..",
    "Umbrella_Overlap_Review_or_Guideline": "xx",
}


def apply_publication_style() -> None:
    """Apply crisp academic Matplotlib defaults suited for pediatric clinical journals."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.labelweight": "normal",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_figure_multi(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    dpi: int = 600,
) -> dict[str, Any]:
    """Export figure in PDF, SVG, 600 DPI PNG, and 600 DPI LZW TIFF formats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    sizes_bytes: dict[str, int] = {}

    for ext in ("pdf", "svg", "png", "tif"):
        target = out_dir / f"{stem}.{ext}"
        kwargs: dict[str, Any] = {"facecolor": "white", "bbox_inches": "tight", "pad_inches": 0.12}
        if ext in ("png", "tif"):
            kwargs["dpi"] = dpi
        if ext == "tif":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(target, **kwargs)
        paths[ext] = str(target)
        sizes_bytes[ext] = int(target.stat().st_size)

    plt.close(fig)
    return {"stem": stem, "paths": paths, "sizes_bytes": sizes_bytes}
