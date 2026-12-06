"""Figure 1: PRISMA-S and BIBLIO record selection flow diagram."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from src.viz.style import DISORDER_COLORS, DISORDER_LABELS, DISORDER_ORDER, OKABE_ITO, apply_publication_style, save_figure_multi

EXCLUSION_LABELS: dict[str, str] = {
    "no_core_disorder_focus": "No core DGBI focus",
    "non_english_language": "Non-English full record",
    "exclusion_animal_preclinical": "Animal / preclinical model",
    "exclusion_neuro_congenital_surgical": "Neuro / congenital / surgical",
    "excluded_document_type": "Excluded document type",
    "exclusion_older_child_category_h": "Older child / adolescent (Cat. H)",
    "exclusion_adult_non_pediatric": "Adult / non-pediatric cohort",
    "exclusion_organic_gerd_primary": "Organic / erosive GERD",
    "exclusion_infectious_diarrhea": "Infectious gastroenteritis",
    "exclusion_preterm_nicu": "Preterm / NICU primary focus",
    "exclusion_veterinary": "Veterinary subject",
    "retracted_publication": "Retracted publication",
}


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str = "#F8FAFC",
    edgecolor: str = OKABE_ITO["blue"],
    lw: float = 1.4,
    fontsize: float = 8.6,
    text_color: str = "#111827",
    bold_first_line: bool = True,
    ha: str = "center",
    pad: float = 0.008,
) -> None:
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.014",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(patch)

    tx = x + w / 2.0 if ha == "center" else x + 0.016
    lines = text.split("\n")
    if bold_first_line and len(lines) > 1:
        y_top = y + h * 0.72 if len(lines) == 2 else y + h - 0.022
        ax.text(
            tx,
            y_top,
            lines[0],
            ha=ha,
            va="top" if len(lines) > 2 else "center",
            fontsize=fontsize + 0.5,
            fontweight="bold",
            color=text_color,
            zorder=3,
        )
        rest = "\n".join(lines[1:])
        y_body = y + h * 0.34 if len(lines) == 2 else y + (h - 0.042) * 0.46
        ax.text(
            tx,
            y_body,
            rest,
            ha=ha,
            va="center",
            fontsize=fontsize - 0.15,
            color="#1F2937",
            linespacing=1.35,
            zorder=3,
        )
    else:
        ax.text(
            tx,
            y + h / 2.0,
            text,
            ha=ha,
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold_first_line else "normal",
            color=text_color,
            linespacing=1.32,
            zorder=3,
        )


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.34,head_length=0.48", color="#374151", lw=1.35),
        zorder=4,
    )


def render_fig1_prisma(project_root: Path, out_dir: Path) -> dict[str, Any]:
    """Generate clean, non-overlapping PRISMA-S & BIBLIO selection flow diagram."""
    apply_publication_style()

    prisma = json.loads((project_root / "data" / "processed" / "prisma_counts.json").read_text(encoding="utf-8"))
    ident = prisma["identification"]
    ex_reasons = prisma["exclusion_reasons"]
    grp_counts = prisma["included_by_disorder_group"]

    n_removed_dedup = int(ident["total_input"] - ident["unique_records"])
    n_cross_dups = int(
        ident["tier1_doi_merges"]
        + ident["tier2_pmid_merges"]
        + ident["tier3_fuzzy_merges"]
        + ident["manual_merges"]
    )
    n_stub_excl = int(ident["manual_stub_excluded"])

    fig, ax = plt.subplots(figsize=(11.6, 7.6))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Stage headers on far left
    for label, yc in (
        ("IDENTIFICATION", 0.87),
        ("DEDUPLICATION", 0.655),
        ("ENRICHMENT &\nSCREENING", 0.435),
        ("INCLUDED\nCORPUS", 0.145),
    ):
        ax.text(
            0.018,
            yc,
            label,
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color="#374151",
            rotation=90,
        )

    # --- Row 1: Identification (1,903 total raw records) ---
    _draw_box(
        ax,
        0.06,
        0.815,
        0.27,
        0.115,
        f"Web of Science Core Collection\nRecords exported: n = {ident['wos_input']:,}\n(SCI-E, SSCI, ESCI; 2006–2026)",
        facecolor="#EFF6FF",
        edgecolor=OKABE_ITO["blue"],
        fontsize=8.3,
    )
    _draw_box(
        ax,
        0.36,
        0.815,
        0.27,
        0.115,
        f"Scopus Complete CSV\nRecords exported: n = {ident['scopus_input']:,}\n(Article & Review, English)",
        facecolor="#FFF7ED",
        edgecolor=OKABE_ITO["orange"],
        fontsize=8.3,
    )
    _draw_box(
        ax,
        0.675,
        0.815,
        0.30,
        0.115,
        f"Combined Raw Pool\nTotal identified: n = {ident['total_input']:,}\nSame-day export (Nov 20, 2026)",
        facecolor="#F8FAFC",
        edgecolor="#6B7280",
        lw=1.1,
        fontsize=8.3,
    )

    # Arrows down to Deduplication
    _arrow(ax, 0.195, 0.807, 0.28, 0.735)
    _arrow(ax, 0.495, 0.807, 0.41, 0.735)

    # --- Row 2: Deduplication (1,145 unique; 758 removed) ---
    _draw_box(
        ax,
        0.06,
        0.59,
        0.57,
        0.135,
        (
            f"Three-Tier & Audited Deduplication (Unique: n = {ident['unique_records']:,})\n"
            "Deterministic matching by DOI, PubMed ID, and title–year–author\n"
            "Borderline pairs manually audited; citation counts stored separately"
        ),
        facecolor="#F8FAFC",
        edgecolor=OKABE_ITO["blue"],
        fontsize=8.2,
    )
    _draw_box(
        ax,
        0.675,
        0.59,
        0.30,
        0.135,
        (
            f"Removed in Deduplication (n = {n_removed_dedup:,})\n"
            f"Cross-database duplicates: {n_cross_dups:,}\n"
            f"Excluded non-research quiz stub: {n_stub_excl}"
        ),
        facecolor="#F9FAFB",
        edgecolor="#9CA3AF",
        lw=1.1,
        fontsize=8.1,
    )
    _arrow(ax, 0.638, 0.657, 0.667, 0.657)

    # --- Row 3: Enrichment & Rule-Based Screening (1,145 screened; 417 excluded) ---
    _arrow(ax, 0.345, 0.582, 0.345, 0.52)
    _draw_box(
        ax,
        0.06,
        0.365,
        0.57,
        0.145,
        (
            f"Metadata Enrichment & Rule-Based Screening (n = {prisma['total_unique_screened']:,})\n"
            "Enriched via PubMed, OpenAlex, and Crossref APIs\n"
            "Focus rule: Title / Author-KW / MeSH or >=2 abstract hits (no KeyWords Plus)\n"
            "Validated by blinded dual-reviewer audit and external gold-standard set"
        ),
        facecolor="#F0FDF4",
        edgecolor=OKABE_ITO["bluish_green"],
        fontsize=8.0,
    )

    ex_lines = [
        f"{EXCLUSION_LABELS.get(k, k)}: {v}"
        for k, v in sorted(ex_reasons.items(), key=lambda kv: -kv[1])
    ]
    _draw_box(
        ax,
        0.675,
        0.215,
        0.30,
        0.325,
        f"Excluded Records (n = {prisma['total_excluded']:,})\n" + "\n".join(ex_lines),
        facecolor="#FFF5F5",
        edgecolor=OKABE_ITO["vermilion"],
        lw=1.2,
        fontsize=7.4,
        ha="left",
    )
    _arrow(ax, 0.638, 0.435, 0.667, 0.435)

    # --- Row 4: Final Analytic Corpus (N = 728) ---
    _arrow(ax, 0.345, 0.357, 0.345, 0.295)
    _draw_box(
        ax,
        0.06,
        0.218,
        0.57,
        0.068,
        f"Final Analytic Corpus (N = {prisma['total_included']:,})",
        facecolor="#EFF6FF",
        edgecolor=OKABE_ITO["blue"],
        lw=1.8,
        bold_first_line=True,
        fontsize=9.2,
    )

    # --- Row 5: Five Mutually Exclusive Disorder Groups (Full Width, Generous Spacing) ---
    n_groups = len(DISORDER_ORDER)
    x_start = 0.06
    x_end = 0.975
    gap = 0.026
    box_w = (x_end - x_start - gap * (n_groups - 1)) / n_groups
    y_bot_boxes = 0.028
    h_bot_boxes = 0.108
    y_bus = 0.172

    # Clean orthogonal distributor bus from Final Corpus center down to all 5 disorder boxes
    centers = [x_start + idx * (box_w + gap) + box_w / 2.0 for idx in range(n_groups)]
    ax.plot([0.345, 0.345], [0.210, y_bus], color="#374151", lw=1.35, zorder=3)
    ax.plot([centers[0], centers[-1]], [y_bus, y_bus], color="#374151", lw=1.35, zorder=3)

    for idx, g_key in enumerate(DISORDER_ORDER):
        bx = x_start + idx * (box_w + gap)
        cx = centers[idx]
        cnt = grp_counts[g_key]
        pct = 100.0 * cnt / prisma["total_included"]
        raw_lbl = DISORDER_LABELS[g_key]
        if g_key == "Multi_Disorder_Overlap":
            label = "Multi-Disorder /\nUmbrella"
        else:
            label = (
                raw_lbl.replace("Infantile ", "Infantile\n")
                .replace("Infant ", "Infant\n")
                .replace("Functional ", "Functional\n")
            )
        _draw_box(
            ax,
            bx,
            y_bot_boxes,
            box_w,
            h_bot_boxes,
            f"{label}\nn = {cnt} ({pct:.1f}%)",
            facecolor="#FFFFFF",
            edgecolor=DISORDER_COLORS[g_key],
            lw=1.7,
            fontsize=7.9,
            bold_first_line=False,
        )
        _arrow(ax, cx, y_bus, cx, y_bot_boxes + h_bot_boxes + 0.009)

    ax.set_title(
        "Figure 1. PRISMA-S and BIBLIO Workflow for Early-Childhood DGBI Literature (2006–2026)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
        loc="left",
    )

    return save_figure_multi(fig, out_dir, "fig1_prisma_biblio_flow")
