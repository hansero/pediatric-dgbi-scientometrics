"""Figure 3: Publication asymmetry (H1 RRR) and review inflation / umbrella masking (H2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.viz.style import (
    DISORDER_COLORS,
    DISORDER_LABELS,
    DISORDER_SHORT_LABELS,
    EVIDENCE_BUCKET_COLORS,
    EVIDENCE_BUCKET_HATCHES,
    EVIDENCE_BUCKET_LABELS,
    EVIDENCE_BUCKET_ORDER,
    apply_publication_style,
    save_figure_multi,
)

DISORDER_FROM_INCLUSIVE = {
    "Colic": "Colic_Only",
    "Regurgitation": "Regurgitation_Only",
    "Dyschezia": "Dyschezia_Only",
    "FuncDiarrhea": "FuncDiarrhea_Only",
}


def render_fig3_rrr_evidence_ror(project_root: Path, out_dir: Path) -> dict[str, Any]:
    """Generate 3-panel Figure 3 with canonical disorder row alignment across Panels A–C."""
    apply_publication_style()

    rrr_df = pd.read_csv(project_root / "outputs" / "tables" / "table_rrr_prevalence_h1.csv")
    prof_df = pd.read_csv(project_root / "outputs" / "tables" / "table_evidence_profile_inclusive.csv")
    tab1_df = pd.read_csv(project_root / "outputs" / "tables" / "table_1_disorder_summary.csv")
    cit_json = json.loads((project_root / "outputs" / "reports" / "phase4_citation_models.json").read_text(encoding="utf-8"))
    s4_df = pd.DataFrame(cit_json["nb2_and_sensitivity_suite"]["s4_fractional_weighting"]["fractional_descriptive"])

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14.8, 5.6),
        gridspec_kw={"width_ratios": [1.08, 1.28, 0.96], "wspace": 0.48},
    )
    y_lim_shared = (-0.58, 3.65)

    # --- Panel A: H1 Relative Representation Ratio (RRR) on log10 scale ---
    ax_a = axes[0]
    # Canonical order aligned identically with Panels B and C
    order_a = ["Colic_Only", "Regurgitation_Only", "Dyschezia_Only", "FuncDiarrhea_Only"]
    rrr_map = rrr_df.set_index("disorder_group").to_dict(orient="index")
    y_a = np.arange(len(order_a))[::-1]

    ax_a.axvline(1.0, color="#374151", linestyle="--", linewidth=1.2, zorder=1)
    ax_a.axvspan(0.05, 1.0, color="#FEF2F2", alpha=0.55, zorder=0)
    ax_a.axvspan(1.0, 160.0, color="#EFF6FF", alpha=0.50, zorder=0)

    for g_key, yp in zip(order_a, y_a):
        rec = rrr_map[g_key]
        lo = float(rec["rrr_all_low_bound"])
        raw_hi = rec.get("rrr_all_high_bound")
        raw_mid = rec.get("rrr_all_midpoint")
        is_unbounded = bool(rec.get("is_upper_unbounded", False)) or pd.isna(raw_hi)
        col = DISORDER_COLORS[g_key]

        if is_unbounded:
            arrow_tip = min(max(lo * 4.5, 4.5), 14.0)
            ax_a.annotate(
                "",
                xy=(arrow_tip, yp),
                xytext=(lo, yp),
                arrowprops=dict(
                    arrowstyle="-|>,head_width=0.28,head_length=0.48",
                    color=col,
                    lw=3.0,
                    shrinkA=0,
                    shrinkB=0,
                ),
                zorder=3,
            )
            ax_a.scatter([lo], [yp], color=col, edgecolor="white", linewidth=1.0, s=62, marker="o", zorder=4)
            ax_a.text(
                arrow_tip * 1.18,
                yp,
                f"≥{lo:.2f} (open)",
                va="center",
                ha="left",
                fontsize=7.6,
                color="#111827",
                zorder=5,
            )
        else:
            hi = float(raw_hi)
            mid = float(raw_mid)
            ax_a.plot([lo, hi], [yp, yp], color=col, linewidth=3.4, solid_capstyle="round", zorder=3)
            ax_a.scatter([mid], [yp], color=col, edgecolor="white", linewidth=1.0, s=68, marker="D", zorder=4)
            # Place interval text cleanly above bar so it never collides with x=1 dashed line
            ax_a.text(
                mid,
                yp + 0.19,
                f"{lo:.2f}–{hi:.2f}",
                va="bottom",
                ha="center",
                fontsize=7.6,
                color="#111827",
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.72),
                zorder=5,
            )

    ax_a.set_xscale("log")
    ax_a.set_xlim(0.05, 160.0)
    ax_a.set_ylim(*y_lim_shared)
    ax_a.set_xticks([0.1, 1.0, 10.0, 100.0])
    ax_a.set_xticklabels(["0.1", "1", "10", "100"], fontsize=8.3)
    ax_a.xaxis.set_minor_formatter(plt.NullFormatter())
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels(
        [
            f"{DISORDER_LABELS[g]}\n(Prev: {rrr_map[g]['prevalence_low_pct']:.1f}–{rrr_map[g]['prevalence_high_pct']:.1f}%)"
            for g in order_a
        ],
        fontsize=8.0,
    )
    ax_a.set_xlabel("Relative Representation Ratio (log scale)")
    # Place Under/Over-represented cleanly inside top of shaded regions with comfortable margins
    ax_a.text(0.24, 3.45, "Under-represented", ha="center", va="center", fontsize=7.1, color="#991B1B", style="italic", fontweight="bold")
    ax_a.text(13.0, 3.45, "Over-represented", ha="center", va="center", fontsize=7.1, color="#1E40AF", style="italic", fontweight="bold")
    ax_a.set_title("A. Publication Share vs. Prevalence (H1)", loc="left", pad=10)

    # --- Panel B: Disorder-Inclusive 4-Bucket Evidence Profile (Dedicated Non-Disorder Palette) ---
    ax_b = axes[1]
    inc_order = ["Colic", "Regurgitation", "Dyschezia", "FuncDiarrhea"]
    prof_map = prof_df.set_index("disorder").to_dict(orient="index")
    y_b = np.arange(len(inc_order))[::-1]
    lefts = np.zeros(len(inc_order), dtype=float)

    for b_key in EVIDENCE_BUCKET_ORDER:
        vals = np.array([float(prof_map[d][f"{b_key}_pct"]) for d in inc_order])
        hatch = EVIDENCE_BUCKET_HATCHES[b_key]
        ax_b.barh(
            y_b,
            vals,
            left=lefts,
            height=0.56,
            color=EVIDENCE_BUCKET_COLORS[b_key],
            hatch=hatch,
            edgecolor="#374151",
            linewidth=0.55,
            label=EVIDENCE_BUCKET_LABELS[b_key],
        )
        for yp, l_val, w_val in zip(y_b, lefts, vals):
            if w_val >= 11.0:
                if b_key == "Single_Primary_Original":
                    ax_b.text(
                        l_val + w_val / 2.0,
                        yp,
                        f"{w_val:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=7.4,
                        fontweight="bold",
                        color="white",
                        zorder=5,
                    )
                else:
                    # Clean white pill guarantees legibility over hatched/dotted textures
                    ax_b.text(
                        l_val + w_val / 2.0,
                        yp,
                        f"{w_val:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=7.2,
                        fontweight="bold",
                        color="#111827",
                        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
                        zorder=5,
                    )
        lefts += vals

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(
        [
            f"{DISORDER_LABELS[DISORDER_FROM_INCLUSIVE[d]]}\n(n = {int(prof_map[d]['inclusive_total'])}, Overlap: {prof_map[d]['overlap_share_pct']:.1f}%)"
            for d in inc_order
        ],
        fontsize=8.0,
    )
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(*y_lim_shared)
    ax_b.set_xlabel("Disorder-Inclusive Evidence Share (%)")
    ax_b.set_title("B. Evidence Composition & Overlap Masking (H2)", loc="left", pad=10)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=7.4)

    # --- Panel C: Review-to-RCT Ratio (Exclusive Group vs S4 Fractional Weighting) ---
    ax_c = axes[2]
    t1_map = tab1_df.set_index("disorder_group").to_dict(orient="index")
    s4_map = s4_df.set_index("disorder").to_dict(orient="index")
    c_order = ["Colic", "Regurgitation", "Dyschezia", "FuncDiarrhea"]
    y_c = np.arange(len(c_order))[::-1]
    bh = 0.34

    exc_r2r = [
        None if pd.isna(t1_map[DISORDER_FROM_INCLUSIVE[d]]["review_to_rct"]) else float(t1_map[DISORDER_FROM_INCLUSIVE[d]]["review_to_rct"])
        for d in c_order
    ]
    s4_r2r = [
        None if pd.isna(s4_map[d]["fractional_review_to_rct"]) else float(s4_map[d]["fractional_review_to_rct"])
        for d in c_order
    ]

    valid_vals = [v for v in (*exc_r2r, *s4_r2r) if v is not None]
    x_max_c = max(valid_vals) * 1.28 if valid_vals else 5.0
    txt_pad = x_max_c * 0.02

    exc_plot = [v if v is not None else 0.0 for v in exc_r2r]
    s4_plot = [v if v is not None else 0.0 for v in s4_r2r]

    # Harmonize with dedicated non-disorder evidence palette (steel blue vs muted burgundy)
    exc_col = EVIDENCE_BUCKET_COLORS["Overlap_Primary_Original"]
    s4_col = EVIDENCE_BUCKET_COLORS["Umbrella_Overlap_Review_or_Guideline"]

    ax_c.barh(y_c + bh / 2.0, exc_plot, height=bh, color=exc_col, edgecolor="#1F2937", linewidth=0.5, label="Exclusive disorder group")
    ax_c.barh(y_c - bh / 2.0, s4_plot, height=bh, color=s4_col, edgecolor="#1F2937", linewidth=0.5, hatch="//", label="S4 fractional-weighted (incl. overlap)")

    for yp, v1, v2 in zip(y_c, exc_r2r, s4_r2r):
        if v1 is None:
            ax_c.text(
                txt_pad,
                yp + bh / 2.0,
                "NA (0 RCTs)",
                va="center",
                fontsize=7.3,
                style="italic",
                color="#4B5563",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
            )
        else:
            ax_c.text(v1 + txt_pad, yp + bh / 2.0, f"{v1:.2f}", va="center", fontsize=7.5, color="#1F2937")
        if v2 is None:
            ax_c.text(txt_pad, yp - bh / 2.0, "NA", va="center", fontsize=7.3, style="italic", color="#6D2835")
        else:
            ax_c.text(v2 + txt_pad, yp - bh / 2.0, f"{v2:.2f}", va="center", fontsize=7.5, fontweight="bold", color="#6D2835")

    overall_r2r = float(t1_map["Overall"]["review_to_rct"])
    ax_c.axvline(overall_r2r, color="#374151", linestyle=":", linewidth=1.2)
    ax_c.text(
        overall_r2r + txt_pad,
        2.52,
        f"Corpus overall ({overall_r2r:.2f})",
        fontsize=7.3,
        color="#374151",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
    )

    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([DISORDER_SHORT_LABELS[DISORDER_FROM_INCLUSIVE[d]] for d in c_order], fontsize=8.0)
    ax_c.set_xlim(0, x_max_c)
    ax_c.set_ylim(*y_lim_shared)
    ax_c.set_xlabel("Reviews per RCT Ratio")
    ax_c.set_title("C. Review-to-RCT Inflation (H2)", loc="left", pad=10)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=1, fontsize=7.5)

    return save_figure_multi(fig, out_dir, "fig3_rrr_evidence_ror")
