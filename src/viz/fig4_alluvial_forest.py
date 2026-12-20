"""Figure 4: Alluvial thematic-evidence-funding flow (2009+) and 2-stage NB2 Forest Plot (2006–2024)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.viz.style import DISORDER_COLORS, OKABE_ITO, apply_publication_style, save_figure_multi

TERM_LABELS = {
    "disorder_group_reg[Regurgitation_Only]": "Regurgitation Only (vs. Colic)",
    "disorder_group_reg[Other_Rare_Early_DGBI_Single]": "Dyschezia or functional diarrhea (vs. Colic)",
    "disorder_group_reg[Multi_Disorder_Overlap]": "Multi-Disorder / Umbrella (vs. Colic)",
    "is_review_all": "Review / Meta-Analysis",
    "is_guideline_consensus": "Guideline / Consensus",
    "theme_biotic_formula": "Biotic / Formula Theme",
    "is_industry_funded": "Industry / Commercial Funding",
    "international_collab": "International Collaboration",
    "is_open_access": "Open Access Publication",
    "source_origin[scopus_only]": "Scopus-Only Scale (vs. Both)",
    "source_origin[wos_only]": "WoS-Only Scale (vs. Both)",
}

COVARIATE_TERMS = {"source_origin[scopus_only]", "source_origin[wos_only]"}


def _draw_ribbon(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y0_bot: float,
    y0_top: float,
    y1_bot: float,
    y1_top: float,
    color: str,
    alpha: float = 0.36,
) -> None:
    xm = 0.5 * (x0 + x1)
    Path = mpath.Path
    verts = [
        (x0, y0_bot),
        (xm, y0_bot),
        (xm, y1_bot),
        (x1, y1_bot),
        (x1, y1_top),
        (xm, y1_top),
        (xm, y0_top),
        (x0, y0_top),
        (x0, y0_bot),
    ]
    codes = [
        Path.MOVETO,
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,
        Path.LINETO,
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,
        Path.CLOSEPOLY,
    ]
    patch = mpatches.PathPatch(Path(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=2)
    ax.add_patch(patch)


def render_fig4_alluvial_forest(project_root: Path, out_dir: Path) -> dict[str, Any]:
    """Generate 2-panel Figure 4: 4-column Alluvial flow (2009+) and 2-Stage NB2 Forest Plot."""
    apply_publication_style()

    df = pd.read_parquet(project_root / "data" / "processed" / "master_corpus.parquet")
    cit_json = json.loads((project_root / "outputs" / "reports" / "phase4_citation_models.json").read_text(encoding="utf-8"))
    nb2_prim = cit_json["nb2_and_sensitivity_suite"]["primary_mature_2006_2024"]

    fig = plt.figure(figsize=(16.0, 7.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.22, 0.98], wspace=0.58)

    # --- Panel A: 4-column Alluvial Diagram (2009–2026, n=671) ---
    ax_a = fig.add_subplot(gs[0, 0])
    d09 = df[df["is_funding_window_2009_plus"].astype(bool)].copy()
    n09 = len(d09)

    d09["col_disorder"] = d09["disorder_group"].map(
        {
            "Colic_Only": "Infantile Colic / IDS",
            "Multi_Disorder_Overlap": "Multi-Disorder / Umbrella",
            "Regurgitation_Only": "Infant Regurgitation",
            "Dyschezia_Only": "Dyschezia & Func. Diarrhea",
            "FuncDiarrhea_Only": "Dyschezia & Func. Diarrhea",
        }
    )
    d09["col_theme"] = d09["primary_theme"].map(
        {
            "Biotic_Formula": "Biotic / Formula",
            "Epidemiology_Psychosocial": "Epidemiol. / Psychosoc.",
            "Other_General": "Other / General",
            "Pathophys_Microbiome": "Pathophys. / Microbiome",
            "Pharma": "Pharmacotherapy",
        }
    )
    d09["col_ev"] = np.where(
        d09["is_rct"],
        "RCT / Clinical Trial",
        np.where(d09["is_primary_original"], "Non-RCT Primary", "Review / Guideline"),
    )
    d09["col_fund"] = d09["funding_category"].map(
        {
            "Public_Academic_NonProfit": "Public / Non-Profit",
            "Industry_Commercial": "Industry / Mixed",
            "Mixed_Public_Industry": "Industry / Mixed",
            "None_Declared_or_Missing": "None / Missing",
        }
    )

    col_defs = [
        (
            "col_disorder",
            "Disorder Group",
            ["Infantile Colic / IDS", "Multi-Disorder / Umbrella", "Infant Regurgitation", "Dyschezia & Func. Diarrhea"],
        ),
        (
            "col_theme",
            "Primary Theme",
            ["Other / General", "Biotic / Formula", "Epidemiol. / Psychosoc.", "Pharmacotherapy", "Pathophys. / Microbiome"],
        ),
        (
            "col_ev",
            "Evidence Class",
            ["Non-RCT Primary", "RCT / Clinical Trial", "Review / Guideline"],
        ),
        (
            "col_fund",
            "Funding (2009+)",
            ["None / Missing", "Public / Non-Profit", "Industry / Mixed"],
        ),
    ]
    ribbon_colors = {
        "Infantile Colic / IDS": DISORDER_COLORS["Colic_Only"],
        "Multi-Disorder / Umbrella": DISORDER_COLORS["Multi_Disorder_Overlap"],
        "Infant Regurgitation": DISORDER_COLORS["Regurgitation_Only"],
        "Dyschezia & Func. Diarrhea": DISORDER_COLORS["Dyschezia_Only"],
    }

    xs = [0.06, 0.36, 0.66, 0.94]
    bar_w = 0.044
    gap_total = 0.14
    short_axis_lbl = {
        "Infantile Colic / IDS": "Colic / IDS",
        "Multi-Disorder / Umbrella": "Multi-Disorder /\nUmbrella",
        "Infant Regurgitation": "Regurgitation",
        "Dyschezia & Func. Diarrhea": "Dys. / Diarrhea",
        "Other / General": "Other / General",
        "Biotic / Formula": "Biotic",
        "Epidemiol. / Psychosoc.": "Epidemiol.",
        "Pharmacotherapy": "Pharma",
        "Pathophys. / Microbiome": "Microbiome",
        "Non-RCT Primary": "Non-RCT Primary",
        "RCT / Clinical Trial": "RCT",
        "Review / Guideline": "Rev. / Guide",
        "None / Missing": "None / Missing",
        "Public / Non-Profit": "Public / Acad.",
        "Industry / Mixed": "Industry / Mix",
    }

    node_boxes: dict[tuple[int, str], tuple[float, float]] = {}
    for c_i, (col_name, _, order_list) in enumerate(col_defs):
        counts = d09[col_name].value_counts().to_dict()
        present = [lvl for lvl in order_list if counts.get(lvl, 0) > 0]
        gap = gap_total / max(1, len(present) - 1) if len(present) > 1 else 0.0
        usable_h = 1.0 - gap * (len(present) - 1)
        y_curr = 1.0
        for lvl in present:
            cnt = int(counts[lvl])
            h = usable_h * (cnt / n09)
            y_bot = y_curr - h
            node_boxes[(c_i, lvl)] = (y_bot, y_curr)
            rect_col = ribbon_colors.get(lvl, "#374151")
            if col_name == "col_fund" and lvl == "Industry / Mixed":
                rect_col = "#8C3B4A"
            elif col_name == "col_fund" and lvl == "Public / Non-Profit":
                rect_col = "#2B6CB0"
            ax_a.add_patch(
                mpatches.Rectangle(
                    (xs[c_i] - bar_w / 2.0, y_bot),
                    bar_w,
                    h,
                    facecolor=rect_col,
                    edgecolor="white",
                    linewidth=1.0,
                    zorder=4,
                )
            )
            pct = 100.0 * cnt / n09
            disp_name = short_axis_lbl.get(lvl, lvl)
            if c_i == 0:
                ha, tx = "right", xs[0] - bar_w / 2.0 - 0.018
            elif c_i == 3:
                ha, tx = "left", xs[3] + bar_w / 2.0 + 0.018
            else:
                ha, tx = "center", xs[c_i]
            ax_a.text(
                tx,
                0.5 * (y_bot + y_curr),
                f"{disp_name}\n({cnt}, {pct:.0f}%)",
                ha=ha,
                va="center",
                fontsize=6.5,
                color="#111827",
                fontweight="bold" if cnt >= 60 else "normal",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#D1D5DB" if c_i in (1, 2) else "none", linewidth=0.4, alpha=0.92),
                zorder=6,
            )
            y_curr = y_bot - gap

    # Draw pairwise flow ribbons colored by origin disorder group
    for c_i in range(len(col_defs) - 1):
        c_left = col_defs[c_i][0]
        c_right = col_defs[c_i + 1][0]
        l_order = col_defs[c_i][2]
        r_order = col_defs[c_i + 1][2]
        left_cursors = {k: node_boxes[(c_i, k)][1] for k in l_order if (c_i, k) in node_boxes}
        right_cursors = {k: node_boxes[(c_i + 1, k)][1] for k in r_order if (c_i + 1, k) in node_boxes}
        usable_h_l = 1.0 - (gap_total if len(left_cursors) > 1 else 0.0)
        usable_h_r = 1.0 - (gap_total if len(right_cursors) > 1 else 0.0)

        group_cols = [c_left, c_right] if c_left == "col_disorder" else [c_left, c_right, "col_disorder"]
        grp_flows = d09.groupby(group_cols, as_index=False).size()
        l_rank = {k: idx for idx, k in enumerate(l_order)}
        r_rank = {k: idx for idx, k in enumerate(r_order)}
        grp_flows["_lr"] = grp_flows[c_left].map(l_rank)
        grp_flows["_rr"] = grp_flows[c_right].map(r_rank)
        grp_flows = grp_flows.sort_values(["_lr", "_rr", "col_disorder"])

        for row in grp_flows.itertuples():
            lv = getattr(row, c_left)
            rv = getattr(row, c_right)
            src_d = row.col_disorder
            cnt = int(row.size)
            hl = usable_h_l * (cnt / n09)
            hr = usable_h_r * (cnt / n09)
            y0_top = left_cursors[lv]
            y0_bot = y0_top - hl
            left_cursors[lv] = y0_bot

            y1_top = right_cursors[rv]
            y1_bot = y1_top - hr
            right_cursors[rv] = y1_bot

            _draw_ribbon(
                ax_a,
                xs[c_i] + bar_w / 2.0,
                xs[c_i + 1] - bar_w / 2.0,
                y0_bot,
                y0_top,
                y1_bot,
                y1_top,
                color=ribbon_colors[src_d],
                alpha=0.35,
            )

    header_short = {
        "Disorder Group": "Disorder\nGroup",
        "Primary Theme": "Primary\nTheme",
        "Evidence Class": "Evidence\nClass",
        "Funding (2009+)": "Funding\n(2009+)",
    }
    for c_i, (_, title_txt, _) in enumerate(col_defs):
        ax_a.text(
            xs[c_i],
            1.025,
            header_short.get(title_txt, title_txt),
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#1F2937",
        )

    ax_a.set_xlim(-0.32, 1.30)
    ax_a.set_ylim(-0.11, 1.13)
    ax_a.axis("off")
    ax_a.set_title(f"A. Thematic, Evidence & Funding Flows (2009–2026, n = {n09})", loc="left", pad=8)
    ax_a.text(
        -0.31,
        -0.035,
        "Excludes 57 pre-2009 records (2006–2008: 46 colic, 9 regurgitation, 2 multi-disorder)\n"
        "prior to database funding indexing; matches Table 1 Funding (2009+) denominators.",
        ha="left",
        va="top",
        fontsize=6.5,
        style="italic",
        color="#4B5563",
    )

    # --- Panel B: 2-Stage NB2 Forest Plot (2006–2024) ---
    ax_b = fig.add_subplot(gs[0, 1])
    n_mature = int(nb2_prim["model_2_adjusted"]["n"])
    m1_terms = {t["term"]: t for t in nb2_prim["model_1_total"]["main_terms"]}
    m2_terms = {t["term"]: t for t in nb2_prim["model_2_adjusted"]["main_terms"]}

    plot_order = [
        "disorder_group_reg[Regurgitation_Only]",
        "disorder_group_reg[Other_Rare_Early_DGBI_Single]",
        "disorder_group_reg[Multi_Disorder_Overlap]",
        "is_review_all",
        "is_guideline_consensus",
        "theme_biotic_formula",
        "is_industry_funded",
        "international_collab",
        "is_open_access",
        "source_origin[scopus_only]",
        "source_origin[wos_only]",
    ]
    # Add extra vertical breathing room above the 2 technical indexing-scale covariates
    ys = np.array([11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 1.25, 0.25], dtype=float)

    ax_b.axvline(1.0, color="#374151", linestyle="--", linewidth=1.2, zorder=1)
    ax_b.axhline(8.5, color="#E5E7EB", linestyle=":", linewidth=0.9)
    ax_b.axhline(6.5, color="#E5E7EB", linestyle=":", linewidth=0.9)
    ax_b.axhline(2.25, color="#9CA3AF", linestyle="-", linewidth=0.9)
    ax_b.axhspan(-0.4, 2.25, color="#F9FAFB", alpha=0.85, zorder=0)
    ax_b.text(
        0.135,
        1.92,
        "Indexing-scale adjustment (covariates)",
        ha="left",
        va="center",
        fontsize=7.2,
        style="italic",
        color="#6B7280",
        zorder=2,
    )

    for yp, term in zip(ys, plot_order):
        is_cov = term in COVARIATE_TERMS
        if term in m1_terms:
            r1 = m1_terms[term]
            irr1, l1, h1 = float(r1["irr"]), float(r1["ci_low"]), float(r1["ci_high"])
            ax_b.errorbar(
                irr1,
                yp + 0.16,
                xerr=[[max(0.0, irr1 - l1)], [max(0.0, h1 - irr1)]],
                fmt="o",
                color="#9CA3AF" if is_cov else OKABE_ITO["sky_blue"],
                markerfacecolor="white",
                markeredgecolor="#9CA3AF" if is_cov else OKABE_ITO["blue"],
                markeredgewidth=1.2 if is_cov else 1.4,
                markersize=5.0 if is_cov else 5.6,
                elinewidth=1.1 if is_cov else 1.3,
                capsize=2.0,
                alpha=0.75 if is_cov else 1.0,
                zorder=4,
            )
        if term in m2_terms:
            r2 = m2_terms[term]
            irr2, l2, h2 = float(r2["irr"]), float(r2["ci_low"]), float(r2["ci_high"])
            q2 = r2.get("q_value_fdr")
            if is_cov:
                col2 = "#6B7280"
                fweight = "normal"
                alpha2 = 0.80
            else:
                is_sig = q2 is not None and float(q2) < 0.05
                col2 = OKABE_ITO["vermilion"] if is_sig else "#374151"
                fweight = "bold" if is_sig else "normal"
                alpha2 = 1.0
            ax_b.errorbar(
                irr2,
                yp - 0.16,
                xerr=[[max(0.0, irr2 - l2)], [max(0.0, h2 - irr2)]],
                fmt="s",
                color=col2,
                markerfacecolor=col2,
                markersize=4.8 if is_cov else 5.4,
                elinewidth=1.2 if is_cov else 1.5,
                capsize=2.0,
                alpha=alpha2,
                zorder=5,
            )
            q_str = "q<0.001" if (q2 is not None and q2 < 0.001) else (f"q={q2:.3f}" if q2 is not None else "")
            ax_b.text(
                8.8,
                yp - 0.04,
                f"{irr2:.2f} ({l2:.2f}–{h2:.2f}) {q_str}",
                va="center",
                ha="left",
                fontsize=7.0 if is_cov else 7.1,
                color=col2,
                fontweight=fweight,
            )

    ax_b.set_xscale("log")
    ax_b.set_xlim(0.12, 8.5)
    ax_b.set_ylim(-0.4, 11.7)
    xticks_b = [0.15, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    ax_b.set_xticks(xticks_b)
    ax_b.set_xticklabels([f"{x:g}" for x in xticks_b], fontsize=8.0)
    ax_b.xaxis.set_minor_formatter(plt.NullFormatter())
    ax_b.xaxis.set_minor_locator(plt.NullLocator())
    ax_b.set_yticks(ys)
    yticklabels = [TERM_LABELS[t] for t in plot_order]
    ax_b.set_yticklabels(yticklabels, fontsize=7.8)
    for lbl_obj, term in zip(ax_b.get_yticklabels(), plot_order):
        if term in COVARIATE_TERMS:
            lbl_obj.set_color("#6B7280")
    ax_b.set_xlabel("Incidence Rate Ratio (IRR, 95% CI, log scale) — Categorical Year FE Included")
    ax_b.text(8.8, 11.55, "Model 2 IRR (95% CI) & BH-FDR q", ha="left", fontsize=7.5, fontweight="bold", color="#111827")
    ax_b.set_title(f"B. 2-Stage NB2 Citation Model (2006–2024, n = {n_mature})", loc="left", pad=8)

    h1_handle = plt.Line2D([0], [0], marker="o", color=OKABE_ITO["blue"], markerfacecolor="white", linestyle="-", markersize=5.2, label="Model 1 (Minimally adjusted)")
    h2_sig = plt.Line2D([0], [0], marker="s", color=OKABE_ITO["vermilion"], linestyle="-", markersize=5.2, label="Model 2 (Fully adjusted, q < 0.05)")
    h2_ns = plt.Line2D([0], [0], marker="s", color="#374151", linestyle="-", markersize=5.2, label="Model 2 (Fully adjusted, q ≥ 0.05)")
    h2_cov = plt.Line2D([0], [0], marker="s", color="#6B7280", linestyle="-", markersize=4.8, alpha=0.8, label="Indexing covariates")
    ax_b.legend(handles=[h1_handle, h2_sig, h2_ns, h2_cov], loc="lower left", bbox_to_anchor=(-0.05, -0.24), ncol=2, fontsize=7.0)

    fig.subplots_adjust(right=0.79)
    return save_figure_multi(fig, out_dir, "fig4_alluvial_forest")
