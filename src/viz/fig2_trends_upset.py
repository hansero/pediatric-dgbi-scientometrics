"""Figure 2: Pediatric-normalized publication trend, Rome era shift, and UpSet intersections."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.viz.style import (
    DISORDER_COLORS,
    DISORDER_LABELS,
    DISORDER_ORDER,
    OKABE_ITO,
    apply_publication_style,
    save_figure_multi,
)


def _wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n)))
    return (max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0))


def render_fig2_trends_upset(project_root: Path, out_dir: Path) -> dict[str, Any]:
    """Generate 3-panel publication trends, Rome III vs IV shares, and UpSet intersection figure."""
    apply_publication_style()

    df = pd.read_parquet(project_root / "data" / "processed" / "master_corpus.parquet")
    n_total = len(df)
    era_counts = df["rome_era"].value_counts().to_dict()
    n_rome3 = int(era_counts.get("Rome_III", 0))
    n_rome4 = int(era_counts.get("Rome_IV", 0))
    n_2026 = int(era_counts.get("Rome_V_Transition", 0))
    n_complete = int((df["pub_year"] <= 2025).sum())
    k_act = (
        df["has_colic"].astype(int)
        + df["has_regurgitation"].astype(int)
        + df["has_dyschezia"].astype(int)
        + df["has_func_diarrhea"].astype(int)
    )
    n_umb_single = int(((df["disorder_group"] == "Multi_Disorder_Overlap") & (k_act == 1)).sum())
    trends_json = json.loads(
        (project_root / "outputs" / "reports" / "phase4_trends_rrr_rome.json").read_text(encoding="utf-8")
    )
    ptrends = trends_json["pediatric_normalized_trends"]
    yearly = pd.DataFrame(ptrends["yearly_series"])
    ov = ptrends["overall_trend"]
    rome_primary = trends_json["rome_era_comparison"]["primary"]

    fig = plt.figure(figsize=(13.0, 8.9))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.08, 1.0], width_ratios=[1.08, 1.12], hspace=0.38, wspace=0.30)

    # --- Panel A: Dual-axis annual DGBI count + Pediatric-normalized rate + fitted offset trend ---
    ax_a = fig.add_subplot(gs[0, :])
    yrs = yearly["pub_year"].to_numpy(dtype=int)
    cnts = yearly["dgbi_n"].to_numpy(dtype=int)
    rates = yearly["rate_per_100k_pediatric"].to_numpy(dtype=float)
    ped_tot = yearly["pubmed_pediatric_total"].to_numpy(dtype=float)

    ymax_a = float(max(cnts)) * 1.32
    ymax_r = float(max(rates)) * 1.32

    bar_colors = [OKABE_ITO["blue"] if y <= 2025 else OKABE_ITO["sky_blue"] for y in yrs]
    bars = ax_a.bar(yrs, cnts, width=0.68, color=bar_colors, edgecolor="#1F2937", linewidth=0.5, alpha=0.86, zorder=2)
    bars[-1].set_hatch("///")

    ax_a.set_ylabel("DGBI Publications (n)", color=OKABE_ITO["blue"], fontweight="bold")
    ax_a.set_ylim(0, ymax_a)
    ax_a.set_xticks(yrs)
    ax_a.set_xticklabels([f"{y}*" if y == 2026 else str(y) for y in yrs], rotation=40, ha="right", fontsize=8.0)

    ax_r = ax_a.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color(OKABE_ITO["vermilion"])
    ax_r.plot(
        yrs,
        rates,
        color=OKABE_ITO["vermilion"],
        marker="o",
        markersize=4.8,
        linewidth=1.9,
        zorder=4,
        label="Observed rate per 100k pediatric papers",
    )

    # Fitted Poisson offset regression line across complete years 2006-2025
    pois = ov["poisson"]
    mask_comp = yrs <= 2025
    t_comp = yrs[mask_comp] - 2006.0
    beta = float(pois["beta_year"])
    mean_obs_log_rate = float(np.mean(np.log(np.maximum(cnts[mask_comp], 1e-6) / ped_tot[mask_comp])) - beta * np.mean(t_comp))
    fitted_rates_comp = 100000.0 * np.exp(mean_obs_log_rate + beta * t_comp)
    ax_r.plot(
        yrs[mask_comp],
        fitted_rates_comp,
        color="#7C2D12",
        linestyle="--",
        linewidth=1.5,
        zorder=5,
        label=f"Poisson offset trend (2006–2025): APC = +{ov['primary_apc_pct']:.2f}%/yr (ARR {ov['primary_arr']:.3f}, p < 0.001)",
    )

    ax_r.set_ylabel("Rate per 100,000 Pediatric Articles", color=OKABE_ITO["vermilion"], fontweight="bold")
    ax_r.set_ylim(0, ymax_r)
    ax_r.tick_params(axis="y", colors=OKABE_ITO["vermilion"])

    # Collision-aware bar count labels placed cleanly above bars (never obscured by orange line/markers)
    fit_map = dict(zip(yrs[mask_comp].tolist(), fitted_rates_comp.tolist()))
    scale_r_to_a = ymax_a / ymax_r
    for b, c, r_val, y_val in zip(bars, cnts, rates, yrs):
        xc = b.get_x() + b.get_width() / 2.0
        y_rate = r_val * scale_r_to_a
        y_fit = fit_map.get(int(y_val), -99.0) * scale_r_to_a
        if y_val == 2026:
            # Place neatly inside hatched bar well below the orange dot
            ax_a.text(
                xc,
                max(6.0, c * 0.48),
                str(c),
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color="#111827",
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.90),
                zorder=6,
            )
            continue

        y_above = c + 1.3
        # Early years (2006-2012) sit below the orange rate/trend lines, so place cleanly inside bar
        if y_val <= 2012:
            y_in = max(4.0, c - 4.2)
            ax_a.text(
                xc,
                y_in,
                str(c),
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color="white",
                zorder=6,
            )
            continue

        # Check if y_above collides with observed rate dot or fitted line
        if abs(y_above - y_rate) < 3.6 or abs(y_above - y_fit) < 2.6:
            y_hi = max(c, y_rate) + 3.1
            if y_hi < ymax_a * 0.88 and abs(y_hi - y_fit) >= 2.6:
                y_lbl = y_hi
            else:
                y_lbl = min(c - 4.2, min(y_rate, y_fit if y_fit > 0 else y_rate) - 4.2)
                y_lbl = max(4.0, y_lbl)
                ax_a.text(
                    xc,
                    y_lbl,
                    str(c),
                    ha="center",
                    va="center",
                    fontsize=7.3,
                    fontweight="bold",
                    color="white",
                    zorder=6,
                )
                continue
        else:
            y_lbl = y_above

        ax_a.text(
            xc,
            y_lbl,
            str(c),
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#111827",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.78),
            zorder=6,
        )

    ax_a.axvline(2015.5, color="#4B5563", linestyle=":", linewidth=1.2)
    ax_a.axvline(2025.5, color="#4B5563", linestyle=":", linewidth=1.2)
    ax_a.text(2010.5, ymax_a * 0.94, f"Rome III Era (2006–2015, n = {n_rome3})", ha="center", fontsize=8.3, color="#374151", fontweight="bold")
    ax_a.text(2020.5, ymax_a * 0.94, f"Rome IV Era (2016–2025, n = {n_rome4})", ha="center", fontsize=8.3, color="#374151", fontweight="bold")
    ax_a.text(2026.05, ymax_a * 0.96, f"2026*\n(n={n_2026})", ha="center", va="top", fontsize=7.3, color="#0369A1", fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))

    ax_a.set_title(f"A. Annual Output and Pediatric-Normalized Publication Rate (2006–2026, N = {n_total})", loc="left", pad=8)
    ax_r.legend(loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=8.0)

    # --- Panel B: Symmetric Rome III vs Rome IV Disorder Share Comparison ---
    ax_b = fig.add_subplot(gs[1, 0])
    ind_map = {r["indicator"]: r for r in rome_primary["indicators"]}
    y_pos = np.arange(len(DISORDER_ORDER))[::-1]
    bar_h = 0.35

    r3_pcts, r3_err_l, r3_err_h = [], [], []
    r4_pcts, r4_err_l, r4_err_h = [], [], []
    y_labels = []
    for g in DISORDER_ORDER:
        rec = ind_map[g]
        n3, k3 = int(rec["period1_n"]), int(rec["period1_k"])
        n4, k4 = int(rec["period2_n"]), int(rec["period2_k"])
        # Exact ratio prevents double-rounding mismatch (203/248 = 81.8548% -> 81.9%, matching Table 2)
        p3 = 100.0 * k3 / n3 if n3 > 0 else 0.0
        p4 = 100.0 * k4 / n4 if n4 > 0 else 0.0
        l3, h3 = _wilson_ci(k3, n3)
        l4, h4 = _wilson_ci(k4, n4)
        r3_pcts.append(p3)
        r3_err_l.append(max(0.0, p3 - l3))
        r3_err_h.append(max(0.0, h3 - p3))
        r4_pcts.append(p4)
        r4_err_l.append(max(0.0, p4 - l4))
        r4_err_h.append(max(0.0, h4 - p4))
        y_labels.append(DISORDER_LABELS[g])

    ax_b.barh(
        y_pos + bar_h / 2.0,
        r3_pcts,
        height=bar_h,
        color=OKABE_ITO["sky_blue"],
        edgecolor="#1F2937",
        linewidth=0.5,
        label=f"Rome III (2006–2015, n = {n_rome3})",
    )
    ax_b.errorbar(
        r3_pcts,
        y_pos + bar_h / 2.0,
        xerr=[r3_err_l, r3_err_h],
        fmt="none",
        ecolor="#1F2937",
        elinewidth=0.9,
        capsize=2.2,
    )
    ax_b.barh(
        y_pos - bar_h / 2.0,
        r4_pcts,
        height=bar_h,
        color=OKABE_ITO["blue"],
        edgecolor="#1F2937",
        linewidth=0.5,
        hatch="//",
        label=f"Rome IV (2016–2025, n = {n_rome4})",
    )
    ax_b.errorbar(
        r4_pcts,
        y_pos - bar_h / 2.0,
        xerr=[r4_err_l, r4_err_h],
        fmt="none",
        ecolor="#1F2937",
        elinewidth=0.9,
        capsize=2.2,
    )

    for idx, (g, yp) in enumerate(zip(DISORDER_ORDER, y_pos)):
        rec = ind_map[g]
        q = float(rec["fisher_q_value_fdr"])
        delta = float(rec["delta_pct_points"])
        max_x = max(r3_pcts[idx] + r3_err_h[idx], r4_pcts[idx] + r4_err_h[idx])
        if q < 0.001:
            lbl_txt = f"{r3_pcts[idx]:.1f}% → {r4_pcts[idx]:.1f}%\n({delta:+.1f} pp, q < 0.001)"
        elif q < 0.01:
            lbl_txt = f"{r3_pcts[idx]:.1f}% → {r4_pcts[idx]:.1f}%\n({delta:+.1f} pp, q = {q:.3f})"
        else:
            lbl_txt = f"{r3_pcts[idx]:.1f}% → {r4_pcts[idx]:.1f}%"
        ax_b.text(
            max_x + 1.8,
            yp,
            lbl_txt,
            va="center",
            ha="left",
            fontsize=7.3,
            color="#111827",
            linespacing=1.18,
            clip_on=False,
        )

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(y_labels, fontsize=8.2)
    ax_b.set_xlim(0, 108)
    ax_b.set_xticks([0, 20, 40, 60, 80, 100])
    ax_b.spines["bottom"].set_bounds(0, 100)
    ax_b.set_xlabel("Share of Period Publications (%) with 95% Wilson CI")
    ax_b.set_title("B. Rome III vs. Rome IV Shift (Omnibus p < 0.001)", loc="left", pad=8)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, fontsize=7.7)

    # --- Panel C: UpSet Plot across 4 core disorders (top observed combinations) ---
    gs_up = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], height_ratios=[2.1, 1.0], hspace=0.06)
    ax_up_bar = fig.add_subplot(gs_up[0])
    ax_up_mat = fig.add_subplot(gs_up[1], sharex=ax_up_bar)

    flag_cols = ["has_colic", "has_regurgitation", "has_dyschezia", "has_func_diarrhea"]
    flag_names = ["Infantile Colic / IDS", "Infant Regurgitation", "Infant Dyschezia", "Functional Diarrhea"]
    combos = (
        df.groupby(flag_cols, as_index=False)
        .size()
        .sort_values("size", ascending=False)
        .reset_index(drop=True)
    )
    if int(combos["size"].sum()) != len(df):
        raise ValueError("UpSet intersection counts do not sum to N.")

    xs = np.arange(len(combos))
    sizes = combos["size"].to_numpy(dtype=int)
    bar_cols = []
    for row in combos.itertuples():
        k_act_row = int(row.has_colic) + int(row.has_regurgitation) + int(row.has_dyschezia) + int(row.has_func_diarrhea)
        if k_act_row > 1:
            bar_cols.append(DISORDER_COLORS["Multi_Disorder_Overlap"])
        elif row.has_colic:
            bar_cols.append(DISORDER_COLORS["Colic_Only"])
        elif row.has_regurgitation:
            bar_cols.append(DISORDER_COLORS["Regurgitation_Only"])
        elif row.has_dyschezia:
            bar_cols.append(DISORDER_COLORS["Dyschezia_Only"])
        else:
            bar_cols.append(DISORDER_COLORS["FuncDiarrhea_Only"])

    ax_up_bar.bar(xs, sizes, width=0.62, color=bar_cols, edgecolor="#1F2937", linewidth=0.5)
    for x, s in zip(xs, sizes):
        ax_up_bar.text(x, s + 10, str(s), ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#111827")
    ax_up_bar.set_ylim(0, max(sizes) * 1.18)
    ax_up_bar.set_ylabel("Articles (n)", fontweight="bold")
    ax_up_bar.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_up_bar.spines["bottom"].set_visible(False)
    ax_up_bar.set_title(f"C. Disorder Focus Intersections (UpSet Matrix, N = {n_total})", loc="left", pad=8)

    # Matrix dots & connecting lines
    n_rows = len(flag_cols)
    for r_idx, col in enumerate(flag_cols):
        y_m = n_rows - 1 - r_idx
        active_flags = combos[col].to_numpy(dtype=bool)
        ax_up_mat.scatter(xs[~active_flags], [y_m] * int((~active_flags).sum()), s=36, color="#E5E7EB", zorder=2)
        ax_up_mat.scatter(xs[active_flags], [y_m] * int(active_flags.sum()), s=44, color="#111827", zorder=4)

    for x, row in zip(xs, combos.itertuples()):
        active_y = [n_rows - 1 - i for i, c in enumerate(flag_cols) if getattr(row, c)]
        if len(active_y) >= 2:
            ax_up_mat.plot([x, x], [min(active_y), max(active_y)], color="#111827", linewidth=1.6, zorder=3)

    ax_up_mat.set_yticks(list(range(n_rows))[::-1])
    ax_up_mat.set_yticklabels(flag_names, fontsize=8.0)
    ax_up_mat.set_ylim(-0.6, n_rows - 0.4)
    ax_up_mat.set_xticks([])
    ax_up_mat.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_up_mat.set_xlabel(
        f"Flag-Based Focus Intersections ({n_umb_single} single-flag umbrella articles grouped under Multi-Disorder / Umbrella in Table 1)",
        fontsize=7.6,
        labelpad=6,
    )
    ax_up_mat.spines["left"].set_visible(False)
    ax_up_mat.tick_params(axis="y", length=0)

    fig.text(
        0.01,
        0.005,
        f"*2026 represents the Rome V transition partial index year through export date; regression trends estimated on complete calendar years 2006–2025 (n = {n_complete}).",
        fontsize=7.6,
        color="#4B5563",
    )

    return save_figure_multi(fig, out_dir, "fig2_trends_rome_upset")
