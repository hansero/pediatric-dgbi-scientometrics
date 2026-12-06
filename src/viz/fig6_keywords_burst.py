"""Online Resource Fig. S2: Temporal keyword co-occurrence map and chronologically ordered Top 20 Kleinberg bursts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adjustText import adjust_text

from src.viz.style import OKABE_ITO, apply_publication_style, save_figure_multi


def _assign_non_overlapping_y(top_nodes: pd.DataFrame) -> np.ndarray:
    """Place nodes vertically by Leiden community band and frequency while separating close-year nodes."""
    n = len(top_nodes)
    xs = top_nodes["avg_pub_year"].to_numpy(dtype=float)
    cids = top_nodes["cluster_id"].to_numpy(dtype=int)
    freqs = top_nodes["frequency"].to_numpy(dtype=float)

    # Assign initial vertical target based on community + within-community rank to keep related terms nearby
    order_idx = np.lexsort((-freqs, xs, cids))
    ys = np.zeros(n, dtype=float)
    for rank_i, node_i in enumerate(order_idx):
        # Spread across [0.05, 0.95] deterministically
        ys[node_i] = 0.08 + 0.84 * (rank_i / max(1, n - 1))

    # Iterative deterministic vertical repulsion for pairs with nearby publication years
    x_span = max(1.0, float(xs.max() - xs.min()))
    for _ in range(180):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                dx_norm = abs(xs[i] - xs[j]) / x_span
                dy = ys[j] - ys[i]
                if dx_norm < 0.14 and abs(dy) < 0.085:
                    push = 0.012 * (1.0 - dx_norm / 0.14)
                    sign = 1.0 if dy >= 0 else -1.0
                    ys[i] -= sign * push
                    ys[j] += sign * push
                    moved = True
        ys = np.clip(ys, 0.04, 0.96)
        if not moved:
            break
    return ys


def render_fig6_keywords_burst(project_root: Path, out_dir: Path) -> dict[str, Any]:
    """Generate 2-panel Online Resource Fig. S2: time-ordered keyword map and chronological Kleinberg bursts."""
    apply_publication_style()

    nodes_df = pd.read_csv(project_root / "outputs" / "tables" / "network_keyword_nodes.csv")
    edges_df = pd.read_csv(project_root / "outputs" / "tables" / "network_keyword_edges.csv")
    burst_df = pd.read_csv(project_root / "outputs" / "tables" / "table_keyword_bursts_top20.csv")
    net_json = json.loads((project_root / "outputs" / "reports" / "phase4_networks_summary.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(14.8, 7.6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.18, 0.98], wspace=0.38)

    # --- Panel A: Temporal Keyword Co-Occurrence Map (x = Mean Publication Year) ---
    ax_a = fig.add_subplot(gs[0, 0])
    top_nodes = nodes_df.sort_values(["frequency", "tls"], ascending=[False, False]).head(40).reset_index(drop=True)
    term_set = set(top_nodes["term"])
    sub_e = (
        edges_df[edges_df["source"].isin(term_set) & edges_df["target"].isin(term_set)]
        .sort_values("weight", ascending=False)
        .head(120)
        .copy()
    )

    t_list = top_nodes["term"].tolist()
    idx_map = {t: i for i, t in enumerate(t_list)}
    avg_yrs = top_nodes["avg_pub_year"].to_numpy(dtype=float)
    freqs = top_nodes["frequency"].to_numpy(dtype=float)
    ys = _assign_non_overlapping_y(top_nodes)

    # Shared year bounds aligning x-axis and horizontal colorbar ticks exactly
    x_min = math.floor(float(avg_yrs.min()) * 2.0) / 2.0 - 0.35
    x_max = math.ceil(float(avg_yrs.max()) * 2.0) / 2.0 + 0.55
    yr_ticks = list(range(int(math.ceil(x_min)), int(math.floor(x_max)) + 1))
    vmin, vmax = x_min, x_max

    # Subtle vertical year guide lines
    for yt in yr_ticks:
        ax_a.axvline(yt, color="#F3F4F6", linewidth=0.9, zorder=0)

    # Draw co-occurrence edges subtly underneath
    if len(sub_e) > 0:
        max_w = float(sub_e["weight"].max())
        for erow in sub_e.itertuples():
            i1, i2 = idx_map[erow.source], idx_map[erow.target]
            ax_a.plot(
                [avg_yrs[i1], avg_yrs[i2]],
                [ys[i1], ys[i2]],
                color="#9CA3AF",
                linewidth=0.30 + 1.45 * (float(erow.weight) / max_w),
                alpha=0.22,
                zorder=1,
            )

    sc = ax_a.scatter(
        avg_yrs,
        ys,
        s=42.0 + 1.65 * freqs,
        c=avg_yrs,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        edgecolor="#111827",
        linewidth=0.65,
        alpha=0.93,
        zorder=3,
    )

    texts = []
    for i, row in enumerate(top_nodes.itertuples()):
        texts.append(
            ax_a.text(
                avg_yrs[i],
                ys[i],
                row.term,
                fontsize=6.8 if i >= 12 else 7.4,
                fontweight="bold" if i < 10 else "normal",
                color="#111827",
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.72),
                zorder=5,
            )
        )

    ax_a.set_xlim(x_min, x_max)
    ax_a.set_ylim(-0.04, 1.06)
    ax_a.set_xticks(yr_ticks)
    ax_a.set_xticklabels([str(y) for y in yr_ticks], fontsize=8.0)
    ax_a.set_yticks([])
    ax_a.spines["left"].set_visible(False)
    ax_a.set_xlabel("Mean Publication Year of Keyword Usage", fontsize=8.5, labelpad=4)

    adjust_text(
        texts,
        x=avg_yrs,
        y=ys,
        ax=ax_a,
        force_text=(0.95, 1.05),
        force_static=(0.75, 0.85),
        expand=(1.35, 1.48),
        arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.45),
    )

    # Align colorbar directly underneath the x-axis with identical year ticks
    cbar = fig.colorbar(sc, ax=ax_a, orientation="horizontal", fraction=0.036, pad=0.11, aspect=34)
    cbar.set_ticks(yr_ticks)
    cbar.set_ticklabels([str(y) for y in yr_ticks])
    cbar.ax.tick_params(labelsize=7.6)
    cbar.set_label("Mean Publication Year Color Scale", fontsize=7.8)

    lk = net_json["leiden_keywords"]
    ax_a.set_title(
        f"A. Temporal Keyword Co-Occurrence Map (Top 40 of {lk['network_nodes_n']} Terms)",
        loc="left",
        pad=10,
        fontsize=9.6,
    )

    # --- Panel B: Top 20 Kleinberg Keyword Bursts (Chronologically Ordered by Start Year) ---
    ax_b = fig.add_subplot(gs[0, 1])
    # Sort so earliest start_year (2006) sits at top (highest y) and newest (2022) at bottom (lowest y)
    b_top = burst_df.sort_values(
        ["start_year", "peak_year", "burst_strength"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    y_b = np.arange(len(b_top))

    for yp, row in enumerate(b_top.itertuples()):
        ax_b.plot([2006, 2026], [yp, yp], color="#E5E7EB", linewidth=3.2, solid_capstyle="round", zorder=1)
        ax_b.plot(
            [row.start_year - 0.35, row.end_year + 0.35],
            [yp, yp],
            color=OKABE_ITO["vermilion"],
            linewidth=5.4,
            solid_capstyle="butt",
            zorder=3,
            label="Active Kleinberg burst span" if yp == 0 else None,
        )
        ax_b.scatter(
            [row.peak_year],
            [yp],
            color=OKABE_ITO["orange"],
            edgecolor="#111827",
            linewidth=0.7,
            marker="D",
            s=30,
            zorder=4,
            label="Peak year" if yp == 0 else None,
        )
        ax_b.text(
            2026.7,
            yp,
            f"W = {row.burst_strength:.2f} (n={int(row.total_freq)})",
            va="center",
            ha="left",
            fontsize=7.2,
            color="#1F2937",
        )

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(b_top["term"].tolist(), fontsize=7.9)
    ax_b.set_xlim(2005.2, 2034.8)
    ax_b.set_ylim(-0.7, len(b_top) + 0.35)
    ax_b.set_xticks([2006, 2010, 2014, 2018, 2022, 2026])
    ax_b.set_xlabel("Publication Year Span (Baseline 2006–2026)")
    ax_b.axvline(2016, color="#4B5563", linestyle=":", linewidth=1.1, zorder=2)
    ax_b.text(
        2016.0,
        len(b_top) - 0.05,
        "Rome IV (2016)",
        ha="center",
        va="bottom",
        fontsize=7.4,
        fontweight="bold",
        color="#374151",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=5,
    )
    kb = net_json["keyword_bursts"]
    ax_b.set_title(
        f"B. Top 20 Kleinberg Term Bursts — Chronological (s={kb['s_param']}, gamma={kb['gamma_param']})",
        loc="left",
        pad=10,
        fontsize=9.5,
    )
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=2, fontsize=7.6)

    return save_figure_multi(fig, out_dir, "fig_s2_leiden_keywords_and_bursts")
