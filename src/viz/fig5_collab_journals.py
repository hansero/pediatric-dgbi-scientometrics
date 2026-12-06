"""Online Resource Fig. S1: Collaboration networks (Countries & Institutions) and Journal Specialty Bridge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import igraph as ig
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adjustText import adjust_text

from src.viz.style import DISORDER_COLORS, DISORDER_LABELS, DISORDER_ORDER, OKABE_ITO, apply_publication_style, save_figure_multi

SPECIALTY_LABELS = {
    "General_Pediatrics": "General Pediatrics",
    "Pediatric_GI_Nutrition": "Pediatric GI & Nutrition",
    "Nutrition_Microbiome": "Nutrition & Microbiome",
    "Nursing_CAM_Allied": "Nursing & CAM / Allied",
    "Adult_GI_Neurogastro": "Adult GI / Neurogastroenterology",
    "General_Medicine_Other": "General Medicine & Other",
}

COMMUNITY_PALETTE = [
    OKABE_ITO["blue"],
    OKABE_ITO["vermilion"],
    OKABE_ITO["bluish_green"],
    OKABE_ITO["orange"],
    OKABE_ITO["reddish_purple"],
    OKABE_ITO["sky_blue"],
]


def _short_inst_label(ent: str) -> str:
    short = ent.replace("Vrije Universiteit Brussel (UZ Brussel)", "VUB / UZ Brussel")
    short = short.replace("Amsterdam UMC (University of Amsterdam)", "Amsterdam UMC")
    short = short.replace("Monash University / Monash Children's Hospital", "Monash Univ. / Children's")
    short = short.replace("Mashhad University of Medical Sciences", "Mashhad Univ. Med. Sci.")
    short = short.replace("Tehran University of Medical Sciences", "Tehran Univ. Med. Sci.")
    short = short.replace("Shahid Beheshti University of Medical Sciences", "Shahid Beheshti Univ.")
    short = short.replace("University of Health Sciences (Türkiye)", "Univ. Health Sci. (TR)")
    short = short.replace("Assistance Publique - Hopitaux de Paris", "AP-HP (Paris)")
    short = short.replace("Medical University of Warsaw", "Med. Univ. Warsaw")
    short = short.replace("University of ", "Univ. ")
    if len(short) > 28:
        short = short[:26] + "..."
    return short


def render_fig5_collab_journals(project_root: Path, out_dir: Path) -> dict[str, Any]:
    """Generate 3-panel Online Resource Fig. S1 for collaboration hubs and journal specialties."""
    apply_publication_style()

    c_df = pd.read_csv(project_root / "outputs" / "tables" / "table_collab_countries_top25.csv").head(15)
    inst_df = pd.read_csv(project_root / "outputs" / "tables" / "table_collab_institutions_top25.csv").head(22)
    inst_edges = pd.read_csv(project_root / "outputs" / "tables" / "network_institution_edges.csv")
    spec_df = pd.read_csv(project_root / "outputs" / "tables" / "table_journal_specialty_bridge.csv")
    net_json = json.loads((project_root / "outputs" / "reports" / "phase4_networks_summary.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(14.0, 9.4))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.18, 0.94], width_ratios=[1.08, 1.02], hspace=0.35, wspace=0.22)

    # --- Panel A: Shared-y two-strip layout (Publications bars | Normalized Collaboration Index) ---
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], width_ratios=[1.65, 1.0], wspace=0.10)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1], sharey=ax_a1)

    y_c = np.arange(len(c_df))[::-1]
    pubs = c_df["publications"].to_numpy(dtype=float)
    tls_pub = c_df["tls_per_pub"].to_numpy(dtype=float)

    ax_a1.barh(y_c, pubs, height=0.64, color=OKABE_ITO["blue"], alpha=0.84, edgecolor="#1F2937", linewidth=0.5)
    for yp, p in zip(y_c, pubs):
        ax_a1.text(p + 1.8, yp, str(int(p)), va="center", ha="left", fontsize=7.4, color="#111827")
    ax_a1.set_yticks(y_c)
    ax_a1.set_yticklabels(c_df["entity"].tolist(), fontsize=8.0)
    ax_a1.set_xlim(0, max(pubs) * 1.22)
    ax_a1.set_xlabel("Publications (n)", color=OKABE_ITO["blue"], fontweight="bold")
    ax_a1.set_title("A. Top 15 Contributing Countries (Output & Collaboration Index)", loc="left", pad=10)

    # Right sub-strip: lollipop + orange diamond for Normalized Collaboration Index
    ax_a2.grid(axis="x", color="#E5E7EB", linestyle="--", linewidth=0.6, zorder=0)
    for yp, val in zip(y_c, tls_pub):
        ax_a2.plot([0.0, val], [yp, yp], color="#FDBA74", linewidth=1.6, zorder=2)
    ax_a2.scatter(
        tls_pub,
        y_c,
        color=OKABE_ITO["vermilion"],
        edgecolor="white",
        linewidth=0.7,
        marker="D",
        s=38,
        zorder=4,
    )
    for yp, val in zip(y_c, tls_pub):
        ax_a2.text(val + 0.14, yp, f"{val:.1f}", va="center", ha="left", fontsize=7.0, color="#7C2D12")
    ax_a2.set_xlim(0, max(tls_pub) * 1.26)
    ax_a2.set_xlabel("Collab. Index (TLS / Pub)", color=OKABE_ITO["vermilion"], fontweight="bold", fontsize=8.6)
    ax_a2.tick_params(axis="y", left=False, labelleft=False)
    ax_a2.tick_params(axis="x", colors=OKABE_ITO["vermilion"], labelsize=8.0)
    ax_a2.spines["left"].set_color("#D1D5DB")

    # --- Panel B: Top 22 Deduplicated Institutions Network ---
    ax_b = fig.add_subplot(gs[0, 1])
    top_ents = inst_df["entity"].tolist()
    ent_set = set(top_ents)
    sub_e = inst_edges[
        inst_edges["source"].isin(ent_set) & inst_edges["target"].isin(ent_set) & (inst_edges["weight"] >= 2)
    ].copy()

    idx_map = {e: i for i, e in enumerate(top_ents)}
    g = ig.Graph(n=len(top_ents), directed=False)
    if len(sub_e) > 0:
        g.add_edges([(idx_map[s], idx_map[t]) for s, t in zip(sub_e["source"], sub_e["target"])])
        g.es["weight"] = sub_e["weight"].astype(float).tolist()

    rng = np.random.default_rng(42)
    init_coords = rng.normal(0.0, 1.0, size=(len(top_ents), 2)).tolist()
    layout = g.layout_fruchterman_reingold(
        weights=g.es["weight"] if g.ecount() > 0 else None,
        seed=init_coords,
        niter=450,
    )
    coords = np.asarray(layout.coords, dtype=float)

    if g.ecount() > 0:
        max_w = float(sub_e["weight"].max())
        for edge_row in sub_e.itertuples():
            i1, i2 = idx_map[edge_row.source], idx_map[edge_row.target]
            w_val = float(edge_row.weight)
            ax_b.plot(
                [coords[i1, 0], coords[i2, 0]],
                [coords[i1, 1], coords[i2, 1]],
                color="#9CA3AF",
                linewidth=0.6 + 2.2 * (w_val / max_w),
                alpha=0.45,
                zorder=1,
            )

    node_sizes = 55.0 + 7.5 * inst_df["publications"].to_numpy(dtype=float)
    node_cols = [COMMUNITY_PALETTE[int(c) % len(COMMUNITY_PALETTE)] for c in inst_df["leiden_community"]]
    ax_b.scatter(coords[:, 0], coords[:, 1], s=node_sizes, c=node_cols, edgecolor="white", linewidth=1.0, alpha=0.92, zorder=3)

    texts = []
    for i, ent in enumerate(top_ents):
        texts.append(
            ax_b.text(
                coords[i, 0],
                coords[i, 1],
                _short_inst_label(ent),
                fontsize=6.4,
                color="#111827",
                fontweight="bold" if i < 6 else "normal",
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.72),
                zorder=5,
            )
        )

    pad_x = max(0.90, 0.30 * (coords[:, 0].max() - coords[:, 0].min()))
    pad_y = max(0.85, 0.28 * (coords[:, 1].max() - coords[:, 1].min()))
    ax_b.set_xlim(coords[:, 0].min() - pad_x, coords[:, 0].max() + pad_x)
    ax_b.set_ylim(coords[:, 1].min() - pad_y, coords[:, 1].max() + pad_y)
    adjust_text(
        texts,
        x=coords[:, 0],
        y=coords[:, 1],
        ax=ax_b,
        force_text=(0.95, 1.05),
        force_static=(0.75, 0.85),
        expand=(1.45, 1.55),
        arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.45),
    )
    ax_b.axis("off")
    inst_sum = net_json["collaboration"]["institution"]
    ax_b.set_title(
        f"B. Leading Institutional Network (Top 22 of {inst_sum['unique_nodes']:,}; Edges >= 2 Papers)",
        loc="left",
        pad=10,
    )

    # --- Panel C: 6 Journal Specialty Bridge 100% Stacked Disorder Composition ---
    ax_c = fig.add_subplot(gs[1, :])
    spec_s = spec_df.sort_values("articles", ascending=True).reset_index(drop=True)
    y_s = np.arange(len(spec_s))
    lefts = np.zeros(len(spec_s), dtype=float)

    for g_key in DISORDER_ORDER:
        pct_col = f"{g_key}_pct"
        vals = spec_s[pct_col].to_numpy(dtype=float)
        ax_c.barh(
            y_s,
            vals,
            left=lefts,
            height=0.58,
            color=DISORDER_COLORS[g_key],
            edgecolor="white",
            linewidth=0.6,
            label=DISORDER_LABELS[g_key],
        )
        for yp, lv, wv in zip(y_s, lefts, vals):
            if wv >= 9.0:
                tcol = "white" if g_key in ("Colic_Only", "Dyschezia_Only", "Multi_Disorder_Overlap") else "#111827"
                ax_c.text(lv + wv / 2.0, yp, f"{wv:.1f}%", ha="center", va="center", fontsize=7.4, fontweight="bold", color=tcol)
        lefts += vals

    for yp, row in enumerate(spec_s.itertuples()):
        ax_c.text(
            101.5,
            yp,
            f"n = {int(row.articles)} ({row.pct_of_corpus:.1f}%) | {int(row.unique_journals_n)} journals | Med NCI = {row.median_nci:.2f}",
            va="center",
            ha="left",
            fontsize=7.6,
            color="#1F2937",
        )

    ax_c.set_yticks(y_s)
    ax_c.set_yticklabels([SPECIALTY_LABELS.get(s, s) for s in spec_s["journal_specialty"]], fontsize=8.4)
    ax_c.set_xlim(0, 146)
    ax_c.set_xticks([0, 20, 40, 60, 80, 100])
    ax_c.spines["bottom"].set_bounds(0, 100)
    ax_c.set_xlabel("Share of Specialty Articles by Disorder Group (%)")
    ax_c.set_title("C. Disorder Composition by Journal Specialty", loc="left", pad=8)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.38, -0.18), ncol=5, fontsize=7.8)

    return save_figure_multi(fig, out_dir, "fig_s1_collab_and_journal_bridge")
