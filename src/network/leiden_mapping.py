"""Phase 4 Alt Grup 4.4.3a: Harmonized keyword co-occurrence network & Leiden clustering (N=754)."""

from __future__ import annotations

import itertools
import re
from collections import Counter, defaultdict
from typing import Any

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd

from src.stats._utils import as_str_list, assert_single_denominator

CHECK_TAGS = frozenset(
    {
        "humans",
        "human",
        "female",
        "male",
        "infant",
        "infants",
        "infant, newborn",
        "newborn",
        "child",
        "children",
        "child, preschool",
        "preschool child",
        "adolescent",
        "adult",
        "young adult",
        "middle aged",
        "aged",
        "animals",
        "animal",
        "pediatrics",
        "paediatrics",
        "article",
        "review",
        "major clinical study",
        "priority journal",
    }
)

PHASE4_SYNONYM_MAP = {
    "probiotic": "probiotics",
    "prebiotic": "prebiotics",
    "synbiotic": "synbiotics",
    "postbiotic": "postbiotics",
    "breast feeding": "breastfeeding",
    "breast-feeding": "breastfeeding",
    "gut microbiome": "gut microbiota",
    "intestinal microbiota": "gut microbiota",
    "intestinal microbiome": "gut microbiota",
    "gastrointestinal microbiome": "gut microbiota",
    "microbiota": "gut microbiota",
    "microbiome": "gut microbiota",
    "colic": "infant colic",
    "regurgitation": "infant regurgitation",
    "dyschezia": "infant dyschezia",
    "gastro-esophageal reflux": "gastroesophageal reflux",
    "gastro-oesophageal reflux": "gastroesophageal reflux",
    "gastroesophageal reflux disease": "gastroesophageal reflux",
    "gastro-oesophageal reflux disease": "gastroesophageal reflux",
    "gerd": "gastroesophageal reflux",
    "cow's milk allergy": "cow's milk protein allergy",
    "cows milk allergy": "cow's milk protein allergy",
    "cow milk allergy": "cow's milk protein allergy",
    "milk hypersensitivity": "cow's milk protein allergy",
    "cry": "crying",
    "functional gastrointestinal disorder": "functional gastrointestinal disorders",
    "double-blind method": "randomized controlled trial",
    "randomized controlled trials as topic": "randomized controlled trial",
    "randomized controlled trials": "randomized controlled trial",
    "rct": "randomized controlled trial",
    "l. rhamnosus": "lacticaseibacillus rhamnosus",
    "lactobacillus rhamnosus": "lacticaseibacillus rhamnosus",
    "lactobacillus rhamnosus gg": "lacticaseibacillus rhamnosus",
    "lactobacillus reuteri dsm 17938": "limosilactobacillus reuteri",
}

YEAR_ONLY_RE = re.compile(r"^\d{4}$")


def extract_harmonized_terms_per_paper(
    df: pd.DataFrame,
    lexicons: dict[str, Any],
) -> tuple[list[list[str]], dict[str, Any]]:
    """Harmonize Author Keywords + PubMed Keywords + MeSH Terms and strip generic check-tags."""
    assert_single_denominator(df)
    yaml_thesaurus = {
        str(k).strip().lower(): str(v).strip().lower()
        for k, v in (lexicons.get("keyword_thesaurus") or {}).items()
    }
    combined_map = {**yaml_thesaurus, **PHASE4_SYNONYM_MAP}

    def _norm_term(raw: str) -> str:
        t = " ".join(str(raw).split()).strip(" .,:;\"'").lower()
        if not t or YEAR_ONLY_RE.match(t):
            return ""
        # Apply up to 2 synonym passes (YAML thesaurus -> Phase 4 harmonization)
        t = combined_map.get(t, t)
        t = combined_map.get(t, t)
        return "" if t in CHECK_TAGS else t

    terms_per_paper: list[list[str]] = []
    papers_with_terms = 0
    raw_unique: set[str] = set()
    kept_unique: set[str] = set()

    for ak, pk, mk in zip(df["author_keywords"], df["pubmed_keywords"], df["mesh_terms"]):
        combined_raw = [*as_str_list(ak), *as_str_list(pk), *as_str_list(mk)]
        seen: set[str] = set()
        cleaned_list: list[str] = []
        for raw_kw in combined_raw:
            raw_low = " ".join(str(raw_kw).split()).strip(" .,:;\"'").lower()
            if raw_low:
                raw_unique.add(raw_low)
            norm = _norm_term(raw_kw)
            if norm and norm not in seen:
                seen.add(norm)
                cleaned_list.append(norm)
                kept_unique.add(norm)
        if cleaned_list:
            papers_with_terms += 1
        terms_per_paper.append(cleaned_list)

    meta = {
        "fixed_denominator_n": int(len(df)),
        "papers_with_harmonized_terms": papers_with_terms,
        "papers_with_terms_pct": round(100.0 * papers_with_terms / len(df), 2),
        "raw_unique_terms": int(len(raw_unique)),
        "harmonized_unique_terms": int(len(kept_unique)),
        "filtered_check_tags": sorted(CHECK_TAGS),
    }
    return terms_per_paper, meta


def build_leiden_keyword_network(
    df: pd.DataFrame,
    lexicons: dict[str, Any],
    min_freq: int = 5,
    min_edge_weight: int = 2,
    resolution: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Construct keyword co-occurrence network on N=754 and partition via Leiden algorithm."""
    n_total = assert_single_denominator(df)
    terms_per_paper, prep_meta = extract_harmonized_terms_per_paper(df, lexicons)

    term_freq: Counter[str] = Counter()
    term_years: defaultdict[str, list[int]] = defaultdict(list)
    term_ncis: defaultdict[str, list[float]] = defaultdict(list)
    term_groups: defaultdict[str, Counter[str]] = defaultdict(Counter)

    for terms, yr, nci_val, grp in zip(
        terms_per_paper,
        df["pub_year"].astype(int),
        df["nci"].astype(float),
        df["disorder_group"].astype(str),
    ):
        for t in terms:
            term_freq[t] += 1
            term_years[t].append(int(yr))
            term_ncis[t].append(float(nci_val))
            term_groups[t][grp] += 1

    eligible = {t for t, c in term_freq.items() if c >= min_freq}
    pair_weights: Counter[tuple[str, str]] = Counter()
    for terms in terms_per_paper:
        kept = sorted(t for t in terms if t in eligible)
        if len(kept) >= 2:
            for u, v in itertools.combinations(kept, 2):
                pair_weights[(u, v)] += 1

    kept_edges = {uv: w for uv, w in pair_weights.items() if w >= min_edge_weight}
    connected_nodes = {u for u, _ in kept_edges} | {v for _, v in kept_edges}
    nodes_sorted = sorted(connected_nodes, key=lambda t: (-term_freq[t], t))
    if not nodes_sorted:
        nodes_sorted = sorted(eligible, key=lambda t: (-term_freq[t], t))

    node_idx = {t: i for i, t in enumerate(nodes_sorted)}
    edges_sorted = sorted(kept_edges.keys(), key=lambda uv: (-kept_edges[uv], uv[0], uv[1]))

    g = ig.Graph(n=len(nodes_sorted), directed=False)
    if edges_sorted:
        g.add_edges([(node_idx[u], node_idx[v]) for u, v in edges_sorted])
        g.es["weight"] = [float(kept_edges[uv]) for uv in edges_sorted]

    if g.vcount() > 0 and g.ecount() > 0:
        part = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=resolution,
            seed=seed,
        )
        raw_comm = list(part.membership)
        modularity = round(float(part.modularity), 4)
        comm_sizes = Counter(raw_comm)
        comm_remap = {
            old_c: new_c
            for new_c, (old_c, _) in enumerate(
                sorted(comm_sizes.items(), key=lambda kv: (-kv[1], kv[0]))
            )
        }
        clusters = [comm_remap[c] for c in raw_comm]
    else:
        clusters = list(range(len(nodes_sorted)))
        modularity = 0.0

    tls_map: defaultdict[str, int] = defaultdict(int)
    deg_map: Counter[str] = Counter()
    for (u, v), w in kept_edges.items():
        tls_map[u] += int(w)
        tls_map[v] += int(w)
        deg_map[u] += 1
        deg_map[v] += 1

    node_rows: list[dict[str, Any]] = []
    for i, term in enumerate(nodes_sorted):
        dom_group = term_groups[term].most_common(1)[0][0]
        node_rows.append(
            {
                "term": term,
                "frequency": int(term_freq[term]),
                "degree": int(deg_map[term]),
                "tls": int(tls_map[term]),
                "avg_pub_year": round(float(np.mean(term_years[term])), 2),
                "median_nci": round(float(np.median(term_ncis[term])), 4),
                "cluster_id": int(clusters[i]),
                "dominant_disorder_group": dom_group,
            }
        )

    edge_rows = [
        {"source": u, "target": v, "weight": int(kept_edges[(u, v)])}
        for u, v in edges_sorted
    ]

    nodes_df = pd.DataFrame(node_rows)
    edges_df = pd.DataFrame(edge_rows)

    cluster_summaries: list[dict[str, Any]] = []
    if len(nodes_df) > 0:
        for cid, cdf in nodes_df.groupby("cluster_id"):
            cdf_s = cdf.sort_values(["frequency", "tls"], ascending=[False, False])
            cluster_summaries.append(
                {
                    "cluster_id": int(cid),
                    "nodes_n": int(len(cdf_s)),
                    "mean_avg_pub_year": round(float(cdf_s["avg_pub_year"].mean()), 2),
                    "total_frequency": int(cdf_s["frequency"].sum()),
                    "top_terms": cdf_s["term"].head(8).tolist(),
                }
            )
        cluster_summaries.sort(key=lambda c: c["cluster_id"])

    summary = {
        **prep_meta,
        "min_freq": min_freq,
        "min_edge_weight": min_edge_weight,
        "resolution": resolution,
        "seed": seed,
        "eligible_terms_n": int(len(eligible)),
        "network_nodes_n": int(len(nodes_df)),
        "network_edges_n": int(len(edges_df)),
        "leiden_modularity": modularity,
        "leiden_clusters_n": int(len(cluster_summaries)),
        "clusters": cluster_summaries,
    }
    return {
        "fixed_denominator_n": n_total,
        "terms_per_paper": terms_per_paper,
        "summary": summary,
        "nodes_df": nodes_df,
        "edges_df": edges_df,
    }
