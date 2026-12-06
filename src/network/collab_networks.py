"""Phase 4 Alt Grup 4.4.1: Country, institution, and author collaboration networks on N=754."""

from __future__ import annotations

import itertools
import re
from collections import Counter, defaultdict
from typing import Any

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from unidecode import unidecode

from src.stats._utils import as_str_list, assert_single_denominator

BRACKET_AUTHOR_RE = re.compile(r"^\[[^\]]+\]\s*")
SCOPUS_INITIALS_RE = re.compile(r"^[A-Za-z](?:\.[A-Za-z])*\.?$|^[A-Z]{1,3}$")
PARTICLES = {
    "van",
    "von",
    "de",
    "del",
    "della",
    "di",
    "da",
    "dos",
    "du",
    "le",
    "la",
    "der",
    "den",
    "ter",
    "ten",
    "el",
    "al",
}

WOS_ABBREV_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bUniv\b\.?", re.IGNORECASE), "University"),
    (re.compile(r"\bHosp\b\.?", re.IGNORECASE), "Hospital"),
    (re.compile(r"\bMed Ctr\b\.?", re.IGNORECASE), "Medical Center"),
    (re.compile(r"\bMed Sch\b\.?", re.IGNORECASE), "Medical School"),
    (re.compile(r"\bInst\b\.?", re.IGNORECASE), "Institute"),
    (re.compile(r"\bChildrens\b", re.IGNORECASE), "Children's"),
    (re.compile(r"\bNatl\b\.?", re.IGNORECASE), "National"),
    (re.compile(r"\bHlth\b\.?", re.IGNORECASE), "Health"),
    (re.compile(r"\bSci\b\.?", re.IGNORECASE), "Sciences"),
    (re.compile(r"\bAcad\b\.?", re.IGNORECASE), "Academic"),
    (re.compile(r"\bRes\b\.?", re.IGNORECASE), "Research"),
    (re.compile(r"\bCtr\b\.?", re.IGNORECASE), "Center"),
    (re.compile(r"\bPediat\b\.?", re.IGNORECASE), "Pediatric"),
    (re.compile(r"\bPaediat\b\.?", re.IGNORECASE), "Paediatric"),
    (re.compile(r"\bColl\b\.?", re.IGNORECASE), "College"),
    (re.compile(r"\bClin\b\.?", re.IGNORECASE), "Clinic"),
    (re.compile(r"\bFed\b\.?", re.IGNORECASE), "Federal"),
    (re.compile(r"\bMed\b\.?", re.IGNORECASE), "Medical"),
    (re.compile(r"\bSt\b\.?", re.IGNORECASE), "Saint"),
    (re.compile(r"\bDept\b\.?", re.IGNORECASE), "Department"),
    (re.compile(r"\bDiv\b\.?", re.IGNORECASE), "Division"),
    (re.compile(r"\bGen\b\.?", re.IGNORECASE), "General"),
    (re.compile(r"\bChldrns\b\.?", re.IGNORECASE), "Children's"),
]

# Curated cross-database canonical hub mapping (WoS C1 vs Scopus/OpenAlex strings)
HUB_ALIAS_RULES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"(?:emma\s+(?:child|kinderziekenhuis)|(?:acad\w*\s+med\w*\s+cent\w*|acad\s+med\s+ctr).*amsterdam|amsterdam\s+umc|amsterdam\s+univ\w*\s+med|university\s+of\s+amsterdam)",
            re.IGNORECASE,
        ),
        "Amsterdam UMC (University of Amsterdam)",
    ),
    (re.compile(r"(?:vrije\s+univ\w*\s+brussel|universitair\s+ziekenhuis\s+brussel|uz\s+brussel|kidz\s+health\s+castle)", re.IGNORECASE), "Vrije Universiteit Brussel (UZ Brussel)"),
    (re.compile(r"(?:univ\w*\s+torino|turin\s+university|university\s+(?:of\s+)?turin|regina\s+margherita|citt[aà].*salute.*torino)", re.IGNORECASE), "University of Turin"),
    (re.compile(r"(?:aldo\s+moro|university\s+(?:of\s+)?bari)", re.IGNORECASE), "University of Bari Aldo Moro"),
    (re.compile(r"(?:univ\w*\s+insubria|del\s+ponte.*varese)", re.IGNORECASE), "University of Insubria"),
    (re.compile(r"(?:murdoch\s+children|royal\s+children'?s\s+hospital|university\s+(?:of\s+)?melbourne)", re.IGNORECASE), "University of Melbourne / MCRI"),
    (re.compile(r"(?:gothenburg\s+university|university\s+(?:of\s+)?gothenburg|sahlgrenska)", re.IGNORECASE), "University of Gothenburg"),
    (re.compile(r"(?:univ.*indonesia|university\s+(?:of\s+)?indonesia|cipto\s+mangunkusumo)", re.IGNORECASE), "University of Indonesia"),
    (re.compile(r"(?:mashhad\s+university\s+of\s+medical|mashhad\s+univ)", re.IGNORECASE), "Mashhad University of Medical Sciences"),
    (re.compile(r"(?:tehran\s+university\s+of\s+medical|tehran\s+univ|university\s+(?:of\s+)?tehran\s+medical\s+sciences)", re.IGNORECASE), "Tehran University of Medical Sciences"),
    (re.compile(r"(?:istanbul\s+univ.*cerrahpasa|cerrahpasa)", re.IGNORECASE), "Istanbul University-Cerrahpasa"),
    (re.compile(r"(?:university\s+of\s+north\s+carolina|unc\s+chapel\s+hill)", re.IGNORECASE), "University of North Carolina at Chapel Hill"),
    (re.compile(r"(?:nationwide\s+children)", re.IGNORECASE), "Nationwide Children's Hospital"),
    (re.compile(r"(?:karolinska)", re.IGNORECASE), "Karolinska Institutet"),
    (re.compile(r"(?:erasmus\s+mc|sophia\s+children.*rotterdam|erasmus\s+univ)", re.IGNORECASE), "Erasmus MC Rotterdam"),
    (re.compile(r"(?:federico\s+ii|university\s+(?:of\s+)?naples\s+federico)", re.IGNORECASE), "University of Naples Federico II"),
    (re.compile(r"(?:sapienza\s+university|univ.*roma\s+la\s+sapienza)", re.IGNORECASE), "Sapienza University of Rome"),
    (re.compile(r"(?:tel\s+aviv\s+univ|schneider\s+children.*israel)", re.IGNORECASE), "Tel Aviv University"),
    (re.compile(r"(?:monash\s+univ|monash\s+children)", re.IGNORECASE), "Monash University / Monash Children's Hospital"),
    (re.compile(r"(?:med(?:ical)?\s+univ(?:ersity)?\s+(?:of\s+)?warsaw)", re.IGNORECASE), "Medical University of Warsaw"),
    (re.compile(r"(?:university\s+(?:of\s+)?helsinki|helsinki\s+university\s+hospital)", re.IGNORECASE), "University of Helsinki"),
    (re.compile(r"(?:university\s+(?:of\s+)?turku|turku\s+university\s+hospital)", re.IGNORECASE), "University of Turku"),
    (re.compile(r"(?:great\s+ormond\s+street|ucl\s+great\s+ormond)", re.IGNORECASE), "UCL Great Ormond Street Institute of Child Health"),
    (re.compile(r"(?:university\s+(?:of\s+)?milan(?:o)?|universita\s+degli\s+studi\s+di\s+milano|irccs\s+ca\s+granda)", re.IGNORECASE), "University of Milan"),
    (re.compile(r"(?:university\s+(?:of\s+)?bologna|universita\s+di\s+bologna|alma\s+mater\s+studiorum.*bologna)", re.IGNORECASE), "University of Bologna"),
    (re.compile(r"(?:(?:saint|st\.?)\s+antonius\s+(?:hospital|ziekenhuis))", re.IGNORECASE), "Saint Antonius Hospital"),
    (re.compile(r"(?:danone\s+nutricia\s+research|nutricia\s+research)", re.IGNORECASE), "Danone Nutricia Research"),
    (re.compile(r"(?:saglik\s+bilimleri\s+universitesi|university\s+of\s+health\s+sciences|health\s+sciences\s+university)", re.IGNORECASE), "University of Health Sciences (Türkiye)"),
]

DEPT_PREFIX_RE = re.compile(
    r"^(?:department|dept|division|div|unit|section|sect|program|prog|faculty|fac|laboratory|lab|chair|service|ward|outpatient|school\s+of\s+med)\b",
    re.IGNORECASE,
)
UNIV_TOKEN_RE = re.compile(
    r"\b(?:university|universite|universidade|universita|universitat|universiteit|karolinska|erasmus)\b",
    re.IGNORECASE,
)
INST_TOKEN_RE = re.compile(
    r"\b(?:hospital|kinderziekenhuis|medical\s+center|medical\s+college|medical\s+school|college|academy|institute|clinic|foundation|irccs|umc|ap-hp|trust|policlinico)\b",
    re.IGNORECASE,
)
GEO_OR_POST_RE = re.compile(
    r"^(?:\d[\d\s-]*|p\.?o\.?\s*box.*|[A-Z]{1,2}-\d{4,}.*|usa|uk|england|scotland|italy|france|germany|spain|iran|turkey|türkiye|china|india|indonesia|australia|canada|brazil|netherlands|belgium|sweden|poland|israel|denmark|finland|switzerland)$",
    re.IGNORECASE,
)


def normalize_institution_name(raw_affil: str) -> str:
    """Extract and canonicalize the primary organization from a WoS C1 or Scopus affiliation string."""
    cleaned = BRACKET_AUTHOR_RE.sub("", str(raw_affil or "").strip()).strip()
    if not cleaned:
        return ""
    for pat, repl in WOS_ABBREV_RULES:
        cleaned = pat.sub(repl, cleaned)

    for pat, canonical in HUB_ALIAS_RULES:
        if pat.search(cleaned):
            return canonical

    segments = [" ".join(seg.split()).strip(" .") for seg in cleaned.split(",")]
    segments = [s for s in segments if s and not GEO_OR_POST_RE.match(s)]
    if not segments:
        return ""

    best_seg = segments[0]
    best_tier = -1
    for seg in segments:
        is_dept_head = bool(DEPT_PREFIX_RE.match(seg))
        if UNIV_TOKEN_RE.search(seg) and not is_dept_head:
            tier = 4
        elif INST_TOKEN_RE.search(seg) and not is_dept_head:
            tier = 3
        elif not is_dept_head and len(seg) > 3:
            tier = 2
        else:
            tier = 1
        if tier > best_tier:
            best_tier = tier
            best_seg = seg

    norm_seg = " ".join(unidecode(best_seg).split()).strip(" .")
    for pat, canonical in HUB_ALIAS_RULES:
        if pat.search(norm_seg):
            return canonical
    if norm_seg.isupper():
        norm_seg = norm_seg.title()
    return norm_seg


def extract_paper_institutions(raw_affils: Any) -> list[str]:
    """Return deduplicated canonical institutions per paper (prevents WoS+Scopus double counting)."""
    seen: set[str] = set()
    out: list[str] = []
    for item in as_str_list(raw_affils):
        no_brackets = BRACKET_AUTHOR_RE.sub("", item).strip()
        for part in no_brackets.split(";"):
            inst = normalize_institution_name(part)
            if inst and inst not in seen:
                seen.add(inst)
                out.append(inst)
    return out


def parse_author_key(raw_author: str) -> tuple[str, str]:
    """Parse WoS (`Surname, Given`), Scopus (`Surname F.M.`), or OpenAlex (`Given Surname`) name."""
    cleaned = " ".join(str(raw_author or "").split()).strip(" ;.")
    if not cleaned:
        return ("", "")

    if "," in cleaned:
        surname_part, given_part = cleaned.split(",", 1)
        surname = surname_part.strip()
        given = given_part.strip()
        alpha = re.findall(r"[A-Za-z]", unidecode(given))
        first_init = alpha[0].lower() if alpha else ""
    else:
        tokens = cleaned.split()
        if len(tokens) == 1:
            surname = tokens[0]
            first_init = ""
        elif SCOPUS_INITIALS_RE.match(tokens[-1]):
            surname = " ".join(tokens[:-1])
            alpha = re.findall(r"[A-Za-z]", unidecode(tokens[-1]))
            first_init = alpha[0].lower() if alpha else ""
        else:
            # OpenAlex style: Given [Middle] [particle] Surname
            surname_toks = [tokens[-1]]
            if len(tokens) >= 3 and unidecode(tokens[-2]).lower() in PARTICLES:
                surname_toks.insert(0, tokens[-2])
            surname = " ".join(surname_toks)
            alpha = re.findall(r"[A-Za-z]", unidecode(tokens[0]))
            first_init = alpha[0].lower() if alpha else ""

    norm_surname = re.sub(r"[^a-z\s]", " ", unidecode(surname).lower())
    norm_surname = " ".join(norm_surname.split())
    if not norm_surname:
        return ("", "")
    key = f"{norm_surname}|{first_init}"
    return (key, cleaned)


def canonicalize_authors_across_corpus(df: pd.DataFrame) -> list[list[str]]:
    """Build deterministic canonical display labels for authors and deduplicate per paper."""
    variants_by_key: dict[str, Counter[str]] = defaultdict(Counter)
    raw_keys_per_paper: list[list[str]] = []

    for auth_val in df["authors"]:
        paper_keys: list[str] = []
        seen_keys: set[str] = set()
        for raw_a in as_str_list(auth_val):
            key, disp = parse_author_key(raw_a)
            if not key:
                continue
            variants_by_key[key][disp] += 1
            if key not in seen_keys:
                seen_keys.add(key)
                paper_keys.append(key)
        raw_keys_per_paper.append(paper_keys)

    def _label_score(label: str, count: int) -> tuple[int, int, int, str]:
        has_comma = 1 if "," in label else 0
        given_part = label.split(",", 1)[1].strip() if "," in label else ""
        full_given = 1 if len(re.sub(r"[^A-Za-z]", "", given_part)) > 2 else 0
        return (has_comma + full_given, count, len(label), label)

    canonical_display: dict[str, str] = {}
    for key, counter in variants_by_key.items():
        best_label = max(counter.items(), key=lambda kv: _label_score(kv[0], kv[1]))[0]
        canonical_display[key] = best_label

    return [[canonical_display[k] for k in pkeys] for pkeys in raw_keys_per_paper]


def _compute_h_index(citations: list[int]) -> int:
    ordered = sorted((int(c) for c in citations), reverse=True)
    h = 0
    for idx, c in enumerate(ordered, start=1):
        if c >= idx:
            h = idx
        else:
            break
    return h


def build_collaboration_network(
    df: pd.DataFrame,
    entities_per_paper: list[list[str]],
    entity_level: str,
    top_n: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """Build weighted undirected collaboration graph, compute TLS, Leiden communities, and H-index."""
    n_total = assert_single_denominator(df)
    if len(entities_per_paper) != n_total:
        raise ValueError(f"Entity list length {len(entities_per_paper)} != corpus N={n_total}")

    pub_counts: Counter[str] = Counter()
    frac_pubs: defaultdict[str, float] = defaultdict(float)
    cit_lists: defaultdict[str, list[int]] = defaultdict(list)
    nci_lists: defaultdict[str, list[float]] = defaultdict(list)
    mcp_counts: Counter[str] = Counter()
    edge_weights: Counter[tuple[str, str]] = Counter()
    edge_frac_weights: defaultdict[tuple[str, str], float] = defaultdict(float)

    papers_with_entity = 0
    papers_multi_entity = 0

    citations_arr = df["primary_citations"].astype(int).tolist()
    nci_arr = df["nci"].astype(float).tolist()

    for ents_raw, cit, nci_val in zip(entities_per_paper, citations_arr, nci_arr):
        ents = sorted({e for e in ents_raw if e})
        m = len(ents)
        if m == 0:
            continue
        papers_with_entity += 1
        if m >= 2:
            papers_multi_entity += 1
        frac = 1.0 / float(m)
        for ent in ents:
            pub_counts[ent] += 1
            frac_pubs[ent] += frac
            cit_lists[ent].append(int(cit))
            nci_lists[ent].append(float(nci_val))
            if m >= 2:
                mcp_counts[ent] += 1
        if m >= 2:
            edge_frac = 1.0 / float(m - 1)
            for u, v in itertools.combinations(ents, 2):
                edge_weights[(u, v)] += 1
                edge_frac_weights[(u, v)] += edge_frac

    nodes_sorted = sorted(pub_counts.keys(), key=lambda x: (-pub_counts[x], -sum(cit_lists[x]), x))
    node_idx = {name: i for i, name in enumerate(nodes_sorted)}
    edges_sorted = sorted(edge_weights.keys(), key=lambda uv: (-edge_weights[uv], uv[0], uv[1]))

    g = ig.Graph(n=len(nodes_sorted), directed=False)
    if edges_sorted:
        g.add_edges([(node_idx[u], node_idx[v]) for u, v in edges_sorted])
        g.es["weight"] = [float(edge_weights[uv]) for uv in edges_sorted]

    if g.vcount() > 0 and g.ecount() > 0:
        partition = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=1.0,
            seed=seed,
        )
        raw_comm = list(partition.membership)
        modularity = round(float(partition.modularity), 4)
        comm_sizes = Counter(raw_comm)
        comm_remap = {
            old_c: new_c
            for new_c, (old_c, _) in enumerate(
                sorted(comm_sizes.items(), key=lambda kv: (-kv[1], kv[0]))
            )
        }
        leiden_comm = [comm_remap[c] for c in raw_comm]
        bw_raw = g.betweenness(directed=False)
        denom_bw = max(1.0, float((g.vcount() - 1) * (g.vcount() - 2) / 2.0)) if g.vcount() > 2 else 1.0
        betweenness = [round(float(b) / denom_bw, 5) for b in bw_raw]
    else:
        leiden_comm = list(range(len(nodes_sorted)))
        modularity = 0.0
        betweenness = [0.0] * len(nodes_sorted)

    tls_map: defaultdict[str, int] = defaultdict(int)
    deg_map: Counter[str] = Counter()
    for (u, v), w in edge_weights.items():
        tls_map[u] += int(w)
        tls_map[v] += int(w)
        deg_map[u] += 1
        deg_map[v] += 1

    node_rows: list[dict[str, Any]] = []
    for i, name in enumerate(nodes_sorted):
        pubs = int(pub_counts[name])
        cits = cit_lists[name]
        ncis = nci_lists[name]
        tot_cit = int(sum(cits))
        tls = int(tls_map[name])
        node_rows.append(
            {
                "rank": i + 1,
                "entity_level": entity_level,
                "entity": name,
                "publications": pubs,
                "fractional_publications": round(frac_pubs[name], 3),
                "total_citations": tot_cit,
                "mean_citations": round(tot_cit / pubs, 2) if pubs else 0.0,
                "median_nci": round(float(np.median(ncis)), 4) if ncis else 0.0,
                "mean_nci": round(float(np.mean(ncis)), 4) if ncis else 0.0,
                "h_index_in_corpus": _compute_h_index(cits),
                "mcp_count": int(mcp_counts[name]),
                "mcp_pct": round(100.0 * mcp_counts[name] / pubs, 2) if pubs else 0.0,
                "degree": int(deg_map[name]),
                "tls": tls,
                "tls_per_pub": round(tls / pubs, 3) if pubs else 0.0,
                "betweenness": betweenness[i],
                "leiden_community": int(leiden_comm[i]),
            }
        )

    edge_rows = [
        {
            "entity_level": entity_level,
            "source": u,
            "target": v,
            "weight": int(edge_weights[(u, v)]),
            "fractional_weight": round(edge_frac_weights[(u, v)], 4),
        }
        for u, v in edges_sorted
    ]

    nodes_df = pd.DataFrame(node_rows)
    edges_df = pd.DataFrame(edge_rows)
    summary = {
        "entity_level": entity_level,
        "fixed_denominator_n": n_total,
        "papers_with_entity": papers_with_entity,
        "papers_multi_entity": papers_multi_entity,
        "multi_entity_pct": round(100.0 * papers_multi_entity / max(1, papers_with_entity), 2),
        "unique_nodes": int(len(nodes_sorted)),
        "edges": int(len(edges_sorted)),
        "density": round(float(g.density()), 5) if g.vcount() > 1 else 0.0,
        "leiden_modularity": modularity,
        "leiden_communities": int(len(set(leiden_comm))) if nodes_sorted else 0,
        "top_10_preview": node_rows[:10],
    }
    return {
        "summary": summary,
        "top_df": nodes_df.head(top_n).copy(),
        "nodes_df": nodes_df,
        "edges_df": edges_df,
    }


def run_collaboration_networks(df: pd.DataFrame, seed: int = 42) -> dict[str, Any]:
    """Compute country, institution, and author collaboration networks on the exact N=754 corpus."""
    n_total = assert_single_denominator(df)
    country_lists = [sorted(set(as_str_list(c))) for c in df["countries"]]
    inst_lists = [extract_paper_institutions(a) for a in df["affiliations"]]
    author_lists = canonicalize_authors_across_corpus(df)

    countries_res = build_collaboration_network(df, country_lists, "country", top_n=25, seed=seed)
    insts_res = build_collaboration_network(df, inst_lists, "institution", top_n=25, seed=seed)
    authors_res = build_collaboration_network(df, author_lists, "author", top_n=25, seed=seed)

    return {
        "fixed_denominator_n": n_total,
        "country": countries_res,
        "institution": insts_res,
        "author": authors_res,
    }
