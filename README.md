# Pediatric DGBI Scientometrics (2006–2026)

**Evidence Asymmetry and Citation Impact Across Early-Life Disorders of Gut-Brain Interaction (2006–2026): A Scientometric Study**

**Authors:**
- **Oguzhan Serin, MD, MSc** — Department of Pediatrics, Ankara Training and Research Hospital, Ankara, Türkiye ([ORCID: 0000-0002-3276-748X](https://orcid.org/0000-0002-3276-748X))
- **Resul Nebi Yüksel, MD** — Department of Pediatrics, Ankara Training and Research Hospital, Ankara, Türkiye ([ORCID: 0009-0003-2989-1126](https://orcid.org/0009-0003-2989-1126))

---

## Overview

This repository provides the reproducible computational pipeline, license-compliant analytic dataset (`N = 728` articles), derived summary tables, model outputs, and publication-grade figures for a 20-year dual-database (Web of Science Core Collection and Scopus) scientometric investigation of four early-life disorders of gut-brain interaction (DGBIs):
1. Infantile colic / infant distress syndrome (IDS)
2. Infant regurgitation
3. Infant dyschezia
4. Functional (toddler's) diarrhea
5. Multi-disorder / broad pediatric DGBI umbrella literature

The codebase evaluates four prespecified hypotheses across the fixed `N = 728` corpus (2006–2026):
- **H1:** Research output vs. community prevalence representation (**Observed-to-Expected [O/E] single-disorder share ratios**, `n = 634`: colic O/E `5.80` [range `3.00–10.46`], regurgitation `0.12`, dyschezia `0.06`, functional diarrhea `0.34` at the 0.6% European estimate [`0.21–0.48`], open above the 0.0% US survey floor; interpreted alongside evidence design rather than equating volume differences directly to clinical treatment gaps).
- **H2:** Evidence architecture (strict RCTs, review-to-RCT ratios, review-to-original ratios, inclusive overlap masking).
- **H3:** Commercial/mixed sponsorship vs. biotic/formula thematic focus (logistic and Firth-penalized multivariable models, 2009–2025, `n = 620`).
- **H4:** Rome III (2006–2015, `n = 248`) vs. Rome IV (2016–2025, `n = 429`) transitions alongside partial 2026 Rome V updates (`n = 51`), plus two-stage negative binomial (NB2) mature citation modeling (2006–2024, `n = 632`) and Leiden/Kleinberg thematic network analyses.

---

## Repository Structure

```text
├── config/                         # Search queries, disorder/theme/funding lexicons, study params, gold-recall benchmark
├── outputs/
│   ├── open_science/
│   │   ├── analytic_corpus_public_release.csv   # License-compliant N = 728 record-level analytic dataset
│   │   └── DATA_DICTIONARY.md                   # Variable definitions and compliance statement
│   ├── tables/
│   │   ├── Supplementary_Tables_S1_to_S6.xlsx   # Complete supplementary workbook (Tables S1, S2, S5, S6 & Datasets S3–S4)
│   │   └── table_*.csv / network_*.csv          # Aggregated descriptive, regression, sensitivity, and network tables
│   ├── reports/                                 # JSON statistical, validation, coverage, and consistency audit reports
│   └── figures/                                 # Figures 1–4 and S1–S3 (PNG, SVG, PDF; Fig. 4: NB2 citation forest plot; Fig. S3: alluvial flows)
├── src/
│   ├── audit/consistency_audit.py               # Single-denominator (N = 728) verification & supplement builder
│   ├── classify/                                # Rule-based screening, evidence hierarchy, themes/funding, NCI
│   ├── dedup/                                   # Deterministic 3-tier DOI/PMID/title-year-author deduplication
│   ├── enrich/                                  # PubMed, OpenAlex, and Crossref metadata enrichment clients
│   ├── ingest/                                  # WoSCC and Scopus parsers and search-execution auditing
│   ├── network/                                 # Collaboration networks, Bradford zones, Leiden clustering, Kleinberg bursts
│   ├── stats/                                   # Pediatric-offset trends, O/E prevalence representation, Fisher/Monte Carlo, Logit/Firth, NB2 models
│   └── viz/                                     # Matplotlib figure generators with colorblind-safe Okabe-Ito palette
├── tests/                                       # Unit, pipeline, and open-science release verification tests
├── pyproject.toml
├── run_pipeline.py
└── LICENSE
```

---

## Data Licensing & Copyright Compliance

In accordance with Clarivate (Web of Science Core Collection) and Elsevier (Scopus) database licensing terms:
- **Excluded:** Raw proprietary bibliographic exports, copyrighted publisher abstracts, verbatim funding/conflict-of-interest text strings, raw affiliation strings, and author email addresses are **not** redistributed in this repository (`data/` and raw edge lists are excluded).
- **Included:** [`outputs/open_science/analytic_corpus_public_release.csv`](outputs/open_science/analytic_corpus_public_release.csv) (`N = 728`) retains non-copyrightable identifiers (`doi`, `pmid`, `pub_year`) and all derived analytic classifications, normalized citation indices (`nci`), and sub-window flags needed to verify and reproduce all statistical tables, regression models, and sensitivity analyses. See [`outputs/open_science/DATA_DICTIONARY.md`](outputs/open_science/DATA_DICTIONARY.md) for the full schema.

---

## Quickstart

### 1. Environment setup (Python ≥ 3.12)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e .[dev]
```

### 2. Verify tests and open-science integrity

```bash
pytest -v
```

### 3. Inspect pipeline CLI

```bash
python run_pipeline.py --help
```

> **Note:** Full raw ingestion (`phase1-fetch`, `phase2-run`) requires licensed Web of Science / Scopus exports and institutional API credentials configured in a local `.env` file (excluded from version control). Downstream verification tests and open-science data checks run out of the box on the public release.

---

## Analytic Window Denominators (`N = 728`)

| Analytic Window | Scope | `n` | Excluded Records | Primary Use |
| :--- | :--- | :---: | :--- | :--- |
| Full analytic corpus | 2006–2026 | **728** | — | PRISMA flow, prevalence parity (H1), evidence architecture (H2) |
| Complete calendar years | 2006–2025 | **677** | 51 partial-year 2026 | Pediatric-offset trends, Rome III vs. IV (H4), Review logistic model |
| Funding descriptive window | 2009–2026 | **671** | 57 pre-2009 | Funding 2009+ descriptive summaries and alluvial pathways |
| Mature citation cohort | 2006–2024 | **632** | 45 (2025) + 51 (2026) | Median citations/NCI and two-stage NB2 citation models |
| Funding regression window | 2009–2025 | **620** | 57 (2006–2008) + 51 (2026) | Biotic/formula logistic regression (H3) |
| CoI descriptive window | 2017–2026 | **442** | 286 pre-2017 | Industry conflict-of-interest summaries |

---

## Release Notes (`v2.0.0`)

- Updated study title and H1 framing to the **Observed-to-Expected (O/E)** single-disorder share ratio framework (`n = 634`) alongside existing regression and sensitivity outputs.
- Split the former combined Figure 4 into standalone **`Fig. 4` (NB2 citation forest plot, `fig4_nb2_citation_forest`)** and **`Fig. S3` (2009–2026 thematic, evidence, and funding alluvial flows, `fig_s3_alluvial_flows`)** under `outputs/figures/`.
- Replaced journal-specific supplementary workbook naming with **`outputs/tables/Supplementary_Tables_S1_to_S6.xlsx`** and updated `outputs/open_science/DATA_DICTIONARY.md` with PubMed coverage (`587/728` with PMID; `141/728`, `19.4%` without) and the 3-article shared supplement-level DOI note (`10.1097/mpg.0000000000001220`).
- Added pinned dependency lockfile (`requirements_lock.txt`) for reproducible Python environment setup.

---

## License

- **Source code (`src/`, `tests/`, `run_pipeline.py`):** Released under the [MIT License](LICENSE).
- **Derived open-science dataset, summary tables, and figures (`outputs/`):** Released under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
