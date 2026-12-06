"""Phase 4 Alt Grup 4.2: Disorder-inclusive profiles, Table 1 Fisher/MC-chi2 tests, and Firth/MLE Logit (H2 & H3)."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src.classify.evidence_tier import compute_review_inflation_summary
from src.stats._utils import (
    Z_95,
    add_collapsed_disorder_reg_column,
    assert_single_denominator,
    bh_fdr,
    haldane_anscombe_or_ci,
    monte_carlo_chi2_test,
    round_opt,
)

EVIDENCE_TIERS = [
    "RCT_Clinical_Trial",
    "Prospective_Cohort_CrossSectional",
    "Retrospective_Other_Primary",
    "Systematic_Review_Meta",
    "Narrative_Review",
    "Guideline_Consensus",
]

PROFILE_BUCKETS = [
    "Single_Primary_Original",
    "Overlap_Primary_Original",
    "Single_Review_or_Guideline",
    "Umbrella_Overlap_Review_or_Guideline",
]


def _iqr_stats(series: pd.Series) -> tuple[float | None, float | None, float | None]:
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return (None, None, None)
    q25, med, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
    return (round(float(med), 4), round(float(q25), 4), round(float(q75), 4))


def compute_disorder_inclusive_evidence_profile(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute disorder-inclusive 4-bucket evidence profiles exposing umbrella masking (B.6)."""
    assert_single_denominator(df)
    specs = [
        ("Colic", "has_colic", "Colic_Only"),
        ("Regurgitation", "has_regurgitation", "Regurgitation_Only"),
        ("Dyschezia", "has_dyschezia", "Dyschezia_Only"),
        ("FuncDiarrhea", "has_func_diarrhea", "FuncDiarrhea_Only"),
    ]
    rows: list[dict[str, Any]] = []
    for label, flag_col, exc_label in specs:
        sub = df[df[flag_col].astype(bool)]
        inc_n = int(len(sub))
        exc_n = int((df["disorder_group"] == exc_label).sum())
        b_counts = {b: int((sub["evidence_profile_bucket"] == b).sum()) for b in PROFILE_BUCKETS}
        b_pcts = {b: round(100.0 * b_counts[b] / inc_n, 2) if inc_n else 0.0 for b in PROFILE_BUCKETS}

        any_rev_guide = (
            b_counts["Single_Review_or_Guideline"] + b_counts["Umbrella_Overlap_Review_or_Guideline"]
        )
        overlap_n = inc_n - exc_n
        rows.append(
            {
                "disorder": label,
                "inclusive_total": inc_n,
                "exclusive_only_n": exc_n,
                "overlap_n": overlap_n,
                "overlap_share_pct": round(100.0 * overlap_n / inc_n, 2) if inc_n else 0.0,
                **{f"{b}_n": b_counts[b] for b in PROFILE_BUCKETS},
                **{f"{b}_pct": b_pcts[b] for b in PROFILE_BUCKETS},
                "any_review_or_guideline_n": any_rev_guide,
                "any_review_or_guideline_pct": round(100.0 * any_rev_guide / inc_n, 2) if inc_n else 0.0,
                "umbrella_review_share_pct": b_pcts["Umbrella_Overlap_Review_or_Guideline"],
            }
        )
    return rows


def _run_indicator_group_tests(
    df: pd.DataFrame,
    groups: list[str],
    indicator_name: str,
    subset_mask: pd.Series,
    event_col: str,
    seed: int = 42,
) -> dict[str, Any]:
    sub = df[subset_mask]
    ct_rows = []
    group_counts: dict[str, dict[str, Any]] = {}
    for g in groups:
        gsub = sub[sub["disorder_group"] == g]
        n_g = int(len(gsub))
        k_g = int(gsub[event_col].astype(bool).sum()) if n_g else 0
        ct_rows.append([k_g, n_g - k_g])
        group_counts[g] = {
            "n": n_g,
            "k": k_g,
            "pct": round(100.0 * k_g / n_g, 2) if n_g else 0.0,
        }

    omnibus = monte_carlo_chi2_test(np.asarray(ct_rows, dtype=int), n_sim=10000, seed=seed)

    # Pairwise 2x2 exact Fisher tests with BH-FDR across the 10 group pairs
    pairwise_rows: list[dict[str, Any]] = []
    raw_ps: list[float | None] = []
    for g1, g2 in itertools.combinations(groups, 2):
        n1, k1 = group_counts[g1]["n"], group_counts[g1]["k"]
        n2, k2 = group_counts[g2]["n"], group_counts[g2]["k"]
        if n1 > 0 and n2 > 0:
            table_2x2 = [[k1, n1 - k1], [k2, n2 - k2]]
            odds_r, p_val = stats.fisher_exact(table_2x2, alternative="two-sided")
            ha = haldane_anscombe_or_ci(k1, n1 - k1, k2, n2 - k2)
            p_num: float | None = float(p_val)
            or_num = round_opt(float(odds_r), 4)
        else:
            p_num = None
            or_num = None
            ha = {"odds_ratio_haldane": None, "ci_low": None, "ci_high": None, "haldane_corrected": False}
        raw_ps.append(p_num)
        pairwise_rows.append(
            {
                "group_1": g1,
                "group_2": g2,
                "g1_k_n": f"{k1}/{n1}",
                "g2_k_n": f"{k2}/{n2}",
                "fisher_or": or_num,
                "p_value": p_num,
                **ha,
            }
        )

    q_vals = bh_fdr(raw_ps)
    for row, q in zip(pairwise_rows, q_vals):
        row["q_value_fdr"] = q

    # Planned H2/H3 contrast: Upper/Colic-Regurg vs Lower Self-Limiting (Dyschezia + FuncDiarrhea)
    high_g = sub[sub["disorder_group"].isin(["Colic_Only", "Regurgitation_Only"])]
    low_g = sub[sub["disorder_group"].isin(["Dyschezia_Only", "FuncDiarrhea_Only"])]
    nh, kh = int(len(high_g)), int(high_g[event_col].astype(bool).sum())
    nl, kl = int(len(low_g)), int(low_g[event_col].astype(bool).sum())
    if nh > 0 and nl > 0:
        c_or, c_p = stats.fisher_exact([[kh, nh - kh], [kl, nl - kl]], alternative="two-sided")
        c_ha = haldane_anscombe_or_ci(kh, nh - kh, kl, nl - kl)
        planned_contrast = {
            "contrast": "Colic+Regurg vs Dyschezia+FuncDiarrhea",
            "colic_regurg_k_n": f"{kh}/{nh}",
            "colic_regurg_pct": round(100.0 * kh / nh, 2),
            "dyschezia_funcdiarr_k_n": f"{kl}/{nl}",
            "dyschezia_funcdiarr_pct": round(100.0 * kl / nl, 2),
            "fisher_or": round_opt(float(c_or), 4),
            "fisher_p_value": float(c_p),
            **c_ha,
        }
    else:
        planned_contrast = None

    return {
        "indicator": indicator_name,
        "denominator_n": int(len(sub)),
        "group_counts": group_counts,
        "omnibus_5_group_test": omnibus,
        "planned_upper_vs_lower_contrast": planned_contrast,
        "pairwise_fisher_fdr": pairwise_rows,
    }


def compute_group_summary_and_tests(df: pd.DataFrame, study_params: dict[str, Any]) -> dict[str, Any]:
    """Build full Table 1 group summaries plus 5-group omnibus/pairwise tests (H2 & H3)."""
    n_total = assert_single_denominator(df)
    groups = list(study_params["disorder_groups"])
    ror_summary = compute_review_inflation_summary(df, groups)

    table1_rows: list[dict[str, Any]] = []
    for label in [*groups, "Overall"]:
        sub = df if label == "Overall" else df[df["disorder_group"] == label]
        n = int(len(sub))
        r_info = ror_summary[label]

        sub_2009 = sub[sub["is_funding_window_2009_plus"].astype(bool)]
        n_2009 = int(len(sub_2009))
        ind_2009_k = int(sub_2009["is_industry_funded"].astype(bool).sum()) if n_2009 else 0
        pub_2009_k = int((sub_2009["funding_category"] == "Public_Academic_NonProfit").sum()) if n_2009 else 0

        sub_2017 = sub[sub["is_coi_window_2017_plus"].astype(bool)]
        n_2017 = int(len(sub_2017))
        ind_coi_k = int(sub_2017["has_industry_coi"].astype(bool).sum()) if n_2017 else 0

        rcts = sub[sub["is_rct"].astype(bool)]
        n_rct = int(len(rcts))
        rct_reg_k = int(rcts["has_trial_registry"].astype(bool).sum()) if n_rct else 0

        med_cit, cit_q25, cit_q75 = _iqr_stats(sub["primary_citations"])
        med_nci, nci_q25, nci_q75 = _iqr_stats(sub["nci"])
        sub_mat = sub[sub["is_mature_citation_window"].astype(bool)]
        mat_cit, mat_q25, mat_q75 = _iqr_stats(sub_mat["primary_citations"])
        mat_nci, mat_nci_q25, mat_nci_q75 = _iqr_stats(sub_mat["nci"])

        tier_counts = {t: int((sub["evidence_tier"] == t).sum()) for t in EVIDENCE_TIERS}
        intl_k = int(sub["international_collab"].astype(bool).sum()) if n else 0
        oa_k = int(sub["is_open_access"].astype(bool).sum()) if n else 0

        row: dict[str, Any] = {
            "disorder_group": label,
            "n": n,
            "pct_of_corpus": round(100.0 * n / n_total, 2),
            **tier_counts,
            "primary_original": r_info["primary_original"],
            "all_reviews": r_info["all_reviews"],
            "ror": r_info["ror"],
            "narrative_ror": r_info["narrative_ror"],
            "review_to_rct": r_info["review_to_rct"],
            "rct_n": n_rct,
            "rct_pct": round(100.0 * n_rct / n, 2) if n else 0.0,
            "rct_with_registry": rct_reg_k,
            "rct_registry_pct": round(100.0 * rct_reg_k / n_rct, 2) if n_rct else 0.0,
            "theme_biotic_formula_n": int(sub["theme_biotic_formula"].astype(bool).sum()),
            "theme_biotic_formula_pct": round(100.0 * float(sub["theme_biotic_formula"].mean()), 2) if n else 0.0,
            "theme_pharma_n": int(sub["theme_pharma"].astype(bool).sum()),
            "theme_pharma_pct": round(100.0 * float(sub["theme_pharma"].mean()), 2) if n else 0.0,
            "theme_pathophys_microbiome_n": int(sub["theme_pathophys_microbiome"].astype(bool).sum()),
            "theme_pathophys_microbiome_pct": round(100.0 * float(sub["theme_pathophys_microbiome"].mean()), 2) if n else 0.0,
            "theme_epidemiology_psychosocial_n": int(sub["theme_epidemiology_psychosocial"].astype(bool).sum()),
            "theme_epidemiology_psychosocial_pct": round(100.0 * float(sub["theme_epidemiology_psychosocial"].mean()), 2) if n else 0.0,
            "funding_2009_n": n_2009,
            "industry_funded_2009_n": ind_2009_k,
            "industry_funded_2009_pct": round(100.0 * ind_2009_k / n_2009, 2) if n_2009 else 0.0,
            "public_funded_2009_n": pub_2009_k,
            "public_funded_2009_pct": round(100.0 * pub_2009_k / n_2009, 2) if n_2009 else 0.0,
            "coi_2017_n": n_2017,
            "industry_coi_2017_n": ind_coi_k,
            "industry_coi_2017_pct": round(100.0 * ind_coi_k / n_2017, 2) if n_2017 else 0.0,
            "international_collab_n": intl_k,
            "international_collab_pct": round(100.0 * intl_k / n, 2) if n else 0.0,
            "open_access_n": oa_k,
            "open_access_pct": round(100.0 * oa_k / n, 2) if n else 0.0,
            "median_citations": med_cit,
            "citations_q25": cit_q25,
            "citations_q75": cit_q75,
            "median_nci": med_nci,
            "nci_q25": nci_q25,
            "nci_q75": nci_q75,
            "mature_2006_2024_n": int(len(sub_mat)),
            "mature_median_citations": mat_cit,
            "mature_citations_q25": mat_q25,
            "mature_citations_q75": mat_q75,
            "mature_median_nci": mat_nci,
            "mature_nci_q25": mat_nci_q25,
            "mature_nci_q75": mat_nci_q75,
        }
        table1_rows.append(row)

    all_mask = pd.Series(True, index=df.index)
    test_specs = [
        ("is_review_all", all_mask, "is_review_all"),
        ("is_rct", all_mask, "is_rct"),
        ("has_trial_registry_within_rct", df["is_rct"].astype(bool), "has_trial_registry"),
        ("theme_biotic_formula", all_mask, "theme_biotic_formula"),
        ("theme_pharma", all_mask, "theme_pharma"),
        ("theme_pathophys_microbiome", all_mask, "theme_pathophys_microbiome"),
        ("theme_epidemiology_psychosocial", all_mask, "theme_epidemiology_psychosocial"),
        ("is_industry_funded_2009_plus", df["is_funding_window_2009_plus"].astype(bool), "is_industry_funded"),
        ("has_industry_coi_2017_plus", df["is_coi_window_2017_plus"].astype(bool), "has_industry_coi"),
    ]
    hypothesis_tests: dict[str, Any] = {}
    omnibus_ps: list[float | None] = []
    contrast_ps: list[float | None] = []
    ordered_names: list[str] = []

    for idx, (t_name, mask, col) in enumerate(test_specs):
        res = _run_indicator_group_tests(df, groups, t_name, mask, col, seed=42 + idx)
        hypothesis_tests[t_name] = res
        ordered_names.append(t_name)
        omnibus_ps.append(res["omnibus_5_group_test"]["p_value"])
        contrast = res.get("planned_upper_vs_lower_contrast")
        contrast_ps.append(contrast["fisher_p_value"] if contrast else None)

    omnibus_qs = bh_fdr(omnibus_ps)
    contrast_qs = bh_fdr(contrast_ps)
    for t_name, oq, cq in zip(ordered_names, omnibus_qs, contrast_qs):
        hypothesis_tests[t_name]["omnibus_5_group_test"]["q_value_fdr"] = oq
        if hypothesis_tests[t_name].get("planned_upper_vs_lower_contrast"):
            hypothesis_tests[t_name]["planned_upper_vs_lower_contrast"]["q_value_fdr"] = cq

    return {
        "fixed_denominator_n": n_total,
        "table_1_disorder_summary": table1_rows,
        "hypothesis_tests_5_group": hypothesis_tests,
    }


def fit_firth_logit(
    X: np.ndarray,
    y: np.ndarray,
    col_names: list[str],
    max_iter: int = 120,
    tol: float = 1e-7,
) -> dict[str, Any]:
    """Fit Firth's penalized MLE logistic regression via Heinze & Schemper (2002) Newton-Raphson."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n_obs, n_par = X_arr.shape
    beta = np.zeros(n_par, dtype=float)

    def _eval_state(b: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        eta = np.clip(X_arr @ b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-12)
        info = X_arr.T @ (w[:, None] * X_arr)
        sign, logdet = np.linalg.slogdet(info)
        if sign <= 0 or not np.isfinite(logdet):
            info = info + 1e-8 * np.eye(n_par)
            sign, logdet = np.linalg.slogdet(info)
        info_inv = np.linalg.pinv(info) if sign <= 0 else np.linalg.inv(info)
        hat = w * np.sum((X_arr @ info_inv) * X_arr, axis=1)
        loglik = float(np.sum(y_arr * eta - np.logaddexp(0.0, eta)) + 0.5 * logdet)
        u_star = X_arr.T @ (y_arr - p + hat * (0.5 - p))
        return loglik, u_star, info_inv, p, eta

    converged = False
    n_iter = 0
    ll_curr, u_curr, info_inv, _, _ = _eval_state(beta)

    for it in range(1, max_iter + 1):
        n_iter = it
        step = info_inv @ u_curr
        max_step = float(np.max(np.abs(step)))
        if max_step > 5.0:
            step = step * (5.0 / max_step)

        accepted = False
        scale = 1.0
        for _ in range(15):
            cand = beta + scale * step
            ll_cand, u_cand, inv_cand, _, _ = _eval_state(cand)
            if np.isfinite(ll_cand) and ll_cand >= ll_curr - 1e-8:
                delta = cand - beta
                beta = cand
                ll_curr, u_curr, info_inv = ll_cand, u_cand, inv_cand
                accepted = True
                if float(np.max(np.abs(delta))) < tol and float(np.max(np.abs(u_curr))) < 1e-4:
                    converged = True
                break
            scale *= 0.5

        if converged or not accepted:
            break

    diag_var = np.maximum(np.diag(info_inv), 1e-12)
    ses = np.sqrt(diag_var)
    pvals = [float(2.0 * stats.norm.sf(abs(b / s))) if s > 0 else 1.0 for b, s in zip(beta, ses)]
    qvals = bh_fdr([None] + pvals[1:])

    terms: list[dict[str, Any]] = []
    for i, name in enumerate(col_names):
        b = float(beta[i])
        s = float(ses[i])
        terms.append(
            {
                "term": name,
                "coef": round(b, 4),
                "se": round(s, 4),
                "odds_ratio": round(math.exp(b), 4),
                "ci_low": round(math.exp(b - Z_95 * s), 4),
                "ci_high": round(math.exp(b + Z_95 * s), 4),
                "z": round(b / s, 4) if s > 0 else 0.0,
                "p_value": float(pvals[i]),
                "q_value_fdr": qvals[i],
            }
        )

    return {
        "n": int(n_obs),
        "events": int(y_arr.sum()),
        "method": "Firth_Penalized_Logit",
        "converged": converged or n_iter < max_iter,
        "iterations": n_iter,
        "penalized_loglik": round(float(ll_curr), 3),
        "terms": terms,
    }


def _detect_separation_cells(df_sub: pd.DataFrame, y_col: str, check_cols: list[str]) -> list[str]:
    cells: list[str] = []
    y_vals = df_sub[y_col].astype(bool)
    for col in check_cols:
        for level, gdf in df_sub.groupby(col, dropna=False):
            n_lvl = int(len(gdf))
            if n_lvl == 0:
                continue
            ev = int(y_vals.loc[gdf.index].sum())
            if ev == 0 or ev == n_lvl:
                cells.append(f"{col}={level} ({ev}/{n_lvl})")
    return cells


def _fit_logit_with_firth_fallback(
    df_sub: pd.DataFrame,
    y_col: str,
    cat_specs: list[tuple[str, str, list[str]]],
    bin_cols: list[str],
    model_label: str,
) -> dict[str, Any]:
    design_cols: dict[str, np.ndarray] = {"Intercept": np.ones(len(df_sub), dtype=float)}
    check_cat_cols: list[str] = []

    for col, ref_val, ordered_levels in cat_specs:
        check_cat_cols.append(col)
        present = [lvl for lvl in ordered_levels if lvl != ref_val and (df_sub[col] == lvl).any()]
        for lvl in present:
            design_cols[f"{col}[{lvl}]"] = (df_sub[col] == lvl).astype(float).to_numpy()

    for bcol in bin_cols:
        arr = df_sub[bcol].astype(float).to_numpy()
        if np.ptp(arr) > 0:
            design_cols[bcol] = arr
            check_cat_cols.append(bcol)

    col_names = list(design_cols.keys())
    X = np.column_stack([design_cols[c] for c in col_names])
    y = df_sub[y_col].astype(int).to_numpy()

    sep_cells = _detect_separation_cells(df_sub, y_col, check_cat_cols)
    use_firth = len(sep_cells) > 0

    if not use_firth:
        try:
            mle_res = sm.Logit(y, X).fit(disp=False, maxiter=200)
            mle_converged = bool((mle_res.mle_retvals or {}).get("converged", True))
            max_abs_coef = float(np.max(np.abs(mle_res.params)))
            max_se = float(np.max(mle_res.bse))
            if mle_converged and np.all(np.isfinite(mle_res.bse)) and max_abs_coef <= 10.0 and max_se <= 10.0:
                pvals = [float(p) for p in mle_res.pvalues]
                qvals = bh_fdr([None] + pvals[1:])
                terms = []
                for i, name in enumerate(col_names):
                    b = float(mle_res.params[i])
                    s = float(mle_res.bse[i])
                    terms.append(
                        {
                            "term": name,
                            "coef": round(b, 4),
                            "se": round(s, 4),
                            "odds_ratio": round(math.exp(b), 4),
                            "ci_low": round(math.exp(b - Z_95 * s), 4),
                            "ci_high": round(math.exp(b + Z_95 * s), 4),
                            "z": round(float(mle_res.tvalues[i]), 4),
                            "p_value": pvals[i],
                            "q_value_fdr": qvals[i],
                        }
                    )
                return {
                    "model_label": model_label,
                    "outcome": y_col,
                    "n": int(len(df_sub)),
                    "events": int(y.sum()),
                    "method": "MLE_Logit",
                    "converged": True,
                    "separation_detected": False,
                    "separation_cells": [],
                    "pseudo_r2_mcfadden": round(float(mle_res.prsquared), 4),
                    "aic": round(float(mle_res.aic), 3),
                    "terms": terms,
                }
        except Exception:
            pass

    firth_res = fit_firth_logit(X, y, col_names)
    return {
        "model_label": model_label,
        "outcome": y_col,
        **firth_res,
        "separation_detected": True,
        "separation_cells": sep_cells,
    }


def _add_funding_3level_col(df_in: pd.DataFrame) -> pd.DataFrame:
    """Create 3-level categorical funding variable separating Public/Academic, Industry/Mixed, and Unreported."""
    out = df_in.copy()
    out["funding_3level"] = np.where(
        out["is_industry_funded"].astype(bool),
        "Industry_or_Mixed",
        np.where(
            out["funding_category"].astype(str) == "Public_Academic_NonProfit",
            "Public_Academic",
            "Unreported_or_Missing",
        ),
    )
    return out


def fit_logistic_models(df: pd.DataFrame) -> dict[str, Any]:
    """Fit Model L1 (is_review_all) and Model L2 (theme_biotic_formula) with Firth separation fallback.

    Model L2 primary specification operates on the verified 2009-2025 funding window (n=620)
    with a 3-level funding variable (Public_Academic [ref], Industry_or_Mixed, Unreported_or_Missing),
    accompanied by binary 2006-2025, binary 2009-2025, and reported-funding-only sensitivities.
    """
    assert_single_denominator(df)
    df_reg, disorder_levels, _ = add_collapsed_disorder_reg_column(df, min_events=15)
    df_reg = _add_funding_3level_col(df_reg)
    df_sym = df_reg[df_reg["rome_era"].isin(["Rome_III", "Rome_IV"])].copy()
    df_fund_sym = df_sym[df_sym["is_funding_window_2009_plus"].astype(bool)].copy()
    df_fund_reported = df_fund_sym[df_fund_sym["funding_3level"] != "Unreported_or_Missing"].copy()

    l1_primary = _fit_logit_with_firth_fallback(
        df_sub=df_sym,
        y_col="is_review_all",
        cat_specs=[
            ("disorder_group_reg", "Colic_Only", disorder_levels),
            ("rome_era", "Rome_III", ["Rome_III", "Rome_IV"]),
            ("source_origin", "both", ["both", "wos_only", "scopus_only"]),
        ],
        bin_cols=["international_collab"],
        model_label="Model_L1_Primary_Symmetric_Rome_III_IV",
    )
    l1_full = _fit_logit_with_firth_fallback(
        df_sub=df_reg,
        y_col="is_review_all",
        cat_specs=[
            ("disorder_group_reg", "Colic_Only", disorder_levels),
            ("rome_era", "Rome_III", ["Rome_III", "Rome_IV", "Rome_V_Transition"]),
            ("source_origin", "both", ["both", "wos_only", "scopus_only"]),
        ],
        bin_cols=["international_collab"],
        model_label="Model_L1_Full_Corpus_Incl_2026",
    )

    l2_primary_3level = _fit_logit_with_firth_fallback(
        df_sub=df_fund_sym,
        y_col="theme_biotic_formula",
        cat_specs=[
            ("disorder_group_reg", "Colic_Only", disorder_levels),
            ("rome_era", "Rome_III", ["Rome_III", "Rome_IV"]),
            ("funding_3level", "Public_Academic", ["Public_Academic", "Industry_or_Mixed", "Unreported_or_Missing"]),
        ],
        bin_cols=["is_rct"],
        model_label="Model_L2_Primary_FundingWindow_2009_2025_3Level",
    )
    l2_binary_2006_2025 = _fit_logit_with_firth_fallback(
        df_sub=df_sym,
        y_col="theme_biotic_formula",
        cat_specs=[
            ("disorder_group_reg", "Colic_Only", disorder_levels),
            ("rome_era", "Rome_III", ["Rome_III", "Rome_IV"]),
        ],
        bin_cols=["is_industry_funded", "is_rct"],
        model_label="Model_L2_Sensitivity_Binary_2006_2025",
    )
    l2_binary_2009_2025 = _fit_logit_with_firth_fallback(
        df_sub=df_fund_sym,
        y_col="theme_biotic_formula",
        cat_specs=[
            ("disorder_group_reg", "Colic_Only", disorder_levels),
            ("rome_era", "Rome_III", ["Rome_III", "Rome_IV"]),
        ],
        bin_cols=["is_industry_funded", "is_rct"],
        model_label="Model_L2_Sensitivity_Binary_2009_2025",
    )
    l2_reported_only = _fit_logit_with_firth_fallback(
        df_sub=df_fund_reported,
        y_col="theme_biotic_formula",
        cat_specs=[
            ("disorder_group_reg", "Colic_Only", disorder_levels),
            ("rome_era", "Rome_III", ["Rome_III", "Rome_IV"]),
        ],
        bin_cols=["is_industry_funded", "is_rct"],
        model_label="Model_L2_Sensitivity_ReportedFundingOnly_2009_2025",
    )

    return {
        "model_l1_is_review": {
            "primary_symmetric": l1_primary,
            "full_corpus_sensitivity": l1_full,
        },
        "model_l2_biotic_formula": {
            "primary_symmetric": l2_primary_3level,
            "funding_window_2009_plus_binary": l2_binary_2009_2025,
            "full_symmetric_2006_2025_binary": l2_binary_2006_2025,
            "reported_funding_only_2009_plus": l2_reported_only,
        },
    }
