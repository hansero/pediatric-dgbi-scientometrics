"""Phase 4 Alt Grup 4.3: Nonparametric citations, overdispersion diagnostics, 2-stage NB2, S1-S5, and Table 5."""

from __future__ import annotations

import html
import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
import scikit_posthocs as sp
import statsmodels.api as sm
from scipy import stats
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP

from src.network.journal_ecosystem import normalize_journal_name
from src.stats._utils import (
    Z_95,
    add_collapsed_disorder_reg_column,
    as_str_list,
    assert_single_denominator,
    bh_fdr,
    round_opt,
)


def _nonparametric_block(sub: pd.DataFrame, val_col: str, groups: list[str]) -> dict[str, Any]:
    work = sub[["disorder_group", val_col]].copy()
    work[val_col] = pd.to_numeric(work[val_col], errors="coerce")
    work = work.dropna(subset=[val_col])

    group_stats: list[dict[str, Any]] = []
    samples: list[np.ndarray] = []
    active_groups: list[str] = []
    for g in groups:
        vals = work.loc[work["disorder_group"] == g, val_col].to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        samples.append(vals)
        active_groups.append(g)
        q25, med, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
        zeros = int((vals == 0.0).sum())
        group_stats.append(
            {
                "disorder_group": g,
                "n": int(len(vals)),
                "median": round(float(med), 4),
                "q25": round(float(q25), 4),
                "q75": round(float(q75), 4),
                "iqr": round(float(q75 - q25), 4),
                "mean": round(float(np.mean(vals)), 4),
                "sd": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
                "zero_n": zeros,
                "zero_pct": round(100.0 * zeros / len(vals), 2),
            }
        )

    if len(samples) >= 2:
        h_stat, kw_p = stats.kruskal(*samples)
        dunn_df = sp.posthoc_dunn(work, val_col=val_col, group_col="disorder_group", p_adjust="fdr_bh")
        dunn_pairs = [
            {
                "group_1": g1,
                "group_2": g2,
                "q_value_dunn_fdr": float(dunn_df.loc[g1, g2]),
            }
            for g1, g2 in itertools.combinations(active_groups, 2)
        ]
    else:
        h_stat, kw_p, dunn_pairs = 0.0, 1.0, []

    return {
        "metric": val_col,
        "n": int(len(work)),
        "kruskal_h": round(float(h_stat), 4),
        "kruskal_p": float(kw_p),
        "group_stats": group_stats,
        "dunn_pairwise_fdr": dunn_pairs,
    }


def compute_nonparametric_citation_tests(df: pd.DataFrame, study_params: dict[str, Any]) -> dict[str, Any]:
    """Run Kruskal-Wallis and BH-FDR Dunn post-hoc tests on raw citations and source-within NCI."""
    n_total = assert_single_denominator(df)
    groups = list(study_params["disorder_groups"])
    mature = df[df["is_mature_citation_window"].astype(bool)].copy()
    return {
        "fixed_denominator_n": n_total,
        "mature_2006_2024": {
            "primary_citations": _nonparametric_block(mature, "primary_citations", groups),
            "nci": _nonparametric_block(mature, "nci", groups),
        },
        "full_corpus_2006_2026": {
            "primary_citations": _nonparametric_block(df, "primary_citations", groups),
            "nci": _nonparametric_block(df, "nci", groups),
        },
    }


def _build_count_design(
    df_sub: pd.DataFrame,
    group_col: str,
    ref_group: str,
    cat_cols: list[tuple[str, str]],
    bin_cols: list[str],
    include_year_fe: bool = True,
) -> tuple[np.ndarray, list[str], int | None]:
    design: dict[str, np.ndarray] = {"Intercept": np.ones(len(df_sub), dtype=float)}

    g_vals = [str(x) for x in df_sub[group_col].unique()]
    ordered_groups = [g for g in g_vals if g != ref_group]
    # Keep deterministic disorder ordering
    preferred_order = [
        "Colic_Only",
        "Colic",
        "Regurgitation_Only",
        "Regurgitation",
        "Other_Rare_Early_DGBI_Single",
        "Dyschezia_Only",
        "Dyschezia",
        "FuncDiarrhea_Only",
        "FuncDiarrhea",
        "Multi_Disorder_Overlap",
    ]
    ordered_groups = sorted(
        ordered_groups,
        key=lambda x: (preferred_order.index(x) if x in preferred_order else 999, x),
    )
    for lvl in ordered_groups:
        design[f"{group_col}[{lvl}]"] = (df_sub[group_col] == lvl).astype(float).to_numpy()

    for col, ref_val in cat_cols:
        if col not in df_sub.columns:
            continue
        lvls = sorted(str(v) for v in df_sub[col].dropna().unique() if str(v) != ref_val)
        for lvl in lvls:
            design[f"{col}[{lvl}]"] = (df_sub[col].astype(str) == lvl).astype(float).to_numpy()

    for bcol in bin_cols:
        if bcol not in df_sub.columns:
            continue
        arr = df_sub[bcol].astype(float).to_numpy()
        if np.ptp(arr) > 0:
            design[bcol] = arr

    ref_year: int | None = None
    if include_year_fe and "pub_year" in df_sub.columns:
        years = sorted(int(y) for y in df_sub["pub_year"].dropna().unique())
        if len(years) >= 2:
            ref_year = years[0]
            for yr in years[1:]:
                design[f"pub_year[{yr}]"] = (df_sub["pub_year"].astype(int) == yr).astype(float).to_numpy()

    col_names = list(design.keys())
    X = np.column_stack([design[c] for c in col_names])
    return X, col_names, ref_year


def _fit_nb2_core(
    y: np.ndarray,
    X: np.ndarray,
    col_names: list[str],
    weights: np.ndarray | None = None,
    cluster_groups: np.ndarray | None = None,
    include_year_terms_in_fdr: bool = False,
) -> dict[str, Any]:
    y_arr = np.asarray(y, dtype=float)
    X_arr = np.asarray(X, dtype=float)
    n_obs = int(len(y_arr))
    n_cols = int(X_arr.shape[1])

    if weights is not None:
        w_arr = np.asarray(weights, dtype=float)
        p_res = sm.GLM(y_arr, X_arr, family=sm.families.Poisson(), var_weights=w_arr).fit()
        mu_p = np.maximum(np.asarray(p_res.mu, dtype=float), 1e-6)
        resid_sq = ((y_arr - mu_p) ** 2 - y_arr) / (mu_p**2)
        alpha_hat = float(np.clip(np.average(resid_sq, weights=w_arr), 0.05, 10.0))
        nb_res = sm.GLM(
            y_arr,
            X_arr,
            family=sm.families.NegativeBinomial(alpha=alpha_hat),
            var_weights=w_arr,
        ).fit()
        params = np.asarray(nb_res.params, dtype=float)
        if cluster_groups is not None:
            # Analytic Liang-Zeger cluster-robust sandwich for weighted NB2 GLM (log link)
            mu_nb = np.maximum(np.asarray(nb_res.mu, dtype=float), 1e-9)
            denom = 1.0 + alpha_hat * mu_nb
            w_irls = w_arr * (mu_nb / denom)
            hess = X_arr.T @ (w_irls[:, None] * X_arr)
            bread = np.linalg.pinv(hess)
            row_scores = ((w_arr * (y_arr - mu_nb) / denom)[:, None]) * X_arr
            cg = np.asarray(cluster_groups)
            _, inverse_idx = np.unique(cg, return_inverse=True)
            n_clusters = int(inverse_idx.max()) + 1
            cluster_scores = np.zeros((n_clusters, n_cols), dtype=float)
            np.add.at(cluster_scores, inverse_idx, row_scores)
            meat = cluster_scores.T @ cluster_scores
            dof_adj = float(n_clusters) / max(1.0, float(n_clusters - 1))
            cov_cl = dof_adj * (bread @ meat @ bread)
            bse = np.sqrt(np.maximum(np.diag(cov_cl), 1e-12))
            tvals = [float(params[i] / bse[i]) for i in range(n_cols)]
            pvals = [float(2.0 * stats.norm.sf(abs(z_i))) for z_i in tvals]
            estimator = "NB2_GLM_Weighted_ClusterSandwich"
        else:
            bse = np.asarray(nb_res.bse, dtype=float)
            pvals = [float(p) for p in nb_res.pvalues]
            tvals = [float(t) for t in nb_res.tvalues]
            estimator = "NB2_GLM_Weighted"
        llf = float(nb_res.llf)
        aic = float(nb_res.aic)
        converged = bool(getattr(nb_res, "converged", True))
        alpha_val = alpha_hat
    else:
        p_res = sm.GLM(y_arr, X_arr, family=sm.families.Poisson()).fit()
        mu_p = np.maximum(np.asarray(p_res.mu, dtype=float), 1e-6)
        alpha_mom = float(np.clip(np.mean(((y_arr - mu_p) ** 2 - y_arr) / (mu_p**2)), 0.05, 5.0))
        start_params = np.concatenate([np.asarray(p_res.params, dtype=float), [alpha_mom]])

        main_idx = [
            i for i, c in enumerate(col_names) if c != "Intercept" and not c.startswith("pub_year[")
        ]

        chosen_mle = None
        chosen_method = None
        for method in ("bfgs", "lbfgs", "powell"):
            try:
                mod = sm.NegativeBinomial(y_arr, X_arr, loglike_method="nb2")
                cand = mod.fit(start_params=start_params, method=method, maxiter=600, disp=False)
                conv = bool((cand.mle_retvals or {}).get("converged", True))
                bse_main = np.asarray(cand.bse[:n_cols], dtype=float)[main_idx] if main_idx else np.array([0.1])
                if conv and np.all(np.isfinite(cand.bse[:n_cols])) and float(np.max(bse_main)) < 10.0:
                    chosen_mle = cand
                    chosen_method = method
                    break
            except Exception:
                continue

        if chosen_mle is not None:
            estimator = f"NB2_MLE_{chosen_method}"
            params = np.asarray(chosen_mle.params[:n_cols], dtype=float)
            bse = np.asarray(chosen_mle.bse[:n_cols], dtype=float)
            pvals = [float(p) for p in chosen_mle.pvalues[:n_cols]]
            tvals = [float(t) for t in chosen_mle.tvalues[:n_cols]]
            llf = float(chosen_mle.llf)
            aic = float(chosen_mle.aic)
            converged = True
            alpha_val = float(max(0.0, chosen_mle.params[n_cols]))
        else:
            glm_nb = sm.GLM(
                y_arr,
                X_arr,
                family=sm.families.NegativeBinomial(alpha=alpha_mom),
            ).fit()
            estimator = "NB2_GLM_MoM_Alpha"
            params = np.asarray(glm_nb.params, dtype=float)
            bse = np.asarray(glm_nb.bse, dtype=float)
            pvals = [float(p) for p in glm_nb.pvalues]
            tvals = [float(t) for t in glm_nb.tvalues]
            llf = float(glm_nb.llf)
            aic = float(glm_nb.aic)
            converged = bool(getattr(glm_nb, "converged", True))
            alpha_val = alpha_mom

        if cluster_groups is not None:
            # Analytic Liang-Zeger cluster-robust sandwich for unweighted NB2 (log link)
            eta = np.clip(X_arr @ params, -20.0, 20.0)
            mu_nb = np.maximum(np.exp(eta), 1e-9)
            denom = 1.0 + alpha_val * mu_nb
            w_irls = mu_nb / denom
            hess = X_arr.T @ (w_irls[:, None] * X_arr)
            bread = np.linalg.pinv(hess)
            row_scores = (((y_arr - mu_nb) / denom)[:, None]) * X_arr
            cg = np.asarray(cluster_groups)
            _, inverse_idx = np.unique(cg, return_inverse=True)
            n_clusters = int(inverse_idx.max()) + 1
            cluster_scores = np.zeros((n_clusters, n_cols), dtype=float)
            np.add.at(cluster_scores, inverse_idx, row_scores)
            meat = cluster_scores.T @ cluster_scores
            dof_adj = float(n_clusters) / max(1.0, float(n_clusters - 1))
            cov_cl = dof_adj * (bread @ meat @ bread)
            bse = np.sqrt(np.maximum(np.diag(cov_cl), 1e-12))
            tvals = [float(params[i] / bse[i]) for i in range(n_cols)]
            pvals = [float(2.0 * stats.norm.sf(abs(z_i))) for z_i in tvals]
            estimator = f"{estimator}_ClusterSandwich"

    # Apply BH-FDR across substantive predictors (excluding Intercept and year fixed-effect dummies)
    fdr_input = [
        pvals[i]
        if (col_names[i] != "Intercept" and (include_year_terms_in_fdr or not col_names[i].startswith("pub_year[")))
        else None
        for i in range(n_cols)
    ]
    qvals = bh_fdr(fdr_input)

    all_terms: list[dict[str, Any]] = []
    main_terms: list[dict[str, Any]] = []
    for i, name in enumerate(col_names):
        b = float(params[i])
        s = float(bse[i])
        irr = math.exp(min(20.0, max(-20.0, b)))
        ci_low = math.exp(min(20.0, max(-20.0, b - Z_95 * s)))
        ci_high = math.exp(min(20.0, max(-20.0, b + Z_95 * s)))
        entry = {
            "term": name,
            "coef": round(b, 4),
            "se": round(s, 4),
            "irr": round(irr, 4),
            "ci_low": round(ci_low, 4),
            "ci_high": round(ci_high, 4),
            "z": round(tvals[i], 4),
            "p_value": pvals[i],
            "q_value_fdr": qvals[i],
        }
        all_terms.append(entry)
        if not name.startswith("pub_year["):
            main_terms.append(entry)

    return {
        "n": n_obs,
        "effective_weight_sum": round(float(np.sum(weights)), 4) if weights is not None else float(n_obs),
        "estimator": estimator,
        "converged": converged,
        "alpha": round(alpha_val, 5),
        "aic": round_opt(aic, 3),
        "llf": round_opt(llf, 3),
        "main_terms": main_terms,
        "year_terms_count": int(sum(1 for c in col_names if c.startswith("pub_year["))),
    }


def diagnose_count_overdispersion(
    df_sub: pd.DataFrame,
    y_col: str = "primary_citations",
    group_col: str = "disorder_group_reg",
    ref_group: str = "Colic_Only",
) -> dict[str, Any]:
    """Run Cameron-Trivedi overdispersion test, zero-inflation check, and NB2 vs ZINB AIC comparison."""
    work = df_sub.copy()
    if group_col == "disorder_group_reg" and "disorder_group_reg" not in work.columns:
        work, _, _ = add_collapsed_disorder_reg_column(work, min_events=15)
    X, col_names, _ = _build_count_design(
        work,
        group_col=group_col,
        ref_group=ref_group,
        cat_cols=[("source_origin", "both")],
        bin_cols=["is_review_all", "is_guideline_consensus"],
        include_year_fe=True,
    )
    y = pd.to_numeric(work[y_col], errors="coerce").fillna(0).to_numpy(dtype=float)

    p_res = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    mu = np.maximum(np.asarray(p_res.mu, dtype=float), 1e-8)
    z_aux = ((y - mu) ** 2 - y) / mu
    ct_ols = sm.OLS(z_aux, mu).fit()

    obs_zero_pct = 100.0 * float((y == 0).mean())
    pois_zero_pct = 100.0 * float(np.mean(np.exp(-mu)))
    nb2_fit = _fit_nb2_core(y, X, col_names)
    alpha = max(1e-4, float(nb2_fit["alpha"]))
    nb2_zero_pct = 100.0 * float(np.mean(np.power(1.0 + alpha * mu, -1.0 / alpha)))

    zinb_aic: float | None = None
    zinb_converged = False
    try:
        zinb_mod = ZeroInflatedNegativeBinomialP(
            y,
            X,
            exog_infl=np.ones((len(y), 1), dtype=float),
        )
        zinb_res = zinb_mod.fit(method="bfgs", maxiter=200, disp=False)
        infl_se = float(zinb_res.bse[0])
        zinb_conv = bool((zinb_res.mle_retvals or {}).get("converged", False))
        if zinb_conv and np.isfinite(zinb_res.aic) and np.isfinite(infl_se) and infl_se < 10.0:
            zinb_converged = True
            zinb_aic = round(float(zinb_res.aic), 3)
    except Exception:
        zinb_converged = False

    nb2_aic = nb2_fit.get("aic")
    prefer_zinb = (
        zinb_converged
        and zinb_aic is not None
        and nb2_aic is not None
        and (float(nb2_aic) - float(zinb_aic) > 4.0)
    )
    return {
        "n": int(len(y)),
        "mean_citations": round(float(np.mean(y)), 3),
        "var_citations": round(float(np.var(y, ddof=1)), 3),
        "var_to_mean_ratio": round(float(np.var(y, ddof=1) / max(1e-9, np.mean(y))), 3),
        "poisson_pearson_dispersion": round(float(p_res.pearson_chi2 / max(1, p_res.df_resid)), 3),
        "cameron_trivedi_t": round(float(ct_ols.tvalues[0]), 4),
        "cameron_trivedi_p": float(ct_ols.pvalues[0]),
        "observed_zero_pct": round(obs_zero_pct, 2),
        "poisson_predicted_zero_pct": round(pois_zero_pct, 2),
        "nb2_predicted_zero_pct": round(nb2_zero_pct, 2),
        "poisson_aic": round(float(p_res.aic), 3),
        "nb2_aic": nb2_aic,
        "zinb_converged": zinb_converged,
        "zinb_aic": zinb_aic,
        "selected_model": "ZINB" if prefer_zinb else "NB2",
    }


def fit_two_stage_nb2(
    df_sub: pd.DataFrame,
    y_col: str = "primary_citations",
    group_col: str = "disorder_group_reg",
    ref_group: str = "Colic_Only",
    include_source_origin: bool = True,
    include_guideline: bool = True,
    extra_model2_cols: list[str] | None = None,
    extra_model2_cat_cols: list[tuple[str, str]] | None = None,
    use_funding_3level: bool = False,
    weights: np.ndarray | None = None,
    cluster_groups: np.ndarray | None = None,
    label: str = "",
) -> dict[str, Any]:
    """Fit 2-stage NB2 regression: Model 1 (Total Disorder Effect) and Model 2 (Mediator-Adjusted)."""
    work = df_sub.copy()
    if group_col == "disorder_group_reg" and "disorder_group_reg" not in work.columns:
        work, _, _ = add_collapsed_disorder_reg_column(work, min_events=15)
    work = work.dropna(subset=[y_col, group_col, "pub_year"]).copy()
    y = pd.to_numeric(work[y_col], errors="coerce").fillna(0).to_numpy(dtype=float)

    cat_cols_m1: list[tuple[str, str]] = []
    if include_source_origin and "source_origin" in work.columns and work["source_origin"].nunique() > 1:
        ref_src = "both" if (work["source_origin"] == "both").any() else str(work["source_origin"].iloc[0])
        cat_cols_m1.append(("source_origin", ref_src))

    cat_cols_m2 = list(cat_cols_m1)
    if extra_model2_cat_cols:
        cat_cols_m2.extend(extra_model2_cat_cols)
    m1_bins = ["is_review_all"]
    if include_guideline:
        m1_bins.append("is_guideline_consensus")

    if use_funding_3level:
        work["funding_3level"] = np.where(
            work["is_industry_funded"].astype(bool),
            "Industry_or_Mixed",
            np.where(
                work["funding_category"].astype(str) == "Public_Academic_NonProfit",
                "Public_Academic",
                "Unreported_or_Missing",
            ),
        )
        cat_cols_m2.append(("funding_3level", "Public_Academic"))
        m2_bins = [
            *m1_bins,
            "theme_biotic_formula",
            "international_collab",
            "is_open_access",
            *(extra_model2_cols or []),
        ]
    else:
        m2_bins = [
            *m1_bins,
            "theme_biotic_formula",
            "is_industry_funded",
            "international_collab",
            "is_open_access",
            *(extra_model2_cols or []),
        ]

    X1, cols1, ref_yr = _build_count_design(
        work,
        group_col=group_col,
        ref_group=ref_group,
        cat_cols=cat_cols_m1,
        bin_cols=m1_bins,
        include_year_fe=True,
    )
    X2, cols2, _ = _build_count_design(
        work,
        group_col=group_col,
        ref_group=ref_group,
        cat_cols=cat_cols_m2,
        bin_cols=m2_bins,
        include_year_fe=True,
    )

    m1_res = _fit_nb2_core(y, X1, cols1, weights=weights, cluster_groups=cluster_groups)
    m2_res = _fit_nb2_core(y, X2, cols2, weights=weights, cluster_groups=cluster_groups)
    return {
        "label": label,
        "y_col": y_col,
        "group_col": group_col,
        "ref_group": ref_group,
        "ref_year": ref_yr,
        "model_1_total": m1_res,
        "model_2_adjusted": m2_res,
    }


def _expand_s4_fractional(df: pd.DataFrame) -> pd.DataFrame:
    flag_specs = [
        ("has_colic", "Colic"),
        ("has_regurgitation", "Regurgitation"),
        ("has_dyschezia", "Dyschezia"),
        ("has_func_diarrhea", "FuncDiarrhea"),
    ]
    rows: list[dict[str, Any]] = []
    base_records = df.to_dict(orient="records")
    for idx, rec in enumerate(base_records):
        active = [label for col, label in flag_specs if bool(rec.get(col))]
        k = len(active)
        if k == 0:
            raise ValueError(f"Record {rec.get('master_id')} has k=0 disorder flags; cannot compute S4 fractional weight.")
        w = 1.0 / float(k)
        for label in active:
            copied = dict(rec)
            copied["fractional_disorder"] = label
            copied["s4_weight"] = w
            copied["cluster_code"] = idx
            rows.append(copied)
    out = pd.DataFrame(rows)
    if abs(float(out["s4_weight"].sum()) - float(len(df))) > 1e-6:
        raise ValueError("S4 fractional weights do not sum back to input N.")
    return out


def run_sensitivity_suite(df: pd.DataFrame, study_params: dict[str, Any]) -> dict[str, Any]:
    """Run primary mature-window 2-stage NB2 plus full S1-S5 sensitivity suite and S3 scales."""
    n_total = assert_single_denominator(df)
    df_reg, _, _ = add_collapsed_disorder_reg_column(df, min_events=15)
    mature = df_reg[df_reg["is_mature_citation_window"].astype(bool)].copy()
    complete_2025 = df_reg[df_reg["pub_year"] <= 2025].copy()

    overdisp_diag = diagnose_count_overdispersion(mature)

    primary = fit_two_stage_nb2(mature, label="Primary_Mature_2006_2024")
    s1_2025 = fit_two_stage_nb2(complete_2025, label="S1_CompleteYears_2006_2025")
    s1_2026 = fit_two_stage_nb2(df_reg, label="S1_FullCorpus_2006_2026")

    s2_no_guide = fit_two_stage_nb2(
        mature[~mature["is_guideline_consensus"].astype(bool)].copy(),
        include_guideline=False,
        label="S2_Excl_Guidelines_2006_2024",
    )

    # Risk A / S3 single-database scale calibration
    mature_wos = mature[mature["in_wos"].astype(bool) & mature["tc_wos"].notna()].copy()
    mature_scopus = mature[mature["in_scopus"].astype(bool) & mature["tc_scopus"].notna()].copy()
    s3_wos = fit_two_stage_nb2(
        mature_wos,
        y_col="tc_wos",
        include_source_origin=False,
        label="S3_RiskA_WoS_Only_2006_2024",
    )
    s3_scopus = fit_two_stage_nb2(
        mature_scopus,
        y_col="tc_scopus",
        include_source_origin=False,
        label="S3_RiskA_Scopus_Only_2006_2024",
    )
    groups = list(study_params["disorder_groups"])
    s3_kw_wos = _nonparametric_block(mature_wos, "nci_wos_only", groups)
    s3_kw_scopus = _nonparametric_block(mature_scopus, "nci_scopus_only", groups)

    # S4 Fractional Overlap Weighting (N=754 descriptive + 2006-2024 clustered weighted NB2)
    s4_full_exp = _expand_s4_fractional(df)
    s4_desc: list[dict[str, Any]] = []
    for d_label in ("Colic", "Regurgitation", "Dyschezia", "FuncDiarrhea"):
        dsub = s4_full_exp[s4_full_exp["fractional_disorder"] == d_label]
        w_tot = float(dsub["s4_weight"].sum())
        w_prim = float(dsub.loc[dsub["is_primary_original"].astype(bool), "s4_weight"].sum())
        w_rev = float(dsub.loc[dsub["is_review_all"].astype(bool), "s4_weight"].sum())
        w_rct = float(dsub.loc[dsub["is_rct"].astype(bool), "s4_weight"].sum())
        s4_desc.append(
            {
                "disorder": d_label,
                "fractional_n": round(w_tot, 2),
                "fractional_share_pct": round(100.0 * w_tot / n_total, 2),
                "fractional_primary_original": round(w_prim, 2),
                "fractional_all_reviews": round(w_rev, 2),
                "fractional_rct": round(w_rct, 2),
                "fractional_ror": round(w_rev / w_prim, 3) if w_prim > 0 else None,
                "fractional_review_to_rct": round(w_rev / w_rct, 3) if w_rct > 0 else None,
            }
        )

    s4_mat_exp = _expand_s4_fractional(mature)
    s4_nb2 = fit_two_stage_nb2(
        s4_mat_exp,
        group_col="fractional_disorder",
        ref_group="Colic",
        weights=s4_mat_exp["s4_weight"].to_numpy(dtype=float),
        cluster_groups=s4_mat_exp["cluster_code"].to_numpy(dtype=int),
        label="S4_Fractional_Weighted_2006_2024",
    )

    # S5 CoI 2017-2024 mature sub-analysis
    mature_coi = mature[mature["is_coi_window_2017_plus"].astype(bool)].copy()
    s5_coi_nb2 = fit_two_stage_nb2(
        mature_coi,
        extra_model2_cols=["has_industry_coi"],
        label="S5_CoI_Window_2017_2024",
    )

    # S6 3-level funding sensitivity on verified funding window (2009-2024)
    mature_fund = mature[mature["is_funding_window_2009_plus"].astype(bool)].copy()
    s6_fund_3level_nb2 = fit_two_stage_nb2(
        mature_fund,
        use_funding_3level=True,
        label="S6_Funding3Level_2009_2024",
    )

    # S7 Journal-clustered SEs on mature window (2006-2024)
    journal_clusters = mature["journal"].map(normalize_journal_name).to_numpy()
    s7_journal_clustered = fit_two_stage_nb2(
        mature,
        cluster_groups=journal_clusters,
        label="S7_Journal_Clustered_SE_2006_2024",
    )

    # S8 Bradford-zone covariate adjustment on mature window (2006-2024)
    j_canon_all = df["journal"].map(normalize_journal_name)
    j_counts = (
        pd.DataFrame({"journal": j_canon_all, "cit": pd.to_numeric(df["primary_citations"], errors="coerce").fillna(0)})
        .groupby("journal", as_index=False)
        .agg(articles=("journal", "size"), total_citations=("cit", "sum"))
        .sort_values(["articles", "total_citations", "journal"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    target_b = float(n_total) / 3.0
    cum_b = 0
    j_zone_map: dict[str, str] = {}
    for row_b in j_counts.itertuples():
        if cum_b < target_b:
            j_zone_map[str(row_b.journal)] = "Zone_1_Core"
        elif cum_b < 2.0 * target_b:
            j_zone_map[str(row_b.journal)] = "Zone_2_Middle"
        else:
            j_zone_map[str(row_b.journal)] = "Zone_3_Peripheral"
        cum_b += int(row_b.articles)

    mature_brad = mature.copy()
    mature_brad["bradford_zone"] = mature_brad["journal"].map(normalize_journal_name).map(j_zone_map).fillna("Zone_3_Peripheral")
    ref_brad = "Zone_1_Core" if (mature_brad["bradford_zone"] == "Zone_1_Core").any() else str(mature_brad["bradford_zone"].iloc[0])
    s8_bradford = fit_two_stage_nb2(
        mature_brad,
        extra_model2_cat_cols=[("bradford_zone", ref_brad)],
        label="S8_Bradford_Zone_2006_2024",
    )

    return {
        "fixed_denominator_n": n_total,
        "overdispersion_and_zinb_diagnostics": overdisp_diag,
        "primary_mature_2006_2024": primary,
        "s1_time_windows": {
            "window_2006_2024": primary,
            "window_2006_2025": s1_2025,
            "window_2006_2026": s1_2026,
        },
        "s2_excluding_guidelines": s2_no_guide,
        "s3_risk_a_single_db": {
            "wos_only_nb2": s3_wos,
            "scopus_only_nb2": s3_scopus,
            "wos_only_nci_kruskal": s3_kw_wos,
            "scopus_only_nci_kruskal": s3_kw_scopus,
        },
        "s4_fractional_weighting": {
            "fractional_weight_sum_full": round(float(s4_full_exp["s4_weight"].sum()), 4),
            "fractional_weight_sum_mature": round(float(s4_mat_exp["s4_weight"].sum()), 4),
            "fractional_descriptive": s4_desc,
            "fractional_nb2_clustered": s4_nb2,
        },
        "s5_coi_2017_2024": s5_coi_nb2,
        "s6_funding_3level_2009_2024": s6_fund_3level_nb2,
        "s7_journal_clustered_se": s7_journal_clustered,
        "s8_bradford_zone_adjusted": s8_bradford,
    }


def _format_top_paper(row: dict[str, Any], rank: int) -> dict[str, Any]:
    authors = as_str_list(row.get("authors"))
    first_author = authors[0] if authors else ""
    return {
        "rank": rank,
        "master_id": row["master_id"],
        "first_author": first_author,
        "pub_year": int(row["pub_year"]),
        "title": html.unescape(str(row.get("title") or "")),
        "journal": normalize_journal_name(row.get("journal")),
        "doi": row.get("doi"),
        "pmid": row.get("pmid"),
        "disorder_group": row["disorder_group"],
        "evidence_tier": row["evidence_tier"],
        "source_origin": row["source_origin"],
        "citation_source": row["citation_source"],
        "primary_citations": int(row["primary_citations"]),
        "nci": round(float(row["nci"]), 4),
    }


def extract_top_cited_tables(df: pd.DataFrame, top_n: int = 20) -> dict[str, list[dict[str, Any]]]:
    """Build Table 5 Panel A (Guidelines/Consensus) and Panel B (mature 2006-2024 Top-N by NCI)."""
    assert_single_denominator(df)
    guide_df = (
        df[df["is_guideline_consensus"].astype(bool)]
        .sort_values(["nci", "primary_citations"], ascending=[False, False])
        .reset_index(drop=True)
    )
    panel_a = [_format_top_paper(rec, idx + 1) for idx, rec in enumerate(guide_df.to_dict(orient="records"))]

    prim_sr_mask = (
        df["is_primary_original"].astype(bool) | (df["evidence_tier"] == "Systematic_Review_Meta")
    ) & df["is_mature_citation_window"].astype(bool)
    prim_sr_df = (
        df[prim_sr_mask]
        .sort_values(["nci", "primary_citations"], ascending=[False, False])
        .head(top_n)
        .reset_index(drop=True)
    )
    panel_b = [_format_top_paper(rec, idx + 1) for idx, rec in enumerate(prim_sr_df.to_dict(orient="records"))]
    return {
        "panel_a_guideline_consensus": panel_a,
        "panel_b_primary_and_sr_meta_top20": panel_b,
    }
