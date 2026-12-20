"""Phase 4 Alt Grup 4.1: Pediatric-normalized trends, RRR prevalence asymmetry (H1), and Rome era shifts (H4)."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import math
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src.stats._utils import (
    Z_95,
    assert_single_denominator,
    bh_fdr,
    cochran_armitage_trend_test,
    monte_carlo_chi2_test,
    newcombe_diff_ci,
    round_opt,
    wilson_ci,
)

DISORDER_FLAG_MAP = {
    "Colic_Only": "has_colic",
    "Regurgitation_Only": "has_regurgitation",
    "Dyschezia_Only": "has_dyschezia",
    "FuncDiarrhea_Only": "has_func_diarrhea",
}


def _extract_year_coef(res: Any, name: str) -> dict[str, Any]:
    beta = float(res.params[1])
    se = float(res.bse[1])
    pval = float(res.pvalues[1])
    ci_low_b = beta - Z_95 * se
    ci_high_b = beta + Z_95 * se
    arr = math.exp(beta)
    arr_low = math.exp(ci_low_b)
    arr_high = math.exp(ci_high_b)
    disp = float(getattr(res, "pearson_chi2", np.nan) / max(1, getattr(res, "df_resid", 1)))
    return {
        "model": name,
        "beta_year": round(beta, 6),
        "se": round(se, 6),
        "arr": round(arr, 4),
        "arr_ci_low": round(arr_low, 4),
        "arr_ci_high": round(arr_high, 4),
        "apc_pct": round((arr - 1.0) * 100.0, 3),
        "apc_ci_low_pct": round((arr_low - 1.0) * 100.0, 3),
        "apc_ci_high_pct": round((arr_high - 1.0) * 100.0, 3),
        "p_value": pval,
        "aic": round(float(res.aic), 3) if np.isfinite(getattr(res, "aic", np.nan)) else None,
        "llf": round(float(res.llf), 3) if np.isfinite(getattr(res, "llf", np.nan)) else None,
        "pearson_dispersion": round_opt(disp, 4),
    }


def _fit_offset_count_trend(
    y: np.ndarray,
    t: np.ndarray,
    offset: np.ndarray,
    label: str,
) -> dict[str, Any]:
    total_events = int(np.sum(y))
    small_caution = total_events < 20
    if total_events < 15 or len(y) < 3:
        primary_model = "Sparse_Descriptive_Only" if (total_events > 0 and len(y) >= 3) else "Insufficient_Data"
        return {
            "label": label,
            "total_events_2006_2025": total_events,
            "small_sample_caution": small_caution,
            "primary_model": primary_model,
            "poisson": None,
            "nb2": None,
            "lrt_nb2_vs_poisson_p": None,
        }

    X = sm.add_constant(t.astype(float))
    p_res = sm.GLM(y.astype(float), X, family=sm.families.Poisson(), offset=offset).fit()
    p_dict = _extract_year_coef(p_res, "Poisson_Offset")

    mu_p = np.asarray(p_res.mu, dtype=float)
    disp = float(p_dict.get("pearson_dispersion") or 1.0)
    alpha_mom = float(np.clip(np.mean(((y - mu_p) ** 2 - y) / np.maximum(mu_p**2, 1e-6)), 0.05, 5.0))

    nb_dict: dict[str, Any] | None = None
    nb_alpha: float | None = None
    nb_llf: float | None = None

    # Only fit NB2 when total events >= 15 and Poisson dispersion exceeds 1.05 (avoids alpha->0 boundary warnings)
    if total_events >= 15 and disp > 1.05:
        start_nb = np.array([float(p_res.params[0]), float(p_res.params[1]), alpha_mom], dtype=float)
        for method in ("bfgs", "lbfgs", "powell"):
            try:
                nb_mod = sm.NegativeBinomial(y.astype(float), X, loglike_method="nb2", offset=offset)
                nb_res = nb_mod.fit(start_params=start_nb, method=method, maxiter=500, disp=False)
                converged = bool((nb_res.mle_retvals or {}).get("converged", True))
                cand_alpha = float(max(0.0, nb_res.params[2]))
                if (
                    converged
                    and cand_alpha > 1e-4
                    and np.all(np.isfinite(nb_res.bse[:2]))
                    and float(nb_res.bse[1]) < 10.0
                ):
                    nb_alpha = cand_alpha
                    nb_llf = float(nb_res.llf)
                    nb_dict = _extract_year_coef(nb_res, f"NB2_MLE_{method}")
                    nb_dict["alpha"] = round(nb_alpha, 5)
                    break
            except Exception:
                continue

        if nb_dict is None:
            try:
                glm_nb = sm.GLM(
                    y.astype(float),
                    X,
                    family=sm.families.NegativeBinomial(alpha=alpha_mom),
                    offset=offset,
                ).fit()
                nb_dict = _extract_year_coef(glm_nb, "NB2_GLM_MoM_Alpha")
                nb_dict["alpha"] = round(alpha_mom, 5)
                nb_alpha = alpha_mom
                nb_llf = float(glm_nb.llf)
            except Exception:
                nb_dict = None

    lrt_p: float | None = None
    if nb_llf is not None and np.isfinite(float(p_res.llf)):
        lrt_stat = max(0.0, 2.0 * (nb_llf - float(p_res.llf)))
        lrt_p = float(0.5 * stats.chi2.sf(lrt_stat, df=1)) if lrt_stat > 1e-12 else 1.0

    disp = float(p_dict.get("pearson_dispersion") or 1.0)
    use_nb2 = (
        nb_dict is not None
        and nb_alpha is not None
        and nb_alpha > 1e-4
        and (disp > 1.5 or (lrt_p is not None and lrt_p < 0.05))
    )
    primary_model = "NB2" if use_nb2 else "Poisson"
    selected = nb_dict if (use_nb2 and nb_dict is not None) else p_dict

    return {
        "label": label,
        "total_events_2006_2025": total_events,
        "small_sample_caution": small_caution,
        "primary_model": primary_model,
        "primary_arr": selected["arr"],
        "primary_arr_ci_low": selected["arr_ci_low"],
        "primary_arr_ci_high": selected["arr_ci_high"],
        "primary_apc_pct": selected["apc_pct"],
        "primary_apc_ci_low_pct": selected["apc_ci_low_pct"],
        "primary_apc_ci_high_pct": selected["apc_ci_high_pct"],
        "primary_p_value": selected["p_value"],
        "lrt_nb2_vs_poisson_p": lrt_p,
        "poisson": p_dict,
        "nb2": nb_dict,
    }


def compute_pediatric_normalized_trends(
    df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    study_params: dict[str, Any],
) -> dict[str, Any]:
    """Compute annual DGBI rates per 100k PubMed pediatric papers and offset Poisson/NB2 trends."""
    n_total = assert_single_denominator(df)
    start_year = int(study_params["time_window"]["start_year"])
    end_year = int(study_params["time_window"]["end_year"])
    groups = list(study_params["disorder_groups"])

    base = baseline_df.copy()
    base["pub_year"] = base["pub_year"].astype(int)
    base["pubmed_pediatric_total"] = base["pubmed_pediatric_total"].astype(int)
    base = base[(base["pub_year"] >= start_year) & (base["pub_year"] <= end_year)].sort_values("pub_year")

    total_by_year = df.groupby("pub_year").size().to_dict()
    group_by_year = {
        g: df[df["disorder_group"] == g].groupby("pub_year").size().to_dict() for g in groups
    }

    yearly_rows: list[dict[str, Any]] = []
    for row in base.itertuples():
        yr = int(row.pub_year)
        ped_total = int(row.pubmed_pediatric_total)
        dgbi_n = int(total_by_year.get(yr, 0))
        rate = (100000.0 * dgbi_n / ped_total) if ped_total > 0 else 0.0
        rec: dict[str, Any] = {
            "pub_year": yr,
            "is_complete_year": yr <= 2025,
            "is_rome_v_transition": yr == 2026,
            "dgbi_n": dgbi_n,
            "pubmed_pediatric_total": ped_total,
            "rate_per_100k_pediatric": round(rate, 4),
        }
        for g in groups:
            rec[g] = int(group_by_year[g].get(yr, 0))
        yearly_rows.append(rec)

    yearly_df = pd.DataFrame(yearly_rows)
    if int(yearly_df["dgbi_n"].sum()) != n_total:
        raise ValueError(
            f"Yearly DGBI sum {int(yearly_df['dgbi_n'].sum())} != fixed denominator {n_total}"
        )

    complete_df = yearly_df[yearly_df["is_complete_year"]].copy()
    t = (complete_df["pub_year"].to_numpy(dtype=float) - float(start_year))
    offset = np.log(complete_df["pubmed_pediatric_total"].to_numpy(dtype=float))

    overall_trend = _fit_offset_count_trend(
        complete_df["dgbi_n"].to_numpy(dtype=float),
        t=t,
        offset=offset,
        label="Overall_DGBI",
    )
    group_trends = {
        g: _fit_offset_count_trend(
            complete_df[g].to_numpy(dtype=float),
            t=t,
            offset=offset,
            label=g,
        )
        for g in groups
    }

    # PubMed denominator sensitivity analyses addressing 2021-2023 MeSH-indexing dip (excl. 2021-2023 & 2006-2020)
    excl_dip_df = complete_df[~complete_df["pub_year"].isin([2021, 2022, 2023])].copy()
    pre_dip_df = complete_df[complete_df["pub_year"] <= 2020].copy()
    denominator_sensitivity = {
        "excl_2021_2023_mesh_dip": _fit_offset_count_trend(
            excl_dip_df["dgbi_n"].to_numpy(dtype=float),
            t=(excl_dip_df["pub_year"].to_numpy(dtype=float) - float(start_year)),
            offset=np.log(excl_dip_df["pubmed_pediatric_total"].to_numpy(dtype=float)),
            label="Overall_Excl_2021_2023",
        ),
        "pre_dip_2006_2020": _fit_offset_count_trend(
            pre_dip_df["dgbi_n"].to_numpy(dtype=float),
            t=(pre_dip_df["pub_year"].to_numpy(dtype=float) - float(start_year)),
            offset=np.log(pre_dip_df["pubmed_pediatric_total"].to_numpy(dtype=float)),
            label="Overall_2006_2020",
        ),
    }

    trans_rows = yearly_df[yearly_df["is_rome_v_transition"]].to_dict(orient="records")
    return {
        "fixed_denominator_n": n_total,
        "complete_year_window": f"{start_year}-2025",
        "complete_years_n": int(len(complete_df)),
        "complete_years_dgbi_n": int(complete_df["dgbi_n"].sum()),
        "overall_trend": overall_trend,
        "denominator_sensitivity": denominator_sensitivity,
        "group_trends": group_trends,
        "rome_v_transition_2026": trans_rows[0] if trans_rows else None,
        "yearly_series": yearly_rows,
    }


def compute_rrr_prevalence_comparison(
    df: pd.DataFrame,
    study_params: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compute Relative Representation Ratios (RRR) and normalized Expected-Share O/E ratios (H1).

    Legacy `rrr_*` metrics divide publication share by raw prevalence. Normalized `expected_share_*`
    expresses each phenotype's prevalence as a proportion of the summed prevalence across the four
    target disorders, so `oe_single_*` (= single-disorder share / expected share) has true parity at 1.0.
    When `low_pct == 0.0` (toddler functional diarrhea), central expected share uses the published positive
    upper estimate (0.6%, avoiding any synthetic midpoint) paired with comparator midpoints.
    """
    n_total = assert_single_denominator(df)
    n_single = int((df["disorder_group"] != "Multi_Disorder_Overlap").sum())
    ref_ranges = study_params["prevalence_reference_ranges"]
    ordered_4 = ("Colic_Only", "Regurgitation_Only", "Dyschezia_Only", "FuncDiarrhea_Only")

    low_map = {g: float(ref_ranges[g]["low_pct"]) for g in ordered_4}
    high_map = {g: float(ref_ranges[g]["high_pct"]) for g in ordered_4}
    central_map = {
        g: (high_map[g] if low_map[g] <= 0.0 else 0.5 * (low_map[g] + high_map[g]))
        for g in ordered_4
    }
    sum_central = sum(central_map.values())
    sum_highs = sum(high_map.values())

    rows: list[dict[str, Any]] = []
    for group in ordered_4:
        ref = ref_ranges[group]
        low_pct = low_map[group]
        high_pct = high_map[group]
        if high_pct <= 0.0:
            raise ValueError(f"Upper prevalence bound must be > 0 for {group}, got {high_pct}")
        is_upper_unbounded = low_pct <= 0.0

        exc_n = int((df["disorder_group"] == group).sum())
        share_all = 100.0 * exc_n / n_total
        ci_all_low, ci_all_high = wilson_ci(exc_n, n_total)

        share_single = (100.0 * exc_n / n_single) if n_single > 0 else 0.0
        ci_s_low, ci_s_high = wilson_ci(exc_n, n_single)

        flag_col = DISORDER_FLAG_MAP[group]
        inc_n = int(df[flag_col].astype(bool).sum())
        inc_share = 100.0 * inc_n / n_total

        rrr_all_low = round(share_all / high_pct, 3)
        rrr_single_low = round(share_single / high_pct, 3)

        if is_upper_unbounded:
            mid_pct: float | None = None
            rrr_all_high: float | None = None
            rrr_all_mid: float | None = None
            rrr_single_high: float | None = None
            rrr_single_mid: float | None = None
            rrr_all_display = f"≥{rrr_all_low:.2f}"
        else:
            mid_pct = round(0.5 * (low_pct + high_pct), 2)
            rrr_all_high = round(share_all / low_pct, 3)
            rrr_all_mid = round(share_all / mid_pct, 3)
            rrr_single_high = round(share_single / low_pct, 3)
            rrr_single_mid = round(share_single / mid_pct, 3)
            rrr_all_display = f"{rrr_all_low:.2f}–{rrr_all_high:.2f}"

        # Normalized expected shares (sum to 100% across the 4 disorders -> true O/E parity at 1.0)
        other_highs = sum(high_map[g] for g in ordered_4 if g != group)
        other_lows = sum(low_map[g] for g in ordered_4 if g != group)
        exp_mid = 100.0 * central_map[group] / sum_central if sum_central > 0 else 0.0
        exp_min = 100.0 * low_pct / (low_pct + other_highs) if (low_pct + other_highs) > 0 else 0.0
        exp_max = 100.0 * high_pct / (high_pct + other_lows) if (high_pct + other_lows) > 0 else 0.0
        exp_all_high = 100.0 * high_pct / sum_highs if sum_highs > 0 else 0.0

        oe_single_low = round(share_single / exp_max, 3) if exp_max > 0 else None
        oe_single_mid = round(share_single / exp_mid, 3) if exp_mid > 0 else None
        oe_single_high = None if is_upper_unbounded else (round(share_single / exp_min, 3) if exp_min > 0 else None)
        oe_single_at_high_sum = round(share_single / exp_all_high, 3) if exp_all_high > 0 else None

        oe_all_low = round(share_all / exp_max, 3) if exp_max > 0 else None
        oe_all_mid = round(share_all / exp_mid, 3) if exp_mid > 0 else None
        oe_all_high = None if is_upper_unbounded else (round(share_all / exp_min, 3) if exp_min > 0 else None)

        if is_upper_unbounded:
            lo_str = str(Decimal(str(oe_single_low)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            hi_pos_str = str(Decimal(str(oe_single_at_high_sum)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            oe_single_display = f"{lo_str}–{hi_pos_str} at 0.6% (open >0% floor)"
        else:
            lo_str = str(Decimal(str(oe_single_low)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            hi_str = str(Decimal(str(oe_single_high)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            oe_single_display = f"{lo_str}–{hi_str}"

        rows.append(
            {
                "disorder_group": group,
                "exclusive_n": exc_n,
                "total_n": n_total,
                "pub_share_all_pct": round(share_all, 3),
                "pub_share_all_ci_low_pct": round(ci_all_low, 3),
                "pub_share_all_ci_high_pct": round(ci_all_high, 3),
                "single_disorder_n": n_single,
                "pub_share_single_pct": round(share_single, 3),
                "pub_share_single_ci_low_pct": round(ci_s_low, 3),
                "pub_share_single_ci_high_pct": round(ci_s_high, 3),
                "inclusive_n": inc_n,
                "inclusive_share_all_pct": round(inc_share, 3),
                "age_window": str(ref["age_window"]),
                "prevalence_low_pct": round(low_pct, 2),
                "prevalence_high_pct": round(high_pct, 2),
                "prevalence_midpoint_pct": mid_pct,
                "is_upper_unbounded": is_upper_unbounded,
                "expected_share_min_pct": round(exp_min, 3),
                "expected_share_mid_pct": round(exp_mid, 3),
                "expected_share_max_pct": round(exp_max, 3),
                "oe_single_low_bound": oe_single_low,
                "oe_single_high_bound": oe_single_high,
                "oe_single_midpoint": oe_single_mid,
                "oe_single_at_upper_sum": oe_single_at_high_sum,
                "oe_single_display": oe_single_display,
                "oe_all_low_bound": oe_all_low,
                "oe_all_high_bound": oe_all_high,
                "oe_all_midpoint": oe_all_mid,
                "rrr_all_low_bound": rrr_all_low,
                "rrr_all_high_bound": rrr_all_high,
                "rrr_all_midpoint": rrr_all_mid,
                "rrr_all_display": rrr_all_display,
                "rrr_single_low_bound": rrr_single_low,
                "rrr_single_high_bound": rrr_single_high,
                "rrr_single_midpoint": rrr_single_mid,
                "estimation_basis": str(ref.get("estimation_basis") or ""),
                "low_bound_source": str(ref.get("low_bound_source") or ""),
                "high_bound_source": str(ref.get("high_bound_source") or ""),
                "sources": list(ref.get("sources") or []),
            }
        )
    return rows


def _run_two_period_comparison(
    df: pd.DataFrame,
    period1_mask: pd.Series,
    period2_mask: pd.Series,
    period1_label: str,
    period2_label: str,
    study_params: dict[str, Any],
    comparison_name: str,
) -> dict[str, Any]:
    groups = list(study_params["disorder_groups"])
    df_p1 = df[period1_mask]
    df_p2 = df[period2_mask]
    df_r5 = df[df["rome_era"] == "Rome_V_Transition"]

    # 5 x 2 omnibus disorder distribution test
    ct_rows = [
        [int((df_p1["disorder_group"] == g).sum()), int((df_p2["disorder_group"] == g).sum())]
        for g in groups
    ]
    omnibus = monte_carlo_chi2_test(np.asarray(ct_rows, dtype=int), n_sim=10000, seed=42)

    complete_df = df[(df["pub_year"] >= 2006) & (df["pub_year"] <= 2025)].copy()
    funding_complete_df = complete_df[complete_df["is_funding_window_2009_plus"]].copy()

    specs: list[tuple[str, str, str, Any]] = [
        ("Colic_Only", "Disorder_Group", "all", lambda sub: sub["disorder_group"] == "Colic_Only"),
        ("Regurgitation_Only", "Disorder_Group", "all", lambda sub: sub["disorder_group"] == "Regurgitation_Only"),
        ("Dyschezia_Only", "Disorder_Group", "all", lambda sub: sub["disorder_group"] == "Dyschezia_Only"),
        ("FuncDiarrhea_Only", "Disorder_Group", "all", lambda sub: sub["disorder_group"] == "FuncDiarrhea_Only"),
        ("Multi_Disorder_Overlap", "Disorder_Group", "all", lambda sub: sub["disorder_group"] == "Multi_Disorder_Overlap"),
        ("is_review_all", "Evidence_Type", "all", lambda sub: sub["is_review_all"].astype(bool)),
        ("is_rct", "Evidence_Type", "all", lambda sub: sub["is_rct"].astype(bool)),
        ("has_trial_registry_all", "Transparency", "all", lambda sub: sub["has_trial_registry"].astype(bool)),
        ("rct_with_trial_registry", "Transparency", "rct_only", lambda sub: sub["has_trial_registry"].astype(bool)),
        ("theme_biotic_formula", "Intervention_Theme", "all", lambda sub: sub["theme_biotic_formula"].astype(bool)),
        ("theme_pharma", "Intervention_Theme", "all", lambda sub: sub["theme_pharma"].astype(bool)),
        ("theme_pathophys_microbiome", "Intervention_Theme", "all", lambda sub: sub["theme_pathophys_microbiome"].astype(bool)),
        ("theme_epidemiology_psychosocial", "Intervention_Theme", "all", lambda sub: sub["theme_epidemiology_psychosocial"].astype(bool)),
        ("is_industry_funded_2009_plus", "Funding_Sponsor", "funding_2009_plus", lambda sub: sub["is_industry_funded"].astype(bool)),
        ("international_collab", "Collaboration_Access", "all", lambda sub: sub["international_collab"].astype(bool)),
        ("is_open_access", "Collaboration_Access", "all", lambda sub: sub["is_open_access"].astype(bool)),
    ]

    indicator_rows: list[dict[str, Any]] = []
    raw_fisher_ps: list[float | None] = []
    raw_ca_ps: list[float | None] = []

    for name, domain, scope, pred_fn in specs:
        if scope == "funding_2009_plus":
            s1 = df_p1[df_p1["is_funding_window_2009_plus"]]
            s2 = df_p2[df_p2["is_funding_window_2009_plus"]]
            s5 = df_r5[df_r5["is_funding_window_2009_plus"]]
            trend_base = funding_complete_df
            trend_years = list(range(2009, 2026))
        elif scope == "rct_only":
            s1 = df_p1[df_p1["is_rct"].astype(bool)]
            s2 = df_p2[df_p2["is_rct"].astype(bool)]
            s5 = df_r5[df_r5["is_rct"].astype(bool)]
            trend_base = complete_df[complete_df["is_rct"].astype(bool)]
            trend_years = list(range(2006, 2026))
        else:
            s1, s2, s5 = df_p1, df_p2, df_r5
            trend_base = complete_df
            trend_years = list(range(2006, 2026))

        n1, n2, n5 = int(len(s1)), int(len(s2)), int(len(s5))
        k1 = int(pred_fn(s1).sum()) if n1 else 0
        k2 = int(pred_fn(s2).sum()) if n2 else 0
        k5 = int(pred_fn(s5).sum()) if n5 else 0

        p1_pct = (100.0 * k1 / n1) if n1 else 0.0
        p2_pct = (100.0 * k2 / n2) if n2 else 0.0
        p5_pct = (100.0 * k5 / n5) if n5 else 0.0
        delta_pct = p2_pct - p1_pct
        ci_low, ci_high = newcombe_diff_ci(k1, n1, k2, n2)

        if n1 > 0 and n2 > 0:
            odds_ratio, p_fisher = stats.fisher_exact([[k2, n2 - k2], [k1, n1 - k1]], alternative="two-sided")
            odds_ratio_val = round_opt(float(odds_ratio), 4)
            p_fisher_val: float | None = float(p_fisher)
        else:
            odds_ratio_val = None
            p_fisher_val = None

        yr_counts = trend_base.groupby("pub_year").size().to_dict()
        ev_series = pd.Series(pred_fn(trend_base).astype(int).to_numpy(), index=trend_base.index)
        ev_counts = ev_series.groupby(trend_base["pub_year"]).sum().to_dict()
        ca_events = [int(ev_counts.get(y, 0)) for y in trend_years]
        ca_totals = [int(yr_counts.get(y, 0)) for y in trend_years]
        ca_res = cochran_armitage_trend_test(
            scores=np.arange(len(trend_years), dtype=float),
            events=ca_events,
            totals=ca_totals,
        )

        raw_fisher_ps.append(p_fisher_val)
        raw_ca_ps.append(ca_res["p_value"])
        indicator_rows.append(
            {
                "comparison": comparison_name,
                "domain": domain,
                "indicator": name,
                "denominator_scope": scope,
                "period1_label": period1_label,
                "period1_n": n1,
                "period1_k": k1,
                "period1_pct": round(p1_pct, 2),
                "period2_label": period2_label,
                "period2_n": n2,
                "period2_k": k2,
                "period2_pct": round(p2_pct, 2),
                "rome_v_2026_n": n5,
                "rome_v_2026_k": k5,
                "rome_v_2026_pct": round(p5_pct, 2),
                "delta_pct_points": round(delta_pct, 2),
                "delta_ci_low_pct": round(ci_low, 2),
                "delta_ci_high_pct": round(ci_high, 2),
                "fisher_or_p2_vs_p1": odds_ratio_val,
                "fisher_p_value": p_fisher_val,
                "cochran_armitage_z": ca_res["z_stat"],
                "cochran_armitage_p": ca_res["p_value"],
                "cochran_armitage_direction": ca_res["direction"],
            }
        )

    fisher_qs = bh_fdr(raw_fisher_ps)
    ca_qs = bh_fdr(raw_ca_ps)
    for row, fq, cq in zip(indicator_rows, fisher_qs, ca_qs):
        row["fisher_q_value_fdr"] = fq
        row["cochran_armitage_q_value_fdr"] = cq

    return {
        "comparison": comparison_name,
        "period1_label": period1_label,
        "period1_n": int(len(df_p1)),
        "period2_label": period2_label,
        "period2_n": int(len(df_p2)),
        "rome_v_2026_n": int(len(df_r5)),
        "disorder_distribution_omnibus_5x2": omnibus,
        "indicators": indicator_rows,
    }


def compute_rome_era_comparison(df: pd.DataFrame, study_params: dict[str, Any]) -> dict[str, Any]:
    """Compare symmetric Rome III (2006-2015) vs Rome IV (2016-2025), plus S5 transition buffer."""
    assert_single_denominator(df)
    primary = _run_two_period_comparison(
        df=df,
        period1_mask=df["rome_era"] == "Rome_III",
        period2_mask=df["rome_era"] == "Rome_IV",
        period1_label="Rome_III (2006-2015)",
        period2_label="Rome_IV (2016-2025)",
        study_params=study_params,
        comparison_name="Primary_Symmetric_Rome_III_vs_Rome_IV",
    )
    s5_buffer = _run_two_period_comparison(
        df=df,
        period1_mask=(df["pub_year"] >= 2006) & (df["pub_year"] <= 2015),
        period2_mask=(df["pub_year"] >= 2018) & (df["pub_year"] <= 2025),
        period1_label="Rome_III (2006-2015)",
        period2_label="Rome_IV_PostTransition (2018-2025)",
        study_params=study_params,
        comparison_name="S5_Transition_Buffer_Excl_2016_2017",
    )
    return {
        "primary": primary,
        "s5_transition_buffer": s5_buffer,
    }
