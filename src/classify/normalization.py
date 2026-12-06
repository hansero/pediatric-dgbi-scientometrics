"""Temporal windowing, collaboration metrics, and Risk A source-within NCI normalization."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _seq_len(val: Any) -> int:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0
    if hasattr(val, "tolist"):
        val = val.tolist()
    if isinstance(val, (list, tuple, set)):
        return sum(1 for x in val if x is not None and str(x).strip())
    return 1 if str(val).strip() else 0


def assign_temporal_and_collab_features(
    df: pd.DataFrame,
    study_params: dict[str, Any],
) -> pd.DataFrame:
    """Attach Rome era labels, analysis window flags, and collaboration indicators."""
    out = df.copy()
    eras = study_params["rome_eras"]
    windows = study_params["analysis_windows"]

    r3_start, r3_end = int(eras["rome_iii"][0]), int(eras["rome_iii"][1])
    r4_start, r4_end = int(eras["rome_iv"][0]), int(eras["rome_iv"][1])
    r5_start, r5_end = int(eras["rome_v_transition"][0]), int(eras["rome_v_transition"][1])
    mat_start, mat_end = int(windows["mature_citation_window"][0]), int(windows["mature_citation_window"][1])
    buf_years = {int(y) for y in windows["transition_buffer_exclude"]}
    fund_yr = int(windows["funding_primary_start_year"])
    coi_yr = int(windows["coi_start_year"])

    years = pd.to_numeric(out["pub_year"], errors="coerce")

    def _map_era(yr: float) -> str:
        if pd.isna(yr):
            return "Unknown"
        yi = int(yr)
        if r3_start <= yi <= r3_end:
            return "Rome_III"
        if r4_start <= yi <= r4_end:
            return "Rome_IV"
        if r5_start <= yi <= r5_end:
            return "Rome_V_Transition"
        return "Out_of_Window"

    out["rome_era"] = years.map(_map_era)
    out["is_mature_citation_window"] = ((years >= mat_start) & (years <= mat_end)).fillna(False).astype(bool)
    out["is_transition_buffer_year"] = years.isin(buf_years).fillna(False).astype(bool)
    out["is_funding_window_2009_plus"] = (years >= fund_yr).fillna(False).astype(bool)
    out["is_coi_window_2017_plus"] = (years >= coi_yr).fillna(False).astype(bool)

    out["author_count"] = out["authors"].map(_seq_len).astype(int)
    out["country_count"] = out["countries"].map(_seq_len).astype(int)
    out["international_collab"] = (out["country_count"] >= 2).astype(bool)
    out["is_open_access"] = out["open_access"].apply(lambda v: v is True).astype(bool)
    return out


def _single_scale_nci(
    df: pd.DataFrame,
    mask: pd.Series,
    tc_col: str,
) -> pd.Series:
    result = pd.Series(np.nan, index=df.index, dtype="float64")
    if not mask.any():
        return result
    sub_tc = pd.to_numeric(df.loc[mask, tc_col], errors="coerce").fillna(0.0)
    grp_keys = [df.loc[mask, "pub_year"], df.loc[mask, "doc_type_norm"]]
    cell_means = sub_tc.groupby(grp_keys, dropna=False).transform("mean")
    nci_vals = np.where(cell_means > 0.0, np.round(sub_tc / cell_means, 4), 0.0)
    result.loc[mask] = nci_vals
    return result


def compute_source_within_nci(df: pd.DataFrame) -> pd.DataFrame:
    """Compute primary citations and source-within `(pub_year x doc_type_norm x citation_source)` NCI."""
    out = df.copy()
    if "doc_type_norm" not in out.columns:
        out["doc_type_norm"] = out["doc_type"].apply(
            lambda x: "Review" if (x and "review" in str(x).lower()) else "Article"
        )

    primary_cits: list[int] = []
    cit_sources: list[str] = []
    for in_wos, in_scopus, tc_w, tc_s in zip(
        out["in_wos"].fillna(False),
        out["in_scopus"].fillna(False),
        out["tc_wos"],
        out["tc_scopus"],
    ):
        if bool(in_wos) and pd.notna(tc_w):
            primary_cits.append(int(tc_w))
            cit_sources.append("wos")
        elif bool(in_scopus) and pd.notna(tc_s):
            primary_cits.append(int(tc_s))
            cit_sources.append("scopus")
        else:
            primary_cits.append(0)
            cit_sources.append("none")

    out["primary_citations"] = pd.Series(primary_cits, index=out.index, dtype="int64")
    out["citation_source"] = pd.Series(cit_sources, index=out.index, dtype="object")

    cit_float = out["primary_citations"].astype(float)
    cell_means = cit_float.groupby(
        [out["pub_year"], out["doc_type_norm"], out["citation_source"]],
        dropna=False,
    ).transform("mean")

    out["cell_mean_citations"] = np.round(cell_means.fillna(0.0), 4)
    out["nci"] = np.where(cell_means > 0.0, np.round(cit_float / cell_means, 4), 0.0)

    # Risk A S3 sensitivity single-database normalized citation indices
    wos_mask = out["in_wos"].fillna(False).astype(bool) & out["tc_wos"].notna()
    scopus_mask = out["in_scopus"].fillna(False).astype(bool) & out["tc_scopus"].notna()
    out["nci_wos_only"] = _single_scale_nci(out, wos_mask, "tc_wos")
    out["nci_scopus_only"] = _single_scale_nci(out, scopus_mask, "tc_scopus")
    return out
