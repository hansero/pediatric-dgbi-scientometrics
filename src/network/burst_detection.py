"""Phase 4 Alt Grup 4.4.3b: Kleinberg (2002) discrete binomial keyword burst detection."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import gammaln

from src.network.leiden_mapping import extract_harmonized_terms_per_paper
from src.stats._utils import assert_single_denominator


def kleinberg_binomial_burst(
    r: np.ndarray | list[int],
    d: np.ndarray | list[int],
    years: np.ndarray | list[int],
    s: float = 2.0,
    gamma: float = 1.0,
    max_level: int = 5,
) -> list[dict[str, Any]]:
    """Run exact Kleinberg (2002) discrete-batch binomial automaton Viterbi DP for one term."""
    r_arr = np.asarray(r, dtype=int)
    d_arr = np.asarray(d, dtype=int)
    y_arr = np.asarray(years, dtype=int)

    n_years = len(r_arr)
    tot_r = int(r_arr.sum())
    tot_d = int(d_arr.sum())
    if n_years < 3 or tot_r == 0 or tot_d == 0 or tot_r >= tot_d:
        return []

    p0 = float(tot_r) / float(tot_d)
    probs = [p0]
    for lvl in range(1, max_level + 1):
        p_i = min(1.0 - 1e-8, p0 * (s**lvl))
        if p_i <= probs[-1] + 1e-9:
            break
        probs.append(p_i)
        if p_i >= 0.99:
            break

    n_states = len(probs)
    if n_states < 2:
        return []

    ln_n = math.log(float(n_years))
    log_binom = gammaln(d_arr + 1) - gammaln(r_arr + 1) - gammaln(d_arr - r_arr + 1)

    # emission[state, t] = sigma(i, r_t, d_t)
    emission = np.zeros((n_states, n_years), dtype=float)
    for i, p_i in enumerate(probs):
        log_p = math.log(p_i)
        log_q = math.log(1.0 - p_i)
        emission[i, :] = -(log_binom + r_arr * log_p + (d_arr - r_arr) * log_q)

    # Transition matrix tau(i -> j)
    tau = np.zeros((n_states, n_states), dtype=float)
    for i in range(n_states):
        for j in range(i + 1, n_states):
            tau[i, j] = float(j - i) * gamma * ln_n

    dp = np.zeros((n_years, n_states), dtype=float)
    back = np.zeros((n_years, n_states), dtype=int)

    for j in range(n_states):
        dp[0, j] = tau[0, j] + emission[j, 0]
        back[0, j] = 0

    for t in range(1, n_years):
        for j in range(n_states):
            cand = dp[t - 1, :] + tau[:, j]
            best_i = int(np.argmin(cand))
            dp[t, j] = float(cand[best_i]) + emission[j, t]
            back[t, j] = best_i

    states = [0] * n_years
    states[-1] = int(np.argmin(dp[-1, :]))
    for t in range(n_years - 2, -1, -1):
        states[t] = int(back[t + 1, states[t + 1]])

    bursts: list[dict[str, Any]] = []
    t = 0
    while t < n_years:
        if states[t] >= 1:
            start_idx = t
            while t + 1 < n_years and states[t + 1] >= 1:
                t += 1
            end_idx = t
            weight = float(
                sum(emission[0, k] - emission[states[k], k] for k in range(start_idx, end_idx + 1))
            )
            seg_r = r_arr[start_idx : end_idx + 1]
            seg_y = y_arr[start_idx : end_idx + 1]
            peak_pos = int(np.argmax(seg_r))
            bursts.append(
                {
                    "start_year": int(y_arr[start_idx]),
                    "end_year": int(y_arr[end_idx]),
                    "duration_years": int(end_idx - start_idx + 1),
                    "max_level": int(max(states[start_idx : end_idx + 1])),
                    "burst_strength": round(weight, 4),
                    "peak_year": int(seg_y[peak_pos]),
                    "peak_freq": int(seg_r[peak_pos]),
                }
            )
        t += 1
    return bursts


def detect_top_keyword_bursts(
    df: pd.DataFrame,
    lexicons: dict[str, Any],
    min_freq: int = 5,
    top_n: int = 20,
    s: float = 2.0,
    gamma: float = 1.0,
) -> dict[str, Any]:
    """Detect Top-N strongest Kleinberg keyword bursts across 2006-2026 on exact N=754."""
    n_total = assert_single_denominator(df)
    terms_per_paper, _ = extract_harmonized_terms_per_paper(df, lexicons)

    years = np.arange(int(df["pub_year"].min()), int(df["pub_year"].max()) + 1, dtype=int)
    year_pos = {int(y): idx for idx, y in enumerate(years)}

    d_counts = np.zeros(len(years), dtype=int)
    term_totals: Counter[str] = Counter()
    term_year_counts: dict[str, np.ndarray] = {}

    for terms, yr in zip(terms_per_paper, df["pub_year"].astype(int)):
        if not terms:
            continue
        yi = year_pos[int(yr)]
        d_counts[yi] += 1
        for t in terms:
            term_totals[t] += 1
            if t not in term_year_counts:
                term_year_counts[t] = np.zeros(len(years), dtype=int)
            term_year_counts[t][yi] += 1

    eligible_terms = sorted(t for t, c in term_totals.items() if c >= min_freq)

    def _run_params(s_val: float, g_val: float) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for term in eligible_terms:
            r_vec = term_year_counts[term]
            bursts = kleinberg_binomial_burst(r_vec, d_counts, years, s=s_val, gamma=g_val)
            if not bursts:
                continue
            strongest = max(bursts, key=lambda b: (b["burst_strength"], b["duration_years"]))
            rows.append(
                {
                    "term": term,
                    "total_freq": int(term_totals[term]),
                    **strongest,
                    "burst_intervals_count": int(len(bursts)),
                    "yearly_counts": {int(y): int(c) for y, c in zip(years, r_vec) if c > 0},
                }
            )
        rows.sort(key=lambda x: (-x["burst_strength"], -x["total_freq"], x["term"]))
        return rows

    s_used, gamma_used = s, gamma
    fallback_used = False
    detected = _run_params(s_used, gamma_used)
    if len(detected) < top_n:
        fallback_rows = _run_params(1.5, 0.5)
        if len(fallback_rows) > len(detected):
            detected = fallback_rows
            s_used, gamma_used = 1.5, 0.5
            fallback_used = True

    top_rows = []
    for idx, item in enumerate(detected[:top_n], start=1):
        top_rows.append({"rank": idx, **item})

    burst_df = pd.DataFrame(
        [
            {k: v for k, v in r.items() if k != "yearly_counts"}
            for r in top_rows
        ]
    )
    return {
        "fixed_denominator_n": n_total,
        "year_range": f"{int(years[0])}-{int(years[-1])}",
        "eligible_terms_n": int(len(eligible_terms)),
        "total_bursting_terms": int(len(detected)),
        "s_param": s_used,
        "gamma_param": gamma_used,
        "relaxed_fallback_used": fallback_used,
        "top_bursts": top_rows,
        "top_bursts_df": burst_df,
    }
