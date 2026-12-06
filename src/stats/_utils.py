"""Shared statistical helpers, Monte Carlo tests, FDR, and strict JSON utilities for Phase 4."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

Z_95 = 1.959963984540054
SPARSE_RARE_SINGLE_GROUPS = ("Dyschezia_Only", "FuncDiarrhea_Only")


def add_collapsed_disorder_reg_column(
    df: pd.DataFrame,
    min_events: int = 15,
    source_col: str = "disorder_group",
    target_col: str = "disorder_group_reg",
    collapsed_label: str = "Other_Rare_Early_DGBI_Single",
) -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    """Collapse sparse rare single-disorder cells (< min_events) for regression stability."""
    out = df.copy()
    counts = {str(k): int(v) for k, v in out[source_col].astype(str).value_counts().to_dict().items()}
    present_rare = [g for g in SPARSE_RARE_SINGLE_GROUPS if counts.get(g, 0) > 0]
    collapse_set = set(present_rare) if present_rare and any(counts.get(g, 0) < min_events for g in present_rare) else set()
    out[target_col] = out[source_col].astype(str).apply(lambda g: collapsed_label if g in collapse_set else g)
    present_levels = set(out[target_col].astype(str))
    ordered_candidates = [
        "Colic_Only",
        "Regurgitation_Only",
        collapsed_label if collapse_set else None,
        "Dyschezia_Only" if "Dyschezia_Only" not in collapse_set else None,
        "FuncDiarrhea_Only" if "FuncDiarrhea_Only" not in collapse_set else None,
        "Multi_Disorder_Overlap",
    ]
    reg_levels = [lvl for lvl in ordered_candidates if lvl is not None and lvl in present_levels]
    return out, reg_levels, counts


def assert_single_denominator(df: pd.DataFrame, expected_n: int | None = None) -> int:
    """Verify the locked single-denominator invariant and return `N`."""
    n = int(len(df))
    if n <= 0:
        raise ValueError("Master corpus is empty; Phase 4 cannot proceed.")
    if "included" in df.columns and not bool(df["included"].all()):
        excluded_n = int((~df["included"].astype(bool)).sum())
        raise ValueError(f"Single-denominator violation: {excluded_n} non-included records found.")
    if expected_n is not None and n != expected_n:
        raise ValueError(f"Expected denominator N={expected_n}, got N={n}.")
    return n


def to_jsonable(obj: Any) -> Any:
    """Recursively convert NumPy/Pandas types into strict JSON-serializable Python values."""
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, pd.Series):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (pd.Timestamp, pd.Timedelta)):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if pd.isna(obj):
        return None
    return str(obj)


def write_json_strict(path: Path, data: Any) -> None:
    """Write strictly valid JSON (`allow_nan=False`) encoded as UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = to_jsonable(data)
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def as_str_list(val: Any) -> list[str]:
    """Safely extract stripped non-empty strings from list/ndarray/tuple values."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return []
    if hasattr(val, "tolist"):
        val = val.tolist()
    if isinstance(val, (list, tuple, set)):
        return [str(x).strip() for x in val if x is not None and str(x).strip()]
    txt = str(val).strip()
    return [txt] if txt else []


def round_opt(val: float | None, ndigits: int = 4) -> float | None:
    """Round finite floats cleanly while preserving None/NaN as None."""
    if val is None:
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, ndigits)


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Compute 95% Wilson score interval in percentage units `[0.0, 100.0]`."""
    if n <= 0:
        return (0.0, 0.0)
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(max(0.0, (p * (1.0 - p) / n) + (z2 / (4.0 * n * n))))
    low = max(0.0, (center - half) * 100.0)
    high = min(100.0, (center + half) * 100.0)
    return (low, high)


def newcombe_diff_ci(k1: int, n1: int, k2: int, n2: int, z: float = Z_95) -> tuple[float, float]:
    """Compute Newcombe-Wilson 95% CI for proportion difference `(k2/n2 - k1/n1) * 100`."""
    if n1 <= 0 or n2 <= 0:
        return (0.0, 0.0)
    p1 = float(k1) / float(n1)
    p2 = float(k2) / float(n2)
    l1_pct, u1_pct = wilson_ci(k1, n1, z=z)
    l2_pct, u2_pct = wilson_ci(k2, n2, z=z)
    l1, u1 = l1_pct / 100.0, u1_pct / 100.0
    l2, u2 = l2_pct / 100.0, u2_pct / 100.0
    diff = p2 - p1
    low = diff - math.sqrt(max(0.0, (p2 - l2) ** 2 + (u1 - p1) ** 2))
    high = diff + math.sqrt(max(0.0, (u2 - p2) ** 2 + (p1 - l1) ** 2))
    return (low * 100.0, high * 100.0)


def bh_fdr(p_values: list[float | None]) -> list[float | None]:
    """Apply Benjamini-Hochberg FDR adjustment preserving `None` slots."""
    valid_indices: list[int] = []
    valid_ps: list[float] = []
    for i, p in enumerate(p_values):
        if p is not None and not math.isnan(float(p)) and not math.isinf(float(p)):
            valid_indices.append(i)
            valid_ps.append(min(1.0, max(0.0, float(p))))
    out: list[float | None] = [None] * len(p_values)
    if not valid_ps:
        return out
    _, q_vals, _, _ = multipletests(valid_ps, method="fdr_bh")
    for idx, q in zip(valid_indices, q_vals):
        out[idx] = float(q)
    return out


def cochran_armitage_trend_test(
    scores: np.ndarray | list[float],
    events: np.ndarray | list[int],
    totals: np.ndarray | list[int],
) -> dict[str, Any]:
    """Exact closed-form Cochran-Armitage linear trend test across ordered categories."""
    x = np.asarray(scores, dtype=float)
    r = np.asarray(events, dtype=float)
    n = np.asarray(totals, dtype=float)
    mask = n > 0
    x, r, n = x[mask], r[mask], n[mask]
    total_n = float(n.sum())
    total_r = float(r.sum())
    if len(x) < 2 or total_n <= 0.0 or total_r <= 0.0 or total_r >= total_n:
        return {"z_stat": 0.0, "p_value": 1.0, "direction": "flat"}

    p_bar = total_r / total_n
    x_bar = float((n * x).sum() / total_n)
    dx = x - x_bar
    num = float((r * dx).sum())
    var = float(p_bar * (1.0 - p_bar) * (n * (dx**2)).sum())
    if var <= 0.0:
        return {"z_stat": 0.0, "p_value": 1.0, "direction": "flat"}

    z_stat = num / math.sqrt(var)
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    direction = "increasing" if z_stat > 1e-12 else ("decreasing" if z_stat < -1e-12 else "flat")
    return {
        "z_stat": round(z_stat, 4),
        "p_value": float(p_val),
        "direction": direction,
    }


def monte_carlo_chi2_test(
    table: np.ndarray | list[list[int]],
    n_sim: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Pearson chi-square test plus fixed-margin Monte Carlo permutation check for small cells."""
    arr = np.asarray(table, dtype=int)
    row_mask = arr.sum(axis=1) > 0
    col_mask = arr.sum(axis=0) > 0
    arr = arr[np.ix_(row_mask, col_mask)]
    n_rows, n_cols = arr.shape
    total_n = int(arr.sum())
    if n_rows < 2 or n_cols < 2 or total_n == 0:
        return {
            "chi2": 0.0,
            "dof": 0,
            "p_asymptotic": 1.0,
            "p_monte_carlo": 1.0,
            "min_expected": 0.0,
            "used_monte_carlo": False,
            "p_value": 1.0,
            "n_sim": 0,
        }

    chi2_obs, p_asymp, dof, expected = stats.chi2_contingency(arr, correction=False)
    min_exp = float(np.min(expected))
    run_mc = (min_exp < 5.0) or (n_rows > 2 or n_cols > 2)

    p_mc: float | None = None
    if run_mc and n_sim > 0:
        row_sums = arr.sum(axis=1)
        col_sums = arr.sum(axis=0)
        row_labels = np.repeat(np.arange(n_rows), row_sums) * n_cols
        col_labels = np.repeat(np.arange(n_cols), col_sums)
        exp_flat = expected.ravel().astype(np.float64)
        rng = np.random.default_rng(seed)

        exceed = 0
        min_len = n_rows * n_cols
        for _ in range(n_sim):
            rng.shuffle(col_labels)
            counts = np.bincount(row_labels + col_labels, minlength=min_len).astype(np.float64)
            chi2_sim = float(np.sum(((counts - exp_flat) ** 2) / exp_flat))
            if chi2_sim >= chi2_obs - 1e-12:
                exceed += 1
        p_mc = float((1 + exceed) / (1 + n_sim))

    used_mc = bool(min_exp < 5.0 and p_mc is not None)
    p_final = float(p_mc) if used_mc else float(p_asymp)
    return {
        "chi2": round(float(chi2_obs), 4),
        "dof": int(dof),
        "p_asymptotic": float(p_asymp),
        "p_monte_carlo": float(p_mc) if p_mc is not None else None,
        "min_expected": round(min_exp, 3),
        "used_monte_carlo": used_mc,
        "p_value": p_final,
        "n_sim": int(n_sim) if run_mc else 0,
    }


def haldane_anscombe_or_ci(a: int, b: int, c: int, d: int, z: float = Z_95) -> dict[str, Any]:
    """Compute Haldane-Anscombe corrected odds ratio & Woolf 95% CI when any cell is 0."""
    needs_corr = min(a, b, c, d) == 0
    aa, bb, cc, dd = (a + 0.5, b + 0.5, c + 0.5, d + 0.5) if needs_corr else (float(a), float(b), float(c), float(d))
    or_val = (aa * dd) / (bb * cc)
    se_log = math.sqrt((1.0 / aa) + (1.0 / bb) + (1.0 / cc) + (1.0 / dd))
    ci_low = math.exp(math.log(or_val) - z * se_log)
    ci_high = math.exp(math.log(or_val) + z * se_log)
    return {
        "odds_ratio_haldane": round(or_val, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "haldane_corrected": needs_corr,
    }
