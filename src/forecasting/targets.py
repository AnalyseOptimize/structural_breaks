from __future__ import annotations

import numpy as np
import pandas as pd


TARGET_COLUMNS = [
    "z",
    "v_target",
    "target_window_valid",
    "has_any_break",
    "has_qualifying_break",
    "late_break_ignored",
    "first_break_time",
    "first_break_lead",
    "number_of_breaks_within_horizon",
    "segment_before",
    "segment_after",
    "mean_bv_before",
    "mean_bv_after",
    "mean_bv_delta",
]


def validate_horizon_and_buffer(h: int, d: int) -> None:
    if h < 2:
        raise ValueError("horizon h must be at least 2")
    if not 0 <= d <= h - 2:
        raise ValueError(f"late-break buffer d must satisfy 0 <= d <= h - 2; got h={h}, d={d}")


def future_window_valid(times: pd.Series, h: int) -> np.ndarray:
    time_values = pd.to_datetime(times).reset_index(drop=True)
    n = len(time_values)
    valid_transition = np.zeros(n, dtype=bool)
    if n > 1:
        diff_ok = time_values.diff().eq(pd.Timedelta(minutes=1)).to_numpy()
        date_ok = time_values.dt.normalize().eq(time_values.shift(1).dt.normalize()).to_numpy()
        valid_transition[1:] = diff_ok[1:] & date_ok[1:]

    valid = np.zeros(n, dtype=bool)
    if n <= h:
        return valid
    transition_int = valid_transition.astype(int)
    prefix = np.r_[0, np.cumsum(transition_int)]
    for t in range(n - h):
        valid[t] = (prefix[t + h + 1] - prefix[t + 1]) == h
    return valid


def future_mean_bv(bv: pd.Series, h: int, valid_window: np.ndarray) -> np.ndarray:
    values = pd.to_numeric(bv, errors="coerce").to_numpy(dtype=float)
    n = len(values)
    result = np.full(n, np.nan, dtype=float)
    finite = np.isfinite(values).astype(int)
    clean = np.where(np.isfinite(values), values, 0.0)
    prefix_sum = np.r_[0.0, np.cumsum(clean)]
    prefix_count = np.r_[0, np.cumsum(finite)]
    for t in range(max(0, n - h)):
        if not valid_window[t]:
            continue
        if (prefix_count[t + h + 1] - prefix_count[t + 1]) != h:
            continue
        result[t] = (prefix_sum[t + h + 1] - prefix_sum[t + 1]) / h
    return result


def _safe_timestamp(times: pd.Series, index: int | float) -> object:
    if np.isnan(index):
        return pd.NaT
    return times.iloc[int(index)]


def volatility_shift_direction(before_bv: float, after_bv: float) -> int:
    if not np.isfinite(before_bv) or not np.isfinite(after_bv):
        return 0
    delta = after_bv - before_bv
    if delta > 0:
        return 1
    if delta < 0:
        return -1
    return 0


def build_directional_target(
    df: pd.DataFrame,
    segment_labels: pd.DataFrame,
    h: int,
    d: int,
) -> pd.DataFrame:
    validate_horizon_and_buffer(h, d)
    n = len(df)
    cp = df["cp"].fillna(0).to_numpy(dtype=int)
    break_positions = np.flatnonzero(cp == 1)
    segment_id = df["segment_id"].to_numpy(dtype=int)

    label_by_segment = segment_labels.set_index("segment")
    mean_bv_by_segment = label_by_segment["mean_bv"].to_dict()

    valid_window = future_window_valid(df["time"], h)
    v_target = future_mean_bv(df["bv"], h, valid_window)

    z = np.zeros(n, dtype=int)
    has_any = np.zeros(n, dtype=bool)
    has_qualifying = np.zeros(n, dtype=bool)
    late_ignored = np.zeros(n, dtype=bool)
    first_break_idx = np.full(n, np.nan, dtype=float)
    first_break_lead = np.full(n, np.nan, dtype=float)
    break_count = np.zeros(n, dtype=int)
    segment_before = np.full(n, np.nan, dtype=float)
    segment_after = np.full(n, np.nan, dtype=float)
    mean_bv_before = np.full(n, np.nan, dtype=float)
    mean_bv_after = np.full(n, np.nan, dtype=float)
    mean_bv_delta = np.full(n, np.nan, dtype=float)

    for t in range(n):
        horizon_end = t + h
        if horizon_end >= n:
            continue

        left = np.searchsorted(break_positions, t + 1, side="left")
        right = np.searchsorted(break_positions, horizon_end, side="right")
        count = int(right - left)
        break_count[t] = count
        if count == 0:
            continue

        first = int(break_positions[left])
        late_start = t + h - d
        has_any[t] = True
        first_break_idx[t] = first
        first_break_lead[t] = first - t

        if first >= late_start:
            late_ignored[t] = True
            z[t] = 0
            continue

        has_qualifying[t] = True
        before_segment = int(segment_id[first - 1]) if first > 0 else int(segment_id[first])
        after_segment = int(segment_id[first])
        before_bv = mean_bv_by_segment.get(before_segment, np.nan)
        after_bv = mean_bv_by_segment.get(after_segment, np.nan)
        segment_before[t] = before_segment
        segment_after[t] = after_segment
        mean_bv_before[t] = before_bv
        mean_bv_after[t] = after_bv
        if np.isfinite(before_bv) and np.isfinite(after_bv):
            mean_bv_delta[t] = after_bv - before_bv
        z[t] = volatility_shift_direction(before_bv, after_bv)

    target = pd.DataFrame(
        {
            "row_id": np.arange(n, dtype=int),
            "z": z,
            "v_target": v_target,
            "target_window_valid": valid_window,
            "has_any_break": has_any,
            "has_qualifying_break": has_qualifying,
            "late_break_ignored": late_ignored,
            "first_break_index": first_break_idx,
            "first_break_time": [_safe_timestamp(df["time"], idx) for idx in first_break_idx],
            "first_break_lead": first_break_lead,
            "number_of_breaks_within_horizon": break_count,
            "segment_before": segment_before,
            "segment_after": segment_after,
            "mean_bv_before": mean_bv_before,
            "mean_bv_after": mean_bv_after,
            "mean_bv_delta": mean_bv_delta,
        }
    )
    target["break_eval_group"] = np.select(
        [
            target["has_qualifying_break"].to_numpy(dtype=bool),
            target["late_break_ignored"].to_numpy(dtype=bool),
            ~target["has_any_break"].to_numpy(dtype=bool),
        ],
        ["qualifying_break", "late_break_ignored_z0", "no_break_z0"],
        default="other_z0",
    )
    return target


def assert_target_boundary_rules() -> None:
    df = pd.DataFrame(
        {
            "time": pd.date_range("2024-01-01 09:30:00", periods=30, freq="min"),
            "bv": np.linspace(1.0, 2.0, 30),
            "log_returns": np.linspace(0.0, 0.01, 30),
            "volume": np.ones(30),
            "cp": 0,
        }
    )
    df["segment_id"] = 0
    labels = pd.DataFrame(
        {
            "segment": [0, 1],
            "mean_bv": [1.0, 2.0],
        }
    )

    h, d = 15, 2
    df1 = df.copy()
    df1.loc[12, "cp"] = 1
    df1["segment_id"] = df1["cp"].cumsum()
    target1 = build_directional_target(df1, labels, h=h, d=d)
    assert target1.loc[0, "has_qualifying_break"]
    assert target1.loc[0, "z"] == 1
    assert target1.loc[0, "mean_bv_delta"] > 0

    df2 = df.copy()
    df2.loc[13, "cp"] = 1
    df2["segment_id"] = df2["cp"].cumsum()
    target2 = build_directional_target(df2, labels, h=h, d=d)
    assert not target2.loc[0, "has_qualifying_break"]
    assert target2.loc[0, "late_break_ignored"]
    assert target2.loc[0, "z"] == 0

    target3 = build_directional_target(df, labels, h=h, d=d)
    assert not target3.loc[0, "has_any_break"]
    assert target3.loc[0, "z"] == 0

    descending_labels = pd.DataFrame(
        {
            "segment": [0, 1],
            "mean_bv": [2.0, 1.0],
        }
    )
    target4 = build_directional_target(df1, descending_labels, h=h, d=d)
    assert target4.loc[0, "has_qualifying_break"]
    assert target4.loc[0, "z"] == -1
    assert target4.loc[0, "mean_bv_delta"] < 0

    target_d0 = build_directional_target(df1, labels, h=h, d=0)
    target_d2 = build_directional_target(df1, labels, h=h, d=2)
    np.testing.assert_allclose(target_d0["v_target"], target_d2["v_target"], equal_nan=True)
