from __future__ import annotations

import numpy as np
import pandas as pd


def finite_mean_bv_mask(segment_df: pd.DataFrame) -> pd.Series:
    if "mean_bv" not in segment_df.columns:
        raise ValueError("segment table must contain a mean_bv column")
    values = pd.to_numeric(segment_df["mean_bv"], errors="coerce").to_numpy(dtype=float)
    return pd.Series(np.isfinite(values), index=segment_df.index)


def build_fold_segment_labels(segment_df: pd.DataFrame, train_info_end: int) -> pd.DataFrame:
    result = segment_df.copy()
    result["mean_bv"] = pd.to_numeric(result["mean_bv"], errors="coerce")
    result["mean_bv_finite"] = finite_mean_bv_mask(result)
    result["is_training_segment"] = result["segment_end"].to_numpy(dtype=int) <= train_info_end + 1
    return result
