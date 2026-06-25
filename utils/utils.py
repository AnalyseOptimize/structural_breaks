import pandas as pd
from pathlib import Path
from typing import List


def load_data() -> List[pd.DataFrame]:
    # read all data frames from data/ and return List[pd.DataFrame]
    data_dir = Path(__file__).resolve().parents[1] / "data"
    dataframes = []

    for csv_path in sorted(data_dir.glob("*.csv")):
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        if "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"])
            df = df.sort_values("time").reset_index(drop=True)
        dataframes.append(df)

    return dataframes
