from pathlib import Path
import pandas as pd
import numpy as np

from config import (
    UNSW_IOTRAFFIC_FLOWS_DIR, MAIN_DATASET_CSV,
    CAMERA_KEYWORDS, NON_CAMERA_KEYWORDS
)
from utils import ensure_dir, label_from_name, try_find_col

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()

    # Flexible column matching for common flow-level fields
    bytes_col = try_find_col(df.columns, ["bytes", "totbytes", "total_bytes", "sum_bytes"])
    pkts_col = try_find_col(df.columns, ["packets", "pkts", "total_packets"])
    dur_col = try_find_col(df.columns, ["duration", "dur", "flow_duration"])
    src2dst_bytes_col = try_find_col(df.columns, ["src2dst_bytes", "bytes_a_to_b", "sbytes"])
    dst2src_bytes_col = try_find_col(df.columns, ["dst2src_bytes", "bytes_b_to_a", "dbytes"])

    if bytes_col is None and src2dst_bytes_col is not None and dst2src_bytes_col is not None:
        df["__total_bytes__"] = pd.to_numeric(df[src2dst_bytes_col], errors="coerce").fillna(0) + \
                                pd.to_numeric(df[dst2src_bytes_col], errors="coerce").fillna(0)
        bytes_col = "__total_bytes__"

    if pkts_col is None:
        # fallback
        df["__pkts__"] = 1
        pkts_col = "__pkts__"

    if dur_col is None:
        df["__dur__"] = 1.0
        dur_col = "__dur__"

    if bytes_col is None:
        df["__total_bytes__"] = 0
        bytes_col = "__total_bytes__"

    out["total_bytes"] = pd.to_numeric(df[bytes_col], errors="coerce").fillna(0)
    out["packet_count"] = pd.to_numeric(df[pkts_col], errors="coerce").fillna(0)
    out["duration"] = pd.to_numeric(df[dur_col], errors="coerce").replace(0, np.nan).fillna(1.0)

    out["byte_rate"] = out["total_bytes"] / out["duration"]
    out["packet_rate"] = out["packet_count"] / out["duration"]
    out["bytes_per_packet"] = out["total_bytes"] / out["packet_count"].replace(0, np.nan)
    out["bytes_per_packet"] = out["bytes_per_packet"].fillna(0)

    if src2dst_bytes_col is not None and dst2src_bytes_col is not None:
        sbytes = pd.to_numeric(df[src2dst_bytes_col], errors="coerce").fillna(0)
        dbytes = pd.to_numeric(df[dst2src_bytes_col], errors="coerce").fillna(0)
        out["directional_asymmetry"] = sbytes / (sbytes + dbytes + 1e-9)
        out["upload_bytes"] = sbytes
        out["download_bytes"] = dbytes
        out["upload_rate"] = sbytes / out["duration"]
    else:
        out["directional_asymmetry"] = 0.5
        out["upload_bytes"] = 0
        out["download_bytes"] = 0
        out["upload_rate"] = 0

    return out

def main():
    ensure_dir(MAIN_DATASET_CSV.parent)

    rows = []
    csv_files = list(Path(UNSW_IOTRAFFIC_FLOWS_DIR).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {UNSW_IOTRAFFIC_FLOWS_DIR}")

    for file in csv_files:
        device_name = file.stem
        label = label_from_name(device_name, CAMERA_KEYWORDS, NON_CAMERA_KEYWORDS)

        # Skip files that are not clearly camera / non-camera until you inspect them manually
        if label is None:
            continue

        df = pd.read_csv(file, low_memory=False)
        feats = engineer_features(df)
        feats["device_name"] = device_name
        feats["source_dataset"] = "UNSW_IoTraffic"
        feats["label"] = label
        rows.append(feats)

    final_df = pd.concat(rows, ignore_index=True)
    final_df.to_csv(MAIN_DATASET_CSV, index=False)
    print(f"Saved main dataset: {MAIN_DATASET_CSV}")
    print(final_df["label"].value_counts(dropna=False))
    print(final_df.head())

if __name__ == "__main__":
    main()
