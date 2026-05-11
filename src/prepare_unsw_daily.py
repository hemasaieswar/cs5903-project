from pathlib import Path
import pandas as pd
import numpy as np

from config import UNSW_DAILY_DIR, VERIFY_DATASET_CSV
from utils import ensure_dir, try_find_col

def main():
    ensure_dir(VERIFY_DATASET_CSV.parent)

    csv_files = list(Path(UNSW_DAILY_DIR).glob("*.csv"))
    if not csv_files:
        print(f"No CSV files found in {UNSW_DAILY_DIR}")
        print("Download the processed packet metadata CSVs from the UNSW daily traces page and put them there.")
        return

    frames = []
    for file in csv_files:
        df = pd.read_csv(file, low_memory=False)

        size_col = try_find_col(df.columns, ["length", "pkt_len", "packet_length", "size"])
        time_col = try_find_col(df.columns, ["time", "timestamp", "frame.time_epoch"])
        src_col = try_find_col(df.columns, ["src", "source", "eth.src", "ip.src"])
        dst_col = try_find_col(df.columns, ["dst", "destination", "eth.dst", "ip.dst"])

        if size_col is None:
            continue

        tmp = pd.DataFrame()
        tmp["packet_size"] = pd.to_numeric(df[size_col], errors="coerce").fillna(0)

        if time_col is not None:
            tmp["timestamp"] = pd.to_numeric(df[time_col], errors="coerce").ffill()
        else:
            tmp["timestamp"] = np.arange(len(tmp))

        if src_col is not None:
            tmp["src"] = df[src_col].astype(str)
        else:
            tmp["src"] = "unknown"

        if dst_col is not None:
            tmp["dst"] = df[dst_col].astype(str)
        else:
            tmp["dst"] = "unknown"

        tmp["source_file"] = file.name
        frames.append(tmp)

    final_df = pd.concat(frames, ignore_index=True)
    final_df.to_csv(VERIFY_DATASET_CSV, index=False)
    print(f"Saved verification raw packet metadata: {VERIFY_DATASET_CSV}")

if __name__ == "__main__":
    main()
