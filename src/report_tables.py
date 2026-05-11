from pathlib import Path
import pandas as pd
from config import RESULTS_DIR

def main():
    metric_files = list((RESULTS_DIR / "metrics").glob("*_metrics.csv"))
    rows = []

    for mf in metric_files:
        model = mf.stem.replace("_metrics", "")
        df = pd.read_csv(mf)
        row = {"model": model}
        for _, r in df.iterrows():
            if r["metric"] in ["accuracy", "precision", "recall", "f1"]:
                row[r["metric"]] = r["value"]
        rows.append(row)

    out = pd.DataFrame(rows)
    out = out.sort_values("model")
    out.to_csv(RESULTS_DIR / "metrics" / "model_summary.csv", index=False)
    print(out)

if __name__ == "__main__":
    main()
