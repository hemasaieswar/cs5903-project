from pathlib import Path
import pandas as pd
import numpy as np

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def safe_lower(s):
    return str(s).lower() if s is not None else ""

def label_from_name(name: str, camera_keywords, non_camera_keywords):
    n = safe_lower(name)
    if any(k in n for k in camera_keywords):
        return 1
    if any(k in n for k in non_camera_keywords):
        return 0
    return None

def summarize_metrics(y_true, y_pred):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, zero_division=0)
    }

def save_metrics(metrics: dict, out_file: Path):
    rows = []
    for k, v in metrics.items():
        if isinstance(v, (list, dict, str)):
            rows.append({"metric": k, "value": str(v)})
        else:
            rows.append({"metric": k, "value": float(v)})
    pd.DataFrame(rows).to_csv(out_file, index=False)

def try_find_col(columns, candidates):
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for c in columns:
        lc = c.lower()
        if any(cand.lower() in lc for cand in candidates):
            return c
    return None
