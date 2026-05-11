from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

from config import MAIN_DATASET_CSV, RANDOM_STATE, TEST_SIZE, RESULTS_DIR
from utils import ensure_dir, summarize_metrics, save_metrics
from visualize import plot_confusion_matrix, plot_roc_curve, plot_metrics_comparison
FEATURES = [
    "total_bytes", "packet_count", "duration", "byte_rate", "packet_rate",
    "bytes_per_packet", "directional_asymmetry", "upload_bytes",
    "download_bytes", "upload_rate"
]

def run():
    ensure_dir(RESULTS_DIR / "metrics")
    ensure_dir(RESULTS_DIR / "models")

    df = pd.read_csv(MAIN_DATASET_CSV)
    df = df.dropna(subset=["label"])
    
    # Subsample data to prevent SVM kernel computation from hanging on millions of rows
    if len(df) > 20000:
        df = df.sample(n=20000, random_state=RANDOM_STATE)

    X = df[FEATURES]
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_prob = rf.predict_proba(X_test)[:, 1]
    rf_metrics = summarize_metrics(y_test, rf_pred)
    save_metrics(rf_metrics, RESULTS_DIR / "metrics" / "rf_metrics.csv")
    plot_confusion_matrix(y_test, rf_pred, "Random Forest")
    plot_roc_curve(y_test, rf_prob, "Random Forest")
    print("Random Forest complete")

    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", class_weight="balanced", probability=True))
    ])
    svm.fit(X_train, y_train)
    svm_pred = svm.predict(X_test)
    svm_prob = svm.predict_proba(X_test)[:, 1]
    svm_metrics = summarize_metrics(y_test, svm_pred)
    save_metrics(svm_metrics, RESULTS_DIR / "metrics" / "svm_metrics.csv")
    plot_confusion_matrix(y_test, svm_pred, "SVM")
    plot_roc_curve(y_test, svm_prob, "SVM")
    print("SVM complete")

    hgbc = HistGradientBoostingClassifier(
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )
    hgbc.fit(X_train, y_train)
    hgbc_pred = hgbc.predict(X_test)
    hgbc_prob = hgbc.predict_proba(X_test)[:, 1]
    hgbc_metrics = summarize_metrics(y_test, hgbc_pred)
    save_metrics(hgbc_metrics, RESULTS_DIR / "metrics" / "hgbc_metrics.csv")
    plot_confusion_matrix(y_test, hgbc_pred, "HGBC")
    plot_roc_curve(y_test, hgbc_prob, "HGBC")
    print("HGBC complete")

    print("\nRF:\n", rf_metrics["classification_report"])
    print("\nSVM:\n", svm_metrics["classification_report"])
    print("\nHGBC:\n", hgbc_metrics["classification_report"])
    
    # Generate comparative plot after completing run
    plot_metrics_comparison()

if __name__ == "__main__":
    run()
