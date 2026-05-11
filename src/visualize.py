import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
import pandas as pd
from pathlib import Path
from config import RESULTS_DIR
import numpy as np

def ensure_viz_dir():
    out_dir = RESULTS_DIR / "visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir

def plot_confusion_matrix(y_true, y_pred, model_name, ax=None, save=True):
    cm = confusion_matrix(y_true, y_pred)
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.figure
        
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title(f'Confusion Matrix: {model_name}')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    
    if save and ax.figure == fig:
        out_dir = ensure_viz_dir()
        fig.tight_layout()
        fig.savefig(out_dir / f"{model_name.replace(' ', '_').lower()}_cm.png", dpi=300)
        plt.close(fig)

def plot_roc_curve(y_true, y_prob, model_name, ax=None, save=True):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.figure
        
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC Curve: {model_name}')
    ax.legend(loc="lower right")
    
    if save and ax.figure == fig:
        out_dir = ensure_viz_dir()
        fig.tight_layout()
        fig.savefig(out_dir / f"{model_name.replace(' ', '_').lower()}_roc.png", dpi=300)
        plt.close(fig)

def plot_training_history(history, model_name):
    out_dir = ensure_viz_dir()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train')
    ax1.plot(history.history['val_accuracy'], label='Validation')
    ax1.set_title(f'{model_name} Accuracy')
    ax1.set_ylabel('Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.legend(loc='lower right')
    
    # Loss
    ax2.plot(history.history['loss'], label='Train')
    ax2.plot(history.history['val_loss'], label='Validation')
    ax2.set_title(f'{model_name} Loss')
    ax2.set_ylabel('Loss')
    ax2.set_xlabel('Epoch')
    ax2.legend(loc='upper right')
    
    fig.tight_layout()
    fig.savefig(out_dir / f"{model_name.replace(' ', '_').lower()}_history.png", dpi=300)
    plt.close(fig)

def plot_metrics_comparison():
    out_dir = ensure_viz_dir()
    metrics_dir = RESULTS_DIR / "metrics"
    
    if not metrics_dir.exists():
        print("No metrics found to compare.")
        return
        
    data = []
    for csv_file in metrics_dir.glob("*_metrics.csv"):
        model_id = csv_file.stem.replace("_metrics", "").upper()
        df = pd.read_csv(csv_file)
        metrics = {'Model': model_id}
        for _, row in df.iterrows():
            if row['metric'] in ['accuracy', 'precision', 'recall', 'f1']:
                metrics[row['metric'].capitalize()] = float(row['value'])
        data.append(metrics)
        
    if not data:
        print("No metric files with expected format found.")
        return
        
    df_compare = pd.DataFrame(data)
    df_melted = df_compare.melt(id_vars="Model", var_name="Metric", value_name="Score")
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df_melted, x='Metric', y='Score', hue='Model')
    plt.title('Model Comparison Across Metrics')
    plt.ylim(0, 1.05)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison.png", dpi=300)
    plt.close()
    print(f"Comparison plot saved to {out_dir / 'model_comparison.png'}")
