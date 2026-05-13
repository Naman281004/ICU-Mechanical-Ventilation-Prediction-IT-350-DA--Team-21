import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, cross_validate,
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, classification_report, confusion_matrix,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


def train_random_forest(X_train, y_train, random_state=42):
    print("\n" + "-" * 50)
    print("  MODEL 1: Random Forest Classifier")
    print("-" * 50)

    param_distributions = {
        "n_estimators": [50, 100, 200, 300, 500],
        "max_depth": [3, 5, 7, 10, 15, None],
        "min_samples_split": [2, 5, 10, 15],
        "min_samples_leaf": [1, 2, 4, 8],
        "max_features": ["sqrt", "log2", 0.3, 0.5, 0.7],
        "class_weight": ["balanced", "balanced_subsample", None],
    }

    rf = RandomForestClassifier(random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    search = RandomizedSearchCV(
        rf,
        param_distributions=param_distributions,
        n_iter=40,
        cv=cv,
        scoring="f1",
        random_state=random_state,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)

    print(f"  Best CV F1: {search.best_score_:.4f}")
    print(f"  Best params: {search.best_params_}")

    return search.best_estimator_, search.best_params_, search.cv_results_


def train_xgboost(X_train, y_train, random_state=42):
    print("\n" + "-" * 50)
    print("  MODEL 2: XGBoost Classifier")
    print("-" * 50)

    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    default_spw = n_neg / max(n_pos, 1)

    param_distributions = {
        "n_estimators": [50, 100, 200, 300, 500],
        "max_depth": [3, 4, 5, 6, 7, 8],
        "learning_rate": [0.01, 0.05, 0.1, 0.2, 0.3],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "gamma": [0, 0.1, 0.3, 0.5, 1.0],
        "reg_alpha": [0, 0.01, 0.1, 1.0],
        "scale_pos_weight": [1, default_spw, default_spw * 0.5],
    }

    xgb = XGBClassifier(
        random_state=random_state,
        eval_metric="logloss",
        use_label_encoder=False,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    search = RandomizedSearchCV(
        xgb,
        param_distributions=param_distributions,
        n_iter=40,
        cv=cv,
        scoring="f1",
        random_state=random_state,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)

    print(f"  Best CV F1: {search.best_score_:.4f}")
    print(f"  Best params: {search.best_params_}")

    return search.best_estimator_, search.best_params_, search.cv_results_


def train_neural_network(X_train, y_train, random_state=42):
    print("\n" + "-" * 50)
    print("  MODEL 3: Neural Network (MLP) Classifier")
    print("-" * 50)

    param_distributions = {
        "hidden_layer_sizes": [
            (64,), (128,), (64, 32), (128, 64),
            (128, 64, 32), (256, 128), (100,), (100, 50),
        ],
        "activation": ["relu", "tanh"],
        "solver": ["adam"],
        "alpha": [0.0001, 0.001, 0.01, 0.1],
        "learning_rate": ["constant", "adaptive"],
        "learning_rate_init": [0.001, 0.01, 0.0005],
        "max_iter": [500],
        "early_stopping": [True],
        "validation_fraction": [0.15],
        "batch_size": ["auto", 16, 32],
    }

    mlp = MLPClassifier(random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    search = RandomizedSearchCV(
        mlp,
        param_distributions=param_distributions,
        n_iter=40,
        cv=cv,
        scoring="f1",
        random_state=random_state,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)

    print(f"  Best CV F1: {search.best_score_:.4f}")
    print(f"  Best params: {search.best_params_}")

    return search.best_estimator_, search.best_params_, search.cv_results_


def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
    }

    print(f"\n  {model_name} -- Test Results:")
    for k, v in metrics.items():
        if k != "Model":
            print(f"    {k}: {v:.4f}")

    print(f"\n  Classification Report:\n{classification_report(y_test, y_pred)}")
    return metrics


def cross_validate_models(models_dict, X_train, y_train, random_state=42):
    print("\n" + "-" * 50)
    print("  K-FOLD CROSS-VALIDATION (5-Fold, Stratified)")
    print("-" * 50)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    cv_results = {}
    for name, model in models_dict.items():
        print(f"\n  Cross-validating {name}...")
        scores = cross_validate(
            model, X_train, y_train,
            cv=cv, scoring=scoring, n_jobs=-1,
        )
        result = {}
        for metric in scoring:
            key = f"test_{metric}"
            vals = scores[key]
            result[metric] = (vals.mean(), vals.std())
            print(f"    {metric}: {vals.mean():.4f} +/- {vals.std():.4f}")
        cv_results[name] = result

    return cv_results


def plot_model_comparison(metrics_rf, metrics_xgb, metrics_nn,
                          rf_model, xgb_model, nn_model,
                          X_test, y_test, plots_dir):
    metric_names = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    rf_vals = [metrics_rf[m] for m in metric_names]
    xgb_vals = [metrics_xgb[m] for m in metric_names]
    nn_vals = [metrics_nn[m] for m in metric_names]

    x = np.arange(len(metric_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width, rf_vals, width, label="Random Forest",
                   color="#2196F3", alpha=0.85, edgecolor="white")
    bars2 = ax.bar(x, xgb_vals, width, label="XGBoost",
                   color="#FF5722", alpha=0.85, edgecolor="white")
    bars3 = ax.bar(x + width, nn_vals, width, label="Neural Network",
                   color="#9C27B0", alpha=0.85, edgecolor="white")

    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison -- Key Metrics", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=11)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", alpha=0.3)

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    path = os.path.join(plots_dir, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")

    fig, ax = plt.subplots(figsize=(8, 7))
    for model, name, color in [
        (rf_model, "Random Forest", "#2196F3"),
        (xgb_model, "XGBoost", "#FF5722"),
        (nn_model, "Neural Network", "#9C27B0"),
    ]:
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=color, linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, linewidth=1)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve Comparison", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="lower right")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(plots_dir, "roc_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_confusion_matrices(models_dict, X_test, y_test, plots_dir):
    n_models = len(models_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4.5))
    if n_models == 1:
        axes = [axes]

    class_labels = ["No Vent", "Vent"]

    for ax, (name, model) in zip(axes, models_dict.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=class_labels, yticklabels=class_labels,
                    linewidths=1, linecolor="white",
                    annot_kws={"size": 16, "weight": "bold"})
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("Actual", fontsize=11)
        ax.set_title(f"{name}", fontsize=12, fontweight="bold")

    plt.suptitle("Confusion Matrices", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(plots_dir, "confusion_matrices.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_cv_results(cv_results, plots_dir):
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    model_names = list(cv_results.keys())
    colors = {"Random Forest": "#2196F3", "XGBoost": "#FF5722", "Neural Network": "#9C27B0"}

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(metrics))
    n = len(model_names)
    width = 0.8 / n

    for i, name in enumerate(model_names):
        means = [cv_results[name][m][0] for m in metrics]
        stds = [cv_results[name][m][1] for m in metrics]
        offset = (i - (n - 1) / 2) * width
        bars = ax.bar(x + offset, means, width, yerr=stds,
                      label=name, color=colors.get(name, "#666"),
                      alpha=0.85, edgecolor="white", capsize=3)
        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
                    f"{mean:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("5-Fold Cross-Validation Results (Mean +/- Std)", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.2)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(plots_dir, "cv_results.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def generate_shap_analysis(rf_model, xgb_model, X_train, feature_names, plots_dir):
    import shap

    print("\n" + "-" * 50)
    print("  SHAP FEATURE IMPORTANCE ANALYSIS")
    print("-" * 50)

    X_train_df = pd.DataFrame(X_train, columns=feature_names)

    n_sample = min(100, len(X_train_df))
    X_sample = X_train_df.sample(n=n_sample, random_state=42)

    print("  Computing SHAP values for Random Forest...")
    rf_explainer = shap.TreeExplainer(rf_model)
    rf_shap_values_raw = rf_explainer.shap_values(X_sample)

    if isinstance(rf_shap_values_raw, list):
        rf_shap_vals = np.array(rf_shap_values_raw[1])
        print(f"    RF SHAP: list format, using class 1. Shape: {rf_shap_vals.shape}")
    else:
        rf_shap_vals = np.array(rf_shap_values_raw)
        if rf_shap_vals.ndim == 3:
            rf_shap_vals = rf_shap_vals[:, :, 1]
            print(f"    RF SHAP: 3D array, sliced class 1. Shape: {rf_shap_vals.shape}")
        else:
            print(f"    RF SHAP: 2D array. Shape: {rf_shap_vals.shape}")

    X_sample_np = np.array(X_sample)

    plt.figure(figsize=(10, 8))
    shap.summary_plot(rf_shap_vals, X_sample_np,
                      feature_names=list(feature_names),
                      plot_type="bar", max_display=15, show=False)
    plt.title("Random Forest -- SHAP Feature Importance (Top 15)",
              fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    path = os.path.join(plots_dir, "shap_rf_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved: {path}")

    plt.figure(figsize=(10, 8))
    shap.summary_plot(rf_shap_vals, X_sample_np,
                      feature_names=list(feature_names),
                      max_display=15, show=False)
    plt.title("Random Forest -- SHAP Beeswarm (Top 15)",
              fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    path = os.path.join(plots_dir, "shap_rf_beeswarm.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved: {path}")

    print("  Computing SHAP values for XGBoost...")
    xgb_explainer = shap.TreeExplainer(xgb_model)
    xgb_shap_values_raw = xgb_explainer.shap_values(X_sample)

    if isinstance(xgb_shap_values_raw, list):
        xgb_shap_vals = np.array(xgb_shap_values_raw[1])
        print(f"    XGB SHAP: list format, using class 1. Shape: {xgb_shap_vals.shape}")
    else:
        xgb_shap_vals = np.array(xgb_shap_values_raw)
        if xgb_shap_vals.ndim == 3:
            xgb_shap_vals = xgb_shap_vals[:, :, 1]
            print(f"    XGB SHAP: 3D array, sliced class 1. Shape: {xgb_shap_vals.shape}")
        else:
            print(f"    XGB SHAP: 2D array. Shape: {xgb_shap_vals.shape}")

    plt.figure(figsize=(10, 8))
    shap.summary_plot(xgb_shap_vals, X_sample_np,
                      feature_names=list(feature_names),
                      plot_type="bar", max_display=15, show=False)
    plt.title("XGBoost -- SHAP Feature Importance (Top 15)",
              fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    path = os.path.join(plots_dir, "shap_xgb_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved: {path}")

    plt.figure(figsize=(10, 8))
    shap.summary_plot(xgb_shap_vals, X_sample_np,
                      feature_names=list(feature_names),
                      max_display=15, show=False)
    plt.title("XGBoost -- SHAP Beeswarm (Top 15)",
              fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    path = os.path.join(plots_dir, "shap_xgb_beeswarm.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved: {path}")

    rf_importance = list(np.abs(rf_shap_vals).mean(axis=0).flatten())
    xgb_importance = list(np.abs(xgb_shap_vals).mean(axis=0).flatten())

    importance_df = pd.DataFrame({
        "Feature": list(feature_names),
        "RF_SHAP": rf_importance,
        "XGB_SHAP": xgb_importance,
    })
    importance_df["Combined"] = importance_df["RF_SHAP"] + importance_df["XGB_SHAP"]
    importance_df = importance_df.sort_values("Combined", ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(10, 7))
    y_pos = np.arange(len(importance_df))
    width = 0.35
    ax.barh(y_pos - width/2, importance_df["RF_SHAP"].values, width,
            label="Random Forest", color="#2196F3", alpha=0.85)
    ax.barh(y_pos + width/2, importance_df["XGB_SHAP"].values, width,
            label="XGBoost", color="#FF5722", alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(importance_df["Feature"].values, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP Value|", fontsize=12)
    ax.set_title("Top 15 Features -- SHAP Importance Comparison",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(plots_dir, "shap_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")

    return importance_df


def save_models(rf_model, xgb_model, nn_model, models_dir):
    rf_path = os.path.join(models_dir, "random_forest.pkl")
    xgb_path = os.path.join(models_dir, "xgboost.pkl")
    nn_path = os.path.join(models_dir, "neural_network.pkl")
    joblib.dump(rf_model, rf_path)
    joblib.dump(xgb_model, xgb_path)
    joblib.dump(nn_model, nn_path)
    print(f"  Saved: {rf_path}")
    print(f"  Saved: {xgb_path}")
    print(f"  Saved: {nn_path}")
