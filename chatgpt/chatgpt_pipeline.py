"""
ChatGPT-Assisted Pipeline for Diabetes Risk Prediction
Dataset: MLNN_assignment_data_2026A.xlsx
Models: Random Forest & XGBoost across 80/20 and 70/30 stratified splits
"""

import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "MLNN_assignment_data_2026A.xlsx"
OUTPUT_DIR = BASE_DIR / "outputs" / "chatgpt"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)


def load_raw_dataset(filepath: Path) -> pd.DataFrame:
    """Load Excel dataset robustly, locating the true header row automatically."""
    raw = pd.read_excel(filepath, header=None)
    header_idx = None
    for idx, row in raw.iterrows():
        row_str = " ".join(row.dropna().astype(str)).lower()
        if "pregnancies" in row_str and "bmi" in row_str:
            header_idx = idx
            break
    if header_idx is None:
        raise ValueError("Could not locate dataset header row.")

    df = raw.iloc[header_idx + 1 :].copy()
    df.columns = [str(c).strip() for c in raw.iloc[header_idx]]
    df = df.dropna(how="all").reset_index(drop=True)
    return df


def parse_numeric_entry(val) -> float:
    """Clean units, quotes, European commas, and text markers into valid floats."""
    if pd.isna(val):
        return np.nan
    text = str(val).strip().strip('"').strip("'").strip()
    lower = text.lower()

    if lower in {"", "?", "missing", "null", "n/a", "na", "none", "nan"}:
        return np.nan
    if lower == "zero":
        return 0.0

    # Remove measurement units (e.g., mg/dL, mmHg, kg/m2)
    text = re.sub(r"(mg/dl|mmhg|kg/m2)", "", text, flags=re.IGNORECASE).strip()
    # Convert European decimal comma to dot
    text = text.replace(",", ".")
    # Strip any remaining stray quotes or whitespace
    text = re.sub(r"[^\d.\-]", "", text)

    try:
        return float(text)
    except ValueError:
        return np.nan


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names, parse malformed entries, and flag invalid values."""
    rename_map = {
        "Pregnancies": "Pregnancies",
        "glucose_level (mg/dL)": "Glucose",
        "Blood Pressure": "BloodPressure",
        "SKIN_THICKNESS": "SkinThickness",
        "Insulin (mu U/ml)": "Insulin",
        "BMI": "BMI",
        "Diabetes_Pedigree_Func": "DiabetesPedigreeFunction",
        "Age": "Age",
        "Outcome / Target": "Outcome",
    }
    df = df.rename(columns=rename_map)

    feature_cols = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
    ]
    for col in feature_cols:
        df[col] = df[col].apply(parse_numeric_entry)

    # Standardize binary target labels
    target_map = {
        "1": 1, "1.0": 1, "positive": 1, "pos": 1, "yes": 1, "true": 1,
        "0": 0, "0.0": 0, "negative": 0, "neg": 0, "no": 0, "false": 0,
    }
    df["Outcome"] = (
        df["Outcome"].astype(str).str.strip().str.lower().map(target_map)
    )
    df = df.dropna(subset=["Outcome"]).copy()
    df["Outcome"] = df["Outcome"].astype(int)

    # Remove exact duplicate records introduced in data collection
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[ChatGPT] Rows loaded: {n_before} | After deduplication: {len(df)}")

    # Replace sentinel/physiologically impossible values with NaN for imputation
    df.loc[df["BloodPressure"] < 0, "BloodPressure"] = np.nan
    df.loc[(df["Age"] <= 0) | (df["Age"] > 120), "Age"] = np.nan
    df.loc[df["SkinThickness"] > 90, "SkinThickness"] = np.nan

    zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_as_missing:
        df.loc[df[col] == 0, col] = np.nan

    return df


def perform_eda(df: pd.DataFrame) -> None:
    """Generate and save four well-formatted EDA visualizations."""
    # 1. Class Imbalance Plot
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    counts = df["Outcome"].value_counts().sort_index()
    bars = ax.bar(
        ["Non-Diabetic (0)", "Diabetic (1)"],
        counts.values,
        color=["#4C72B0", "#DD8452"],
        edgecolor="black",
    )
    for bar in bars:
        h = bar.get_height()
        pct = 100 * h / len(df)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 6,
            f"{int(h)} ({pct:.1f}%)",
            ha="center",
            fontweight="bold",
        )
    ax.set_title("Target Class Distribution (Class Imbalance Check)", fontweight="bold")
    ax.set_ylabel("Number of Patients")
    ax.set_ylim(0, max(counts.values) * 1.15)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_1_class_imbalance.png", dpi=300)
    plt.close()

    # 2. Feature Distributions by Target Outcome
    features = [c for c in df.columns if c != "Outcome"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    for i, col in enumerate(features):
        sns.histplot(
            data=df, x=col, hue="Outcome", kde=True, element="step",
            ax=axes[i], palette={0: "#4C72B0", 1: "#DD8452"}, common_norm=False
        )
        axes[i].set_title(f"Distribution of {col}", fontweight="bold", fontsize=11)
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Count")
    fig.suptitle("Input Feature Distributions Stratified by Diabetes Outcome", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(OUTPUT_DIR / "eda_2_feature_distributions.png", dpi=300)
    plt.close()

    # 3. Correlation Matrix Heatmap
    fig, ax = plt.subplots(figsize=(9, 7))
    corr = df.corr(numeric_only=True)
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
        square=True, linewidths=0.5, ax=ax
    )
    ax.set_title("Pearson Correlation Matrix of Cleaned Features", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_3_correlation_matrix.png", dpi=300)
    plt.close()

    # 4. Missingness Summary After Cleaning
    missing_pct = (df.isna().mean() * 100).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    missing_pct.plot(kind="barh", color="#55A868", edgecolor="black", ax=ax)
    ax.set_title("Percentage of True Missing Values Requiring Imputation", fontweight="bold")
    ax.set_xlabel("Missing Values (%)")
    for idx, val in enumerate(missing_pct.values):
        ax.text(val + 0.5, idx, f"{val:.1f}%", va="center")
    ax.set_xlim(0, max(missing_pct.values) * 1.18)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_4_missing_values.png", dpi=300)
    plt.close()


def evaluate_predictions(y_true, y_pred, y_prob) -> dict:
    """Compute comprehensive binary classification metrics."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "PR-AUC": average_precision_score(y_true, y_prob),
    }


def plot_convergence_curves(X_train, y_train, X_test, y_test, rf_params, xgb_params, split_tag: str) -> None:
    """Plot validation/train performance as a function of trees/epochs."""
    imputer = SimpleImputer(strategy="median")
    X_tr_imp = imputer.fit_transform(X_train)
    X_te_imp = imputer.transform(X_test)

    # Random Forest: Log-loss and Recall across n_estimators
    n_trees_list = [10, 25, 50, 100, 150, 200, 250, 300]
    rf_tr_loss, rf_te_loss = [], []
    rf_clean_params = {k.replace("clf__", ""): v for k, v in rf_params.items() if k != "clf__n_estimators"}
    for n in n_trees_list:
        rf_temp = RandomForestClassifier(n_estimators=n, random_state=RANDOM_STATE, **rf_clean_params)
        rf_temp.fit(X_tr_imp, y_train)
        rf_tr_loss.append(log_loss(y_train, rf_temp.predict_proba(X_tr_imp)))
        rf_te_loss.append(log_loss(y_test, rf_temp.predict_proba(X_te_imp)))

    # XGBoost: Log-loss across boosting epochs
    xgb_clean_params = {k.replace("clf__", ""): v for k, v in xgb_params.items()}
    xgb_temp = XGBClassifier(
        **xgb_clean_params,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
    )
    xgb_temp.fit(
        X_tr_imp, y_train,
        eval_set=[(X_tr_imp, y_train), (X_te_imp, y_test)],
        verbose=False,
    )
    evals = xgb_temp.evals_result()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(n_trees_list, rf_tr_loss, marker="o", label="Train Log-Loss")
    axes[0].plot(n_trees_list, rf_te_loss, marker="s", label="Test Log-Loss")
    axes[0].set_title(f"Random Forest Loss vs. Number of Trees ({split_tag})", fontweight="bold")
    axes[0].set_xlabel("Number of Estimators (Trees)")
    axes[0].set_ylabel("Log-Loss")
    axes[0].legend()

    epochs = range(1, len(evals["validation_0"]["logloss"]) + 1)
    axes[1].plot(epochs, evals["validation_0"]["logloss"], label="Train Log-Loss")
    axes[1].plot(epochs, evals["validation_1"]["logloss"], label="Test Log-Loss")
    axes[1].set_title(f"XGBoost Log-Loss vs. Boosting Epoch ({split_tag})", fontweight="bold")
    axes[1].set_xlabel("Boosting Epoch (Iteration)")
    axes[1].set_ylabel("Log-Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"convergence_{split_tag}.png", dpi=300)
    plt.close()


def run_experiments(df: pd.DataFrame) -> pd.DataFrame:
    """Train, tune, and evaluate RF and XGBoost on 80/20 and 70/30 splits."""
    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]

    splits = {"80_20": 0.20, "70_30": 0.30}
    results = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for split_tag, test_size in splits.items():
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
        )

        # 1. Random Forest Pipeline & Hyperparameter Tuning
        rf_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(random_state=RANDOM_STATE)),
        ])
        rf_param_dist = {
            "clf__n_estimators": [100, 200, 300],
            "clf__max_depth": [4, 6, 8, 10, None],
            "clf__min_samples_split": [2, 5, 10],
            "clf__min_samples_leaf": [1, 2, 4],
            "clf__class_weight": [None, "balanced"],
        }
        rf_search = RandomizedSearchCV(
            rf_pipe, rf_param_dist, n_iter=20, scoring="f1",
            cv=cv, random_state=RANDOM_STATE, n_jobs=-1
        )
        rf_search.fit(X_train, y_train)
        best_rf = rf_search.best_estimator_

        # 2. XGBoost Pipeline & Hyperparameter Tuning
        xgb_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE)),
        ])
        xgb_param_dist = {
            "clf__n_estimators": [100, 150, 250],
            "clf__max_depth": [3, 4, 5, 6],
            "clf__learning_rate": [0.03, 0.05, 0.1],
            "clf__subsample": [0.8, 1.0],
            "clf__colsample_bytree": [0.8, 1.0],
            "clf__reg_lambda": [1.0, 2.0, 5.0],
        }
        xgb_search = RandomizedSearchCV(
            xgb_pipe, xgb_param_dist, n_iter=20, scoring="f1",
            cv=cv, random_state=RANDOM_STATE, n_jobs=-1
        )
        xgb_search.fit(X_train, y_train)
        best_xgb = xgb_search.best_estimator_

        # Evaluate both models
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for idx, (name, model, search_obj) in enumerate([
            ("Random Forest", best_rf, rf_search),
            ("XGBoost", best_xgb, xgb_search),
        ]):
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
            metrics = evaluate_predictions(y_test, y_pred, y_prob)
            metrics["Split"] = split_tag
            metrics["Model"] = name
            metrics["Best_Params"] = str(search_obj.best_params_)
            results.append(metrics)

            cm = confusion_matrix(y_test, y_pred)
            disp = ConfusionMatrixDisplay(cm, display_labels=["Negative (0)", "Positive (1)"])
            disp.plot(ax=axes[idx], cmap="Blues", colorbar=False)
            axes[idx].set_title(f"{name} Confusion Matrix ({split_tag})", fontweight="bold")
            axes[idx].grid(False)

            print(f"\n--- [ChatGPT | {split_tag}] {name} ---")
            print(f"Best Params: {search_obj.best_params_}")
            print(classification_report(y_test, y_pred, digits=4))

        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"confusion_matrices_{split_tag}.png", dpi=300)
        plt.close()

        plot_convergence_curves(
            X_train, y_train, X_test, y_test,
            rf_search.best_params_, xgb_search.best_params_, split_tag
        )

        # Feature Importance comparison for 80_20 split
        if split_tag == "80_20":
            rf_imp = pd.Series(best_rf.named_steps["clf"].feature_importances_, index=X.columns)
            xgb_imp = pd.Series(best_xgb.named_steps["clf"].feature_importances_, index=X.columns)
            imp_df = pd.DataFrame({"Random Forest": rf_imp, "XGBoost": xgb_imp}).sort_values("XGBoost")
            ax = imp_df.plot(kind="barh", figsize=(9, 5), color=["#4C72B0", "#DD8452"], edgecolor="black")
            ax.set_title("Feature Importance Comparison (ChatGPT Pipeline, 80/20 Split)", fontweight="bold")
            ax.set_xlabel("Relative Importance Score")
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "feature_importance_80_20.png", dpi=300)
            plt.close()

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_DIR / "chatgpt_metrics_summary.csv", index=False)
    print("\n[ChatGPT] Summary Results:\n", results_df.drop(columns=["Best_Params"]).to_string(index=False))
    return results_df


if __name__ == "__main__":
    raw_df = load_raw_dataset(DATA_PATH)
    cleaned_df = clean_dataset(raw_df)
    perform_eda(cleaned_df)
    run_experiments(cleaned_df)