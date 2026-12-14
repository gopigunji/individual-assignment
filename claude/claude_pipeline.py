"""
Claude-Assisted Modular Pipeline for Diabetes Risk Prediction
Dataset: MLNN_assignment_data_2026A.xlsx
Architecture: Multivariate MICE Imputation (IterativeImputer), Class-Weighted Tuning, 
Early-Stopping Convergence Analysis, and Error Profiling
"""

import re
import warnings
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "MLNN_assignment_data_2026A.xlsx"
OUT_DIR = BASE_DIR / "outputs" / "claude"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="ticks", context="notebook", font_scale=1.05)


def load_excel_safely(path: Path) -> pd.DataFrame:
    """Detect header row dynamically and return raw DataFrame."""
    sheet = pd.read_excel(path, header=None)
    header_row = next(
        idx for idx, row in sheet.iterrows()
        if row.astype(str).str.contains("Glucose", case=False, na=False).any()
    )
    frame = sheet.iloc[header_row + 1 :].copy()
    frame.columns = [str(col).strip() for col in sheet.iloc[header_row]]
    return frame.dropna(how="all").reset_index(drop=True)


def sanitize_numeric(value) -> float:
    """Convert unit-suffixed, quoted, comma-decimal, and verbal zero entries to float."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip().strip('"').strip("'").strip()
    if s.lower() in {"", "?", "missing", "null", "n/a", "na", "none", "nan"}:
        return np.nan
    if s.lower() == "zero":
        return 0.0
    s = re.sub(r"\s*(mg/dl|mmhg|kg/m2)\s*", "", s, flags=re.IGNORECASE)
    s = s.replace(",", ".")
    s = re.sub(r"[^0-9.\-]", "", s)
    try:
        return float(s)
    except ValueError:
        return np.nan


def preprocess_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Standardize schema, clean numerical/target encodings, and enforce clinical bounds."""
    col_mapping = {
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
    df = raw_df.rename(columns=col_mapping).copy()

    numeric_cols = [c for c in df.columns if c != "Outcome"]
    for col in numeric_cols:
        df[col] = df[col].apply(sanitize_numeric)

    label_dict = {
        "1": 1, "1.0": 1, "positive": 1, "pos": 1, "yes": 1, "true": 1,
        "0": 0, "0.0": 0, "negative": 0, "neg": 0, "no": 0, "false": 0,
    }
    df["Outcome"] = df["Outcome"].astype(str).str.strip().str.lower().map(label_dict)
    df = df.dropna(subset=["Outcome"]).copy()
    df["Outcome"] = df["Outcome"].astype(int)

    # Deduplicate exact repeats to prevent train-test data leakage
    raw_len = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[Claude] Records: {raw_len} -> Deduplicated: {len(df)} (Removed {raw_len - len(df)} duplicates)")

    # Apply physiological plausibility constraints
    clinical_bounds: Dict[str, Tuple[float, float]] = {
        "Pregnancies": (0, 20),
        "Glucose": (1, 400),
        "BloodPressure": (20, 200),
        "SkinThickness": (1, 90),
        "Insulin": (1, 900),
        "BMI": (10, 80),
        "DiabetesPedigreeFunction": (0.01, 3.0),
        "Age": (18, 110),
    }
    for col, (low, high) in clinical_bounds.items():
        invalid_mask = (df[col] < low) | (df[col] > high)
        df.loc[invalid_mask, col] = np.nan

    return df


def generate_eda_suite(df: pd.DataFrame) -> None:
    """Create 3 high-resolution EDA plots with clinical annotations."""
    # Plot 1: Class Imbalance
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    vc = df["Outcome"].value_counts().sort_index()
    sns.barplot(x=["Negative (0)", "Positive (1)"], y=vc.values, palette=["#2E86AB", "#F24236"], ax=ax)
    for idx, count in enumerate(vc.values):
        ax.text(idx, count + 6, f"{count} ({100 * count / len(df):.1f}%)", ha="center", fontweight="bold")
    ax.set_title("Diabetes Target Class Balance (Deduplicated Dataset)", fontweight="bold")
    ax.set_ylabel("Patient Count")
    ax.set_ylim(0, vc.max() * 1.15)
    sns.despine()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "eda_1_class_balance.png", dpi=300)
    plt.close()

    # Plot 2: Boxplots / Violin Comparisons of Key Clinical Markers
    features = [c for c in df.columns if c != "Outcome"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, col in zip(axes.flatten(), features):
        sns.boxplot(data=df, x="Outcome", y=col, palette=["#2E86AB", "#F24236"], ax=ax)
        ax.set_xticklabels(["Neg (0)", "Pos (1)"])
        ax.set_title(col, fontweight="bold")
        ax.set_xlabel("")
    fig.suptitle("Clinical Feature Distributions by Diabetes Diagnosis", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(OUT_DIR / "eda_2_feature_boxplots.png", dpi=300)
    plt.close()

    # Plot 3: Spearman Correlation Heatmap (robust to skewness)
    fig, ax = plt.subplots(figsize=(9, 7))
    corr_mat = df.corr(method="spearman")
    mask = np.triu(np.ones_like(corr_mat, dtype=bool))
    sns.heatmap(
        corr_mat, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        center=0, linewidths=0.6, ax=ax
    )
    ax.set_title("Spearman Rank Correlation Matrix", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "eda_3_spearman_correlation.png", dpi=300)
    plt.close()


def compute_metrics(y_true, y_pred, y_prob) -> Dict[str, float]:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "PR-AUC": average_precision_score(y_true, y_prob),
    }


def plot_epoch_and_tree_curves(X_tr, y_tr, X_te, y_te, rf_best_params, xgb_best_params, tag: str) -> None:
    """Plot OOB/Validation AUC for Random Forest vs. Boosting Epoch AUC/LogLoss for XGBoost."""
    imputer = IterativeImputer(random_state=SEED, max_iter=15)
    X_tr_imp = imputer.fit_transform(X_tr)
    X_te_imp = imputer.transform(X_te)

    # Random Forest: ROC-AUC vs n_estimators (using OOB and Test set)
    tree_grid = [10, 25, 50, 75, 100, 150, 200, 250, 300]
    rf_oob_acc, rf_test_auc = [], []
    rf_clean = {k.replace("clf__", ""): v for k, v in rf_best_params.items() if k != "clf__n_estimators"}
    for n_t in tree_grid:
        clf = RandomForestClassifier(
            n_estimators=n_t, oob_score=True, random_state=SEED, **rf_clean
        )
        clf.fit(X_tr_imp, y_tr)
        rf_oob_acc.append(clf.oob_score_)
        rf_test_auc.append(roc_auc_score(y_te, clf.predict_proba(X_te_imp)[:, 1]))

    # XGBoost: Train & Validation Log-Loss and AUC across Epochs
    xgb_clean = {k.replace("clf__", ""): v for k, v in xgb_best_params.items()}
    xgb_eval = XGBClassifier(**xgb_clean, eval_metric=["logloss", "auc"], random_state=SEED)
    xgb_eval.fit(
        X_tr_imp, y_tr,
        eval_set=[(X_tr_imp, y_tr), (X_te_imp, y_te)],
        verbose=False,
    )
    history = xgb_eval.evals_result()
    epochs = range(1, len(history["validation_0"]["logloss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(tree_grid, rf_oob_acc, marker="o", label="Train OOB Accuracy")
    axes[0].plot(tree_grid, rf_test_auc, marker="s", label="Test ROC-AUC")
    axes[0].set_title(f"Random Forest Convergence vs. Trees ({tag})", fontweight="bold")
    axes[0].set_xlabel("Number of Trees (n_estimators)")
    axes[0].set_ylabel("Score")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["validation_0"]["logloss"], label="Train Log-Loss")
    axes[1].plot(epochs, history["validation_1"]["logloss"], label="Validation Log-Loss")
    axes[1].set_title(f"XGBoost Loss Convergence vs. Epoch ({tag})", fontweight="bold")
    axes[1].set_xlabel("Boosting Epoch")
    axes[1].set_ylabel("Binary Log-Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / f"metric_vs_epoch_{tag}.png", dpi=300)
    plt.close()


def analyze_feature_errors(model, X_test: pd.DataFrame, y_test: pd.Series, model_name: str) -> None:
    """Compare feature profiles across TP, TN, FP, and FN predictions."""
    y_pred = model.predict(X_test)
    audit = X_test.copy()
    audit["Actual"] = y_test.values
    audit["Predicted"] = y_pred
    audit["Error_Type"] = np.select(
        [
            (audit["Actual"] == 1) & (audit["Predicted"] == 1),
            (audit["Actual"] == 0) & (audit["Predicted"] == 0),
            (audit["Actual"] == 0) & (audit["Predicted"] == 1),
            (audit["Actual"] == 1) & (audit["Predicted"] == 0),
        ],
        ["TP", "TN", "FP", "FN"],
        default="Other",
    )
    summary = audit.groupby("Error_Type")[["Glucose", "BMI", "Age", "Insulin"]].median().round(2)
    print(f"\n[Claude] Feature Median Profile by Prediction Outcome ({model_name}, 80/20 Split):\n{summary}")


def execute_benchmarks(df: pd.DataFrame) -> pd.DataFrame:
    """Run GridSearchCV on RF & XGBoost across 80/20 and 70/30 stratified splits."""
    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = {"80_20": 0.20, "70_30": 0.30}
    records = []

    for tag, test_frac in splits.items():
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_frac, stratify=y, random_state=SEED
        )
        pos_ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

        # Random Forest GridSearch
        rf_pipe = Pipeline([
            ("imputer", IterativeImputer(random_state=SEED, max_iter=15)),
            ("clf", RandomForestClassifier(random_state=SEED)),
        ])
        rf_grid = {
            "clf__n_estimators": [150, 250],
            "clf__max_depth": [5, 8, None],
            "clf__min_samples_leaf": [2, 4],
            "clf__class_weight": ["balanced", "balanced_subsample"],
        }
        rf_gs = GridSearchCV(rf_pipe, rf_grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        rf_gs.fit(X_train, y_train)

        # XGBoost GridSearch
        xgb_pipe = Pipeline([
            ("imputer", IterativeImputer(random_state=SEED, max_iter=15)),
            ("clf", XGBClassifier(eval_metric="logloss", random_state=SEED)),
        ])
        xgb_grid = {
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [3, 4],
            "clf__learning_rate": [0.03, 0.07],
            "clf__subsample": [0.85],
            "clf__colsample_bytree": [0.85],
            "clf__scale_pos_weight": [1.0, round(pos_ratio, 2)],
        }
        xgb_gs = GridSearchCV(xgb_pipe, xgb_grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        xgb_gs.fit(X_train, y_train)

        fig_cm, axes_cm = plt.subplots(1, 2, figsize=(11, 4.5))
        fig_roc, ax_roc = plt.subplots(figsize=(6.5, 5))

        for i, (m_name, gs) in enumerate([("Random Forest", rf_gs), ("XGBoost", xgb_gs)]):
            best_mod = gs.best_estimator_
            preds = best_mod.predict(X_test)
            probs = best_mod.predict_proba(X_test)[:, 1]
            m_dict = compute_metrics(y_test, preds, probs)
            m_dict.update({"Split": tag, "Model": m_name, "Best_Params": str(gs.best_params_)})
            records.append(m_dict)

            ConfusionMatrixDisplay(
                confusion_matrix(y_test, preds), display_labels=["Neg (0)", "Pos (1)"]
            ).plot(ax=axes_cm[i], cmap="Purples", colorbar=False)
            axes_cm[i].set_title(f"{m_name} ({tag})", fontweight="bold")

            fpr, tpr, _ = roc_curve(y_test, probs)
            ax_roc.plot(fpr, tpr, linewidth=2, label=f"{m_name} (AUC = {m_dict['ROC-AUC']:.3f})")

            print(f"\n[Claude | {tag}] {m_name} Best Params: {gs.best_params_}")

        fig_cm.suptitle(f"Confusion Matrices — Claude Pipeline ({tag})", fontweight="bold")
        fig_cm.tight_layout()
        fig_cm.savefig(OUT_DIR / f"confusion_matrices_{tag}.png", dpi=300)
        plt.close(fig_cm)

        ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.6)
        ax_roc.set_title(f"ROC Curve Comparison ({tag})", fontweight="bold")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate (Recall)")
        ax_roc.legend()
        fig_roc.tight_layout()
        fig_roc.savefig(OUT_DIR / f"roc_curves_{tag}.png", dpi=300)
        plt.close(fig_roc)

        plot_epoch_and_tree_curves(X_train, y_train, X_test, y_test, rf_gs.best_params_, xgb_gs.best_params_, tag)

        if tag == "80_20":
            analyze_feature_errors(rf_gs.best_estimator_, X_test, y_test, "Random Forest")
            analyze_feature_errors(xgb_gs.best_estimator_, X_test, y_test, "XGBoost")

    summary_df = pd.DataFrame(records)
    summary_df.to_csv(OUT_DIR / "claude_metrics_summary.csv", index=False)
    print("\n[Claude] Summary Results:\n", summary_df.drop(columns=["Best_Params"]).to_string(index=False))
    return summary_df


if __name__ == "__main__":
    raw_table = load_excel_safely(DATA_FILE)
    clean_table = preprocess_dataframe(raw_table)
    generate_eda_suite(clean_table)
    execute_benchmarks(clean_table)