"""
Customer Churn MLOps - hyperparameter-tuned model training
----------------------------------------------------------
Run from the project root:
    python src/train.py

Expected input files (created by src/preprocess.py):
    data/processed/pipeline/X_train.csv
    data/processed/pipeline/X_test.csv
    data/processed/pipeline/y_train.csv
    data/processed/pipeline/y_test.csv

Workflow:
1. Load the already-preprocessed train/test datasets.
2. Tune Logistic Regression, Random Forest, and XGBoost using
   RandomizedSearchCV with stratified 3-fold cross-validation.
3. Select hyperparameters using F1-score on training folds only.
4. Evaluate each tuned model once on the untouched test set.
5. Log parameters, CV scores, metrics, and model artifacts to MLflow.
6. Save the best model and comparison reports.

The test set is not used during hyperparameter tuning.
"""

import json
import warnings
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


# ---------------------------------------------------------------------
# Project paths and MLflow configuration
# ---------------------------------------------------------------------
PROJECT_PATH = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_PATH / "data" / "processed" / "pipeline"
MODEL_PATH = PROJECT_PATH / "models"
REPORT_PATH = PROJECT_PATH / "reports"
MLFLOW_DB_PATH = PROJECT_PATH / "mlflow.db"

MODEL_PATH.mkdir(parents=True, exist_ok=True)
REPORT_PATH.mkdir(parents=True, exist_ok=True)

mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB_PATH.as_posix()}")
mlflow.set_experiment("Customer_Churn_Pipeline")


# ---------------------------------------------------------------------
# Load preprocessed train/test data
# ---------------------------------------------------------------------
def load_data():
    required_files = {
        "X_train": DATA_PATH / "X_train.csv",
        "X_test": DATA_PATH / "X_test.csv",
        "y_train": DATA_PATH / "y_train.csv",
        "y_test": DATA_PATH / "y_test.csv",
    }

    missing = [str(path) for path in required_files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required preprocessed data files were not found:\n"
            + "\n".join(missing)
            + "\nRun src/preprocess.py first."
        )

    X_train = pd.read_csv(required_files["X_train"])
    X_test = pd.read_csv(required_files["X_test"])
    y_train = pd.to_numeric(
        pd.read_csv(required_files["y_train"]).squeeze("columns"),
        errors="raise",
    )
    y_test = pd.to_numeric(
        pd.read_csv(required_files["y_test"]).squeeze("columns"),
        errors="raise",
    )

    if X_train.empty or X_test.empty:
        raise ValueError("Training or testing features are empty.")
    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise ValueError("Feature and target row counts do not match.")
    if set(y_train.unique()) != set(y_test.unique()):
        warnings.warn("Train and test target classes are not identical.")

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------
def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
    }

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_test)[:, 1]
        metrics["roc_auc"] = float(roc_auc_score(y_test, probabilities))
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
        metrics["roc_auc"] = float(roc_auc_score(y_test, scores))
    else:
        metrics["roc_auc"] = float("nan")

    return metrics


# ---------------------------------------------------------------------
# Candidate estimators and hyperparameter search spaces
# ---------------------------------------------------------------------
def build_searches(y_train):
    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42,
    )

    searches = {
        "Logistic_Regression": (
            LogisticRegression(
                max_iter=3000,
                solver="lbfgs",
                class_weight="balanced",
                random_state=42,
            ),
            {
                "C": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
                "class_weight": ["balanced", None],
            },
            8,
        ),
        "Random_Forest": (
            RandomForestClassifier(
                random_state=42,
                class_weight="balanced",
                n_jobs=1,
            ),
            {
                "n_estimators": [200, 300, 400, 500],
                "max_depth": [None, 8, 12, 16, 20],
                "min_samples_split": [2, 5, 10, 15],
                "min_samples_leaf": [1, 2, 4, 6],
                "max_features": ["sqrt", "log2", 0.8],
                "class_weight": ["balanced", "balanced_subsample"],
            },
            10,
        ),
    }

    if XGBOOST_AVAILABLE:
        positives = int((y_train == 1).sum())
        negatives = int((y_train == 0).sum())
        scale_pos_weight = negatives / positives if positives else 1.0

        searches["XGBoost"] = (
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=42,
                n_jobs=1,
                scale_pos_weight=scale_pos_weight,
            ),
            {
                "n_estimators": [200, 300, 400, 500],
                "max_depth": [3, 4, 5, 6],
                "learning_rate": [0.01, 0.03, 0.05, 0.1],
                "subsample": [0.7, 0.8, 0.9, 1.0],
                "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
                "min_child_weight": [1, 3, 5, 7],
                "gamma": [0, 0.1, 0.2, 0.3],
                "reg_lambda": [1, 2, 5, 10],
                "scale_pos_weight": [
                    1.0,
                    scale_pos_weight * 0.75,
                    scale_pos_weight,
                    scale_pos_weight * 1.25,
                ],
            },
            12,
        )
    else:
        warnings.warn("xgboost is not installed; skipping XGBoost tuning.")

    return searches, cv


# ---------------------------------------------------------------------
# Main training and tuning workflow
# ---------------------------------------------------------------------
def main():
    X_train, X_test, y_train, y_test = load_data()
    searches, cv = build_searches(y_train)

    print(f"Training shape: {X_train.shape}")
    print(f"Testing shape:  {X_test.shape}")
    print("Training target distribution:")
    print(y_train.value_counts().sort_index())
    print("\nTuning metric: F1-score")
    print("Cross-validation: Stratified 3-Fold")
    print("The test set will only be used for final evaluation.")

    results = []
    fitted_models = {}

    for model_name, (estimator, param_distributions, n_iter) in searches.items():
        print(f"\n{'=' * 65}")
        print(f"Tuning {model_name} ({n_iter} randomized configurations)...")

        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring="f1",
            cv=cv,
            refit=True,
            random_state=42,
            n_jobs=-1,
            verbose=1,
            return_train_score=False,
            error_score="raise",
        )

        with mlflow.start_run(run_name=f"{model_name}_Tuned"):
            mlflow.set_tag("model_name", model_name)
            mlflow.set_tag("experiment_type", "hyperparameter_tuning")
            mlflow.log_param("training_rows", len(X_train))
            mlflow.log_param("testing_rows", len(X_test))
            mlflow.log_param("feature_count", X_train.shape[1])
            mlflow.log_param("cv_strategy", "StratifiedKFold")
            mlflow.log_param("cv_folds", 3)
            mlflow.log_param("search_iterations", n_iter)
            mlflow.log_param("selection_metric", "f1")

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                search.fit(X_train, y_train)

            best_model = search.best_estimator_
            metrics = evaluate_model(best_model, X_test, y_test)

            mlflow.log_metric("best_cv_f1_score", float(search.best_score_))
            mlflow.log_metrics(metrics)

            # Log selected hyperparameters separately for clear MLflow review.
            for param_name, param_value in search.best_params_.items():
                mlflow.log_param(f"best_{param_name}", str(param_value))

            # MLflow 3 + cloudpickle avoids the skops trusted-type issue
            # encountered with sklearn tree-based estimators.
            mlflow.sklearn.log_model(
                sk_model=best_model,
                name="model",
                serialization_format="cloudpickle",
                input_example=X_train.head(5),
            )

            fitted_models[model_name] = best_model
            results.append({
                "model_name": model_name,
                "best_cv_f1_score": float(search.best_score_),
                **metrics,
                "best_params": json.dumps(search.best_params_, default=str),
            })

            print(f"\nBest CV F1-score: {search.best_score_:.4f}")
            print("Best parameters:")
            print(search.best_params_)
            print("Test metrics:")
            print(metrics)

    # -----------------------------------------------------------------
    # Compare tuned models and save the best model
    # -----------------------------------------------------------------
    results_df = pd.DataFrame(results).sort_values(
        by="best_cv_f1_score",
        ascending=False,
    ).reset_index(drop=True)

    comparison_path = REPORT_PATH / "tuned_model_comparison.csv"
    results_df.to_csv(comparison_path, index=False)

    best_model_name = results_df.loc[0, "model_name"]
    best_model = fitted_models[best_model_name]
    best_metrics = results_df.iloc[0].to_dict()

    best_model_path = MODEL_PATH / "best_model.pkl"
    joblib.dump(best_model, best_model_path)

    best_info = {
        "best_model": best_model_name,
        "selection_metric": "best_cv_f1_score",
        "metrics": {
            key: float(value)
            for key, value in best_metrics.items()
            if key not in ("model_name", "best_params")
            and pd.notna(value)
        },
        "best_params": json.loads(best_metrics["best_params"]),
        "model_path": str(best_model_path),
    }

    with open(
        MODEL_PATH / "best_model.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(best_info, file, indent=4)

    print("\n" + "=" * 65)
    print("TUNED MODEL COMPARISON")
    print(results_df.to_string(index=False))
    print(f"\nBest model by cross-validation F1-score: {best_model_name}")
    print(f"Comparison report: {comparison_path}")
    print(f"Best model saved: {best_model_path}")
    print(f"MLflow database: {MLFLOW_DB_PATH}")
    print("\nHyperparameter tuning completed successfully!")


if __name__ == "__main__":
    main()
