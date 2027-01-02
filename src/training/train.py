import os
from pathlib import Path
from dotenv import load_dotenv
import lightgbm as lgb
import mlflow
import mlflow.lightgbm
from mlflow import MlflowClient
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

load_dotenv()

DATA_DIR = Path("data/processed")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "fraud-detection"
MODEL_NAME = "fraud-detector-lgbm"
THRESHOLD = 0.5


def train() :
    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    ref_df = pd.read_parquet(DATA_DIR / "reference.parquet")

    target_col = "Class"
    feature_cols = [c for c in train_df.columns if c not in (target_col, "Time")]

    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_val, y_val = ref_df[feature_cols], ref_df[target_col]

    # nb of fraud is very low, be aware
    scale_pos_weight = 1

    params = {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": round(float(scale_pos_weight), 2),
        "random_state": 42,
        "n_jobs": -1,
    }

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient()

    with mlflow.start_run(run_name="lgbm-baseline"):
        mlflow.log_params(params)

        model = lgb.LGBMClassifier(**params)
        model.fit(X_train, y_train)

        y_proba = model.predict_proba(X_val)[:, 1]
        y_pred = (y_proba >= THRESHOLD).astype(int)

        metrics = {
            "pr_auc": average_precision_score(y_val, y_proba),
            "roc_auc": roc_auc_score(y_val, y_proba),
            "precision": precision_score(y_val, y_pred, zero_division=0),
            "recall": recall_score(y_val, y_pred, zero_division=0),
            "f1": f1_score(y_val, y_pred, zero_division=0),
        }

        mlflow.log_metrics(metrics)

        model_info = mlflow.lightgbm.log_model(
            lgb_model=model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
            input_example=X_val.iloc[:5],
        )

        client.set_registered_model_alias(
            name=MODEL_NAME,
            alias="champion",
            version=model_info.registered_model_version,
        )

        print("Metrics of the reference dataset :")
        for name, val in metrics.items():
            print(f"  {name}: {val:.4f}")


if __name__ == "__main__":
    train()