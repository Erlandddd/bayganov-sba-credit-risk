import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import clean, make_pipeline

DATA_PATH = ROOT / "data" / "raw" / "SBAnational.csv"
MODELS_PATH = ROOT / "models"

def retrain():
    print("Загрузка исходных данных...")
    df = pd.read_csv(DATA_PATH, low_memory=False)

    # Исправление дат
    dates = pd.to_datetime(
        df["ApprovalDate"],
        format="%d-%b-%y",
        errors="coerce"
    )

    dates = dates.where(
        dates.dt.year <= 2014,
        dates - pd.DateOffset(years=100)
    )

    if dates.isna().any():
        raise ValueError("Обнаружены некорректные даты.")

    df["ApprovalDate"] = dates

    # Очистка данных
    df = clean(df)
    df = df.sort_values("ApprovalDate").reset_index(drop=True)

    # Хронологическое разделение 80/20
    split_position = int(len(df) * 0.8)

    train = df.iloc[:split_position].copy()
    test = df.iloc[split_position:].copy()

    X_train = train
    y_train = train["target"]

    X_test = test
    y_test = test["target"]

    print(f"Обучающая выборка: {len(train):,}")
    print(f"Тестовая выборка: {len(test):,}")

    # Создание новой модели
    estimator = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.2,
        max_depth=4,
        random_state=42
    )

    new_model = make_pipeline(estimator)
    new_model.fit(X_train, y_train)

    # Оценка новой модели
    new_probabilities = new_model.predict_proba(X_test)[:, 1]

    new_roc = roc_auc_score(y_test, new_probabilities)
    new_pr = average_precision_score(y_test, new_probabilities)

    # Оценка действующей модели на той же выборке
    old_model = joblib.load(MODELS_PATH / "model_v1.joblib")
    old_probabilities = old_model.predict_proba(X_test)[:, 1]

    old_roc = roc_auc_score(y_test, old_probabilities)
    old_pr = average_precision_score(y_test, old_probabilities)

    print("\n Сравнение моделей:")
    print(f"v1 ROC-AUC: {old_roc:.4f}")
    print(f"v2 ROC-AUC: {new_roc:.4f}")
    print(f"v1 PR-AUC: {old_pr:.4f}")
    print(f"v2 PR-AUC: {new_pr:.4f}")

    # Сохранение новой версии для дальнейшего решения
    MODELS_PATH.mkdir(parents=True, exist_ok=True)

    joblib.dump(new_model, MODELS_PATH / "model_v2.joblib")

    info = {
        "version": "v2",
        "algorithm": "GradientBoostingClassifier",
        "parameters": {
            "n_estimators": 100,
            "learning_rate": 0.2,
            "max_depth": 4,
            "random_state": 42
        },
        "train_rows": len(train),
        "test_rows": len(test),
        "roc_auc": float(new_roc),
        "pr_auc": float(new_pr),
        "baseline_v1_roc_auc": float(old_roc),
        "baseline_v1_pr_auc": float(old_pr),
        "approved_for_production": bool(new_roc >= old_roc)
    }

    with open(MODELS_PATH / "model_v2.json", "w", encoding="utf-8") as file:
        json.dump(info, file, ensure_ascii=False, indent=4)

    print("\n Модель v2 сохранена.")
    print("Допущена к замене v1:", info["approved_for_production"])


if __name__ == "__main__":
    retrain()
