
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

# Корень проекта
ROOT = Path(__file__).resolve().parent.parent

DB_PATH = ROOT / "reports" / "monitoring.db"

sys.path.insert(0, str(ROOT))

from src.quality import check_quality
from src.features import clean
from src.model_registry import load_active_model


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS batches (
                batch_hash TEXT PRIMARY KEY,
                filename TEXT,
                processed_at TEXT,
                rows_count INTEGER,
                default_rate REAL,
                avg_probability REAL,
                roc_auc REAL,
                pr_auc REAL,
                processing_seconds REAL,
                quality_report TEXT
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                batch_hash TEXT,
                loan_id TEXT,
                default_probability REAL,
                actual_target INTEGER,
                PRIMARY KEY (batch_hash, loan_id)
            )
        """)


def process_batch(file_path):
    file_path = Path(file_path)

    if not file_path.is_absolute():
        file_path = ROOT / file_path

    if not file_path.exists():
        raise FileNotFoundError(f"Файл не найден: {file_path}")

    start = time.time()

    # Уникальный идентификатор содержимого файла
    batch_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()

    init_db()

    with sqlite3.connect(DB_PATH) as conn:
        existing = conn.execute(
            "SELECT filename FROM batches WHERE batch_hash = ?",
            (batch_hash,)
        ).fetchone()

        if existing:
            print("Эта порция уже обработана. Повторная обработка пропущена.")
            return

    # Чтение данных
    df = pd.read_csv(file_path, low_memory=False)
    print(f"Загружено записей: {len(df):,}")

    # Проверка исходных данных
    quality_before = check_quality(df)

    print("\n Качество исходной порции:")
    print(json.dumps(quality_before, ensure_ascii=False, indent=2))

    # Очистка данных
    df = clean(df)

    print(f"\n Количество записей после очистки: {len(df):,}")

    # Проверка очищенных данных
    quality_after = check_quality(df)

    print("\n Качество после очистки:")
    print(json.dumps(quality_after, ensure_ascii=False, indent=2))

    if not quality_after["ok"]:
        raise ValueError("Обработка остановлена: после очистки остались блокирующие нарушения.")

    # Проверка наличия признаков, необходимых пайплайну
    model_columns = [
        "Term", "NoEmp", "NewExist", "CreateJob", "RetainedJob",
        "FranchiseCode", "UrbanRural", "RevLineCr", "LowDoc",
        "NAICS", "GrAppv", "SBA_Appv"
    ]

    missing = set(model_columns) - set(df.columns)
    if missing:
        raise ValueError(f"Отсутствуют признаки модели: {missing}")

    # Загрузка готового пайплайна
    model = load_active_model()

    # Расчёт вероятностей дефолта
    probabilities = model.predict_proba(df)[:, 1]

    # Фактическая целевая переменная
    actual = df["MIS_Status"].map({
        "P I F": 0,
        "CHGOFF": 1
    })

    valid = actual.notna()

    default_rate = (
        float(actual[valid].mean()) if valid.any() else None
    )

    avg_probability = float(probabilities.mean())

    # Метрики качества модели, если доступны обе категории
    roc_auc = None
    pr_auc = None

    if actual[valid].nunique() == 2:
        roc_auc = float(
            roc_auc_score(actual[valid], probabilities[valid])
        )
        pr_auc = float(
            average_precision_score(actual[valid], probabilities[valid])
        )

    elapsed = time.time() - start

    # Сохранение результатов
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO batches VALUES (?, ?, datetime('now'),
                ?, ?, ?, ?, ?, ?, ?)
        """, (
            batch_hash,
            file_path.name,
            len(df),
            default_rate,
            avg_probability,
            roc_auc,
            pr_auc,
            elapsed,
            json.dumps({
                "before_cleaning": quality_before,
                "after_cleaning": quality_after
            }, ensure_ascii=False)
        ))

        records = [
            (
                batch_hash,
                str(loan_id),
                float(probability),
                int(target) if pd.notna(target) else None
            )
            for loan_id, probability, target
            in zip(df["LoanNr_ChkDgt"], probabilities, actual)
        ]

        conn.executemany("""
            INSERT INTO predictions VALUES (?, ?, ?, ?)
        """, records)
    # Контроль порогов качества модели
    alerts = []

    if roc_auc is not None and roc_auc < 0.80:
        alerts.append("ROC-AUC ниже 0.80")

    if pr_auc is not None and pr_auc < 0.30:
        alerts.append("PR-AUC ниже 0.30")

    if (
        default_rate is not None
        and avg_probability is not None
        and abs(default_rate - avg_probability) > 0.05
    ):
        alerts.append(
            "Разница фактической и прогнозной доли дефолтов превышает 5 п.п."
        )

    if alerts:
        print("\n ВНИМАНИЕ: обнаружены отклонения:")
        for alert in alerts:
            print("-", alert)
    else:
        print("\n Критических отклонений по метрикам не обнаружено.")

    print("\n Порция успешно обработана.")
    print(f"Количество записей: {len(df):,}")
    print(f"Средняя вероятность дефолта: {avg_probability:.4f}")
    print(f"Фактическая доля дефолтов: {default_rate}")
    print(f"ROC-AUC: {roc_auc}")
    print(f"PR-AUC: {pr_auc}")
    print(f"Время обработки: {elapsed:.2f} сек.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("!")
        sys.exit(1)

    process_batch(sys.argv[1])
