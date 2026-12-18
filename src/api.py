import sqlite3
import sys
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import clean_features, add_features
from src.model_registry import load_active_model, get_active_version

DB_PATH = ROOT / "reports" / "monitoring.db"

app = FastAPI(
    title="SBA Credit Risk API",
    description="API для оценки риска дефолта по кредитам малого бизнеса",
    version="1.0.0"
)

model = load_active_model()


class LoanData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Term: int = Field(gt=0, description="Срок кредита в месяцах")
    NoEmp: int = Field(ge=0, description="Количество сотрудников")
    NewExist: int = Field(ge=1, le=2, description="1 — новый, 2 — действующий бизнес")
    CreateJob: int = Field(ge=0, description="Количество создаваемых рабочих мест")
    RetainedJob: int = Field(ge=0, description="Количество сохраняемых рабочих мест")
    FranchiseCode: int = Field(ge=0, description="Код франшизы")
    UrbanRural: int = Field(ge=0, le=2, description="Тип территории: 0, 1 или 2")
    RevLineCr: str = Field(pattern="^(N|Y)$", description="Возобновляемая кредитная линия")
    LowDoc: str = Field(pattern="^(N|Y)$", description="Программа LowDoc")
    NAICS: int = Field(ge=0, description="Код отрасли")
    GrAppv: float = Field(gt=0, description="Одобренная сумма кредита")
    SBA_Appv: float = Field(gt=0, description="Сумма гарантии SBA")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": f"model_{get_active_version()}.joblib"
    }


@app.post("/predict")
def predict(data: LoanData):
    try:
        df = pd.DataFrame([data.model_dump()])
        probability = float(model.predict_proba(df)[0, 1])

        return {
            "default_probability": round(probability, 6),
            "risk_level": (
                "high" if probability >= 0.5
                else "low"
            )
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/metrics")
def metrics():
    if not DB_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Monitoring database not found"
        )

    with sqlite3.connect(DB_PATH) as conn:
        batches = pd.read_sql_query(
            "SELECT * FROM batches ORDER BY processed_at",
            conn
        )

    if batches.empty:
        raise HTTPException(
            status_code=404,
            detail="No processed batches"
        )

    latest = batches.iloc[-1]

    return {
        "processed_batches": int(len(batches)),
        "total_records": int(batches["rows_count"].sum()),
        "latest_batch": latest["filename"],
        "default_rate": float(latest["default_rate"]),
        "avg_probability": float(latest["avg_probability"]),
        "roc_auc": (
            None if pd.isna(latest["roc_auc"])
            else float(latest["roc_auc"])
        ),
        "pr_auc": (
            None if pd.isna(latest["pr_auc"])
            else float(latest["pr_auc"])
        )
    }
