import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

from src.model_registry import get_active_version

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "reports" / "monitoring.db"

st.set_page_config(
    page_title="SBA Credit Risk Monitoring",
    page_icon="📊",
    layout="wide"
)

st.title("Мониторинг модели кредитного риска SBA")
st.caption(f"Активная версия модели: {get_active_version()}")

if not DB_PATH.exists():
    st.error("База данных мониторинга не найдена.")
    st.stop()

try:
    with sqlite3.connect(DB_PATH) as conn:
        batches = pd.read_sql_query(
            "SELECT * FROM batches ORDER BY processed_at",
            conn
        )
        predictions = pd.read_sql_query(
            """
            SELECT p.loan_id, p.default_probability,
                   p.actual_target, b.filename
            FROM predictions p
            JOIN batches b ON p.batch_hash = b.batch_hash
            """,
            conn
        )
except Exception as e:
    st.error(f"Ошибка чтения базы данных: {e}")
    st.stop()

if batches.empty:
    st.warning("Пока нет обработанных порций.")
    st.stop()

latest = batches.iloc[-1]

st.subheader("Текущие показатели")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Обработано порций", len(batches))
c2.metric("Всего записей", f"{batches['rows_count'].sum():,}")
c3.metric("Фактическая доля дефолтов", f"{latest['default_rate']:.1%}")
c4.metric("Средняя вероятность дефолта", f"{latest['avg_probability']:.1%}")

st.subheader("Динамика показателей по порциям")

left, right = st.columns(2)

with left:
    st.write("Фактическая и прогнозная доля дефолтов")
    st.line_chart(
        batches.set_index("filename")[["default_rate", "avg_probability"]]
    )

with right:
    st.write("Качество модели")
    st.line_chart(
        batches.set_index("filename")[["roc_auc", "pr_auc"]]
    )

st.subheader("Время обработки порций")
st.bar_chart(
    batches.set_index("filename")[["processing_seconds"]]
)

st.subheader("Контроль порогов")

for _, row in batches.iterrows():
    warnings = []

    if pd.notna(row["roc_auc"]) and row["roc_auc"] < 0.80:
        warnings.append("ROC-AUC ниже 0.80")

    if pd.notna(row["pr_auc"]) and row["pr_auc"] < 0.30:
        warnings.append("PR-AUC ниже 0.30")

    if (
        pd.notna(row["default_rate"])
        and pd.notna(row["avg_probability"])
        and abs(row["default_rate"] - row["avg_probability"]) > 0.05
    ):
        warnings.append("Разница долей дефолтов превышает 5 п.п.")

    if warnings:
        st.warning(f"{row['filename']}: " + "; ".join(warnings))
    else:
        st.success(f"{row['filename']}: критических отклонений нет")

st.subheader("Заёмщики, требующие внимания")

threshold = st.slider(
    "Минимальная вероятность дефолта",
    0.0, 1.0, 0.5, 0.05
)

selected_batch = st.selectbox(
    "Порция данных",
    batches["filename"].tolist(),
    index=len(batches) - 1
)

attention = predictions[
    (predictions["filename"] == selected_batch)
    & (predictions["default_probability"] >= threshold)
].copy()

attention = attention.sort_values(
    "default_probability", ascending=False
).head(100)

attention["default_probability"] = attention[
    "default_probability"
].map(lambda x: f"{x:.1%}")

st.dataframe(
    attention,
    use_container_width=True,
    hide_index=True
)

st.caption(
    f"Модель: GradientBoostingClassifier, версия {get_active_version()}. "
    "Метрики качества рассчитываются при наличии фактических меток."
)
