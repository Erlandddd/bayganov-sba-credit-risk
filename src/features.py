import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler
)
# Признаки, используемые для обучения
FEATURE_INPUT_COLS = [
    "Term", "NoEmp", "NewExist", "CreateJob", "RetainedJob",
    "FranchiseCode", "UrbanRural", "RevLineCr", "LowDoc",
    "NAICS", "GrAppv", "SBA_Appv"
]

# Числовые признаки
NUM_COLS = ["Term", "NoEmp", "GrAppv", "SBA_Share", "TotalJobs"]
# Категориальные признаки
CAT_COLS = ["NewExist", "UrbanRural", "RevLineCr", "LowDoc", "Industry", "IsFranchise"]

# Очистка данных
def clean(df):
    df = df.copy()
    print("\n Предочистка\n")
    print(f"Исходное количество записей: {len(df):,}")

    # Удаляем записи без целевой переменной
    before = len(df)
    df = df.dropna(subset=["MIS_Status"])
    print(f"Удалено без целевой переменной: {before - len(df):,}")

    # Удаляем дубликаты по id
    before = len(df)
    df = df.drop_duplicates(subset=["LoanNr_ChkDgt"])
    print(f"Удалено дубликатов: {before - len(df):,}")

    # Оставляем допустимые значения целевой переменной
    before = len(df)
    df = df[df["MIS_Status"].isin(["P I F", "CHGOFF"])].copy()
    print(f"Удалено недопустимых значений целевой переменной: {before - len(df):,}")

    # Кодируем целевую переменную
    df["target"] = df["MIS_Status"].map({"P I F": 0,"CHGOFF": 1})

    # Удаляем записи с некорректным сроком кредита
    before = len(df)
    term = pd.to_numeric(df["Term"], errors="coerce")
    df = df.loc[term > 0].copy()
    print(f"Удалено записей c некорректным Term: {before - len(df):,}")

    # Удаляем записи с пропусками
    before = len(df)
    df = df.dropna(subset=FEATURE_INPUT_COLS).copy()
    print(f"Удалено записей c пропусками: {before - len(df):,}")

    return df

# Преобразование исходных признаков
def clean_features(df):
    df = df.copy()

    # Денежные признаки
    money_cols = ["GrAppv", "SBA_Appv"]

    for col in money_cols:
        df[col] = pd.to_numeric(
            df[col].astype("string")
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
            .str.strip(),
            errors="coerce"
        )

    # Преобразуем категориальные признаки
    categorical_cols = ["NewExist", "UrbanRural", "RevLineCr", "LowDoc"]

    for col in categorical_cols:
        df[col] = df[col].astype("string").str.strip().str.upper()

    # NewExist: допустимы только 1 и 2
    df["NewExist"] = df["NewExist"].str.replace(r"\.0$", "", regex=True)
    df["NewExist"] = df["NewExist"].where(df["NewExist"].isin(["1", "2"]))

    # UrbanRural: допустимы только 0, 1 и 2
    df["UrbanRural"] = df["UrbanRural"].str.replace(r"\.0$", "", regex=True)
    df["UrbanRural"] = df["UrbanRural"].where(df["UrbanRural"].isin(["0", "1", "2"]))

    # RevLineCr: допустимы только N и Y
    df["RevLineCr"] = df["RevLineCr"].where(df["RevLineCr"].isin(["N", "Y"]))

    # LowDoc: допустимы только N и Y
    df["LowDoc"] = df["LowDoc"].where(df["LowDoc"].isin(["N", "Y"]))
    
    return df

# Создание новых признаков
def add_features(df):
    df = df.copy()

    # Доля участия SBA в одобренной сумме кредита
    df["SBA_Share"] = (df["SBA_Appv"] / df["GrAppv"].replace(0, np.nan))

    # Общее количество созданных и сохранённых рабочих мест
    df["TotalJobs"] = df["CreateJob"] + df["RetainedJob"]

    # Отрасль по первым двум цифрам NAICS
    naics = (pd.to_numeric(df["NAICS"], errors="coerce").astype("Int64").astype("string").str.zfill(6))
    df["Industry"] = naics.str[:2]
    df["Industry"] = df["Industry"].where(df["Industry"] != "00")

    # Наличие франшизы
    franchise_code = pd.to_numeric(df["FranchiseCode"], errors="coerce")
    df["IsFranchise"] = franchise_code.map(
        lambda x: (
            pd.NA if pd.isna(x)
            else "False" if x in (0, 1)
            else "True"
        )
    ).astype("string")
    
    df = df[NUM_COLS + CAT_COLS].copy()

    # Приводим категориальные признаки к object и заменяем pd.NA на np.nan
    for col in CAT_COLS:
        values = df[col].astype(object).to_numpy().copy()
        values[pd.isna(values)] = np.nan
        df[col] = values

    return df

# Создание полного пайплайна предобработки и обучения модели.
def make_pipeline(model):
    # Обработка числовых признаков
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    # Обработка категориальных признаков
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    # Объединение преобразований
    prep = ColumnTransformer([
        ("num", numeric, NUM_COLS),
        ("cat", categorical, CAT_COLS)
    ])

    return Pipeline([
        ("clean", FunctionTransformer(clean_features)),
        ("features", FunctionTransformer(add_features)),
        ("prep", prep),
        ("model", model)
    ])