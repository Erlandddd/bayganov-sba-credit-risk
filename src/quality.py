import pandas as pd

REQUIRED_COLUMNS = [
    "LoanNr_ChkDgt", "Term", "NoEmp", "CreateJob",
    "RetainedJob", "NewExist", "UrbanRural",
    "RevLineCr", "LowDoc", "GrAppv", "SBA_Appv",
    "MIS_Status"
]


def check_quality(df: pd.DataFrame) -> dict:
    checks = {
        "Q1 все обязательные поля присутствуют":
            (int(len(set(REQUIRED_COLUMNS) - set(df.columns))), True),

        "Q2 LoanNr_ChkDgt не пуст и уникален":
            (int(df["LoanNr_ChkDgt"].isna().sum()
                 + df["LoanNr_ChkDgt"].duplicated().sum()), True),

        "Q3 Term является положительным числовым значением":
            (int((pd.to_numeric(df["Term"], errors="coerce").isna()
                  | (pd.to_numeric(df["Term"], errors="coerce") <= 0)).sum()), True),

        "Q4 числовые признаки не содержат отрицательных значений":
            (int(sum(
                (pd.to_numeric(df[col], errors="coerce") < 0).sum()
                for col in ["NoEmp", "CreateJob", "RetainedJob",
                            "GrAppv", "SBA_Appv"]
            )), True),

        "Q5 NewExist принимает значения 1 или 2":
            (int((df["NewExist"].notna()
                  & ~df["NewExist"].isin([1, 2])).sum()), False),

        "Q6 UrbanRural принимает значения 0, 1 или 2":
            (int((df["UrbanRural"].notna()
                  & ~df["UrbanRural"].isin([0, 1, 2])).sum()), False),

        "Q7 RevLineCr и LowDoc принимают значения Y или N":
            (int(sum(
                (df[col].notna()
                 & ~df[col].astype("string").str.strip().str.upper()
                 .isin(["Y", "N"])).sum()
                for col in ["RevLineCr", "LowDoc"]
            )), False),

        "Q8 доля пропусков MIS_Status не более 5%":
            (int(df["MIS_Status"].isna().mean() > 0.05), False),

        "Q9 MIS_Status принимает значения P I F или CHGOFF":
            (int((df["MIS_Status"].notna()
                  & ~df["MIS_Status"].isin(["P I F", "CHGOFF"])).sum()), True),

        "Q10 в порции не менее 100 записей":
            (int(len(df) < 100), True),
    }

    rep = {k: {"violations": v, "blocking": b}
        for k, (v, b) in checks.items()}

    ok = not any(r["violations"] and r["blocking"]
        for r in rep.values())

    return {"ok": ok, "rows": len(df), "checks": rep}
