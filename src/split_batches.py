import pandas as pd

# Загрузка набора данных
df = pd.read_csv("data/raw/SBAnational.csv", low_memory=False)

# Преобразование даты одобрения кредита
approval_dates = pd.to_datetime(
    df["ApprovalDate"],
    format="%d-%b-%y",
    errors="coerce"
)

# Корректировка дат, ошибочно распознанных как больше 2014 года
approval_dates = approval_dates.where(
    approval_dates.dt.year <= 2014,
    approval_dates - pd.DateOffset(years=100)
)

# Проверка корректности дат
if approval_dates.isna().any():
    raise ValueError("Обнаружены некорректные даты ApprovalDate")

# Определение границы исходной части (80%)
sorted_dates = approval_dates.sort_values()
split_position = int(len(sorted_dates) * 0.8)
split_date = sorted_dates.iloc[split_position]

# Формирование исходной части
history = df.loc[approval_dates < split_date]
history.to_csv("data/processed/history.csv", index=False)

# Формирование новых данных
new_data = df.loc[approval_dates >= split_date].copy()
new_data_dates = approval_dates.loc[approval_dates >= split_date]

# Определение границ четырёх порций
quantiles = new_data_dates.quantile([0.25, 0.50, 0.75])

bins = [
    new_data_dates.min() - pd.Timedelta(days=1),
    quantiles.iloc[0],
    quantiles.iloc[1],
    quantiles.iloc[2],
    new_data_dates.max()
]

# Разделение новых данных на порции
batch_numbers = pd.cut(
    new_data_dates,
    bins=bins,
    labels=[1, 2, 3, 4],
    include_lowest=True
)

for i in range(1, 5):
    batch = new_data.loc[batch_numbers == i]
    batch.to_csv(
        f"data/incoming/batch_{i:02d}.csv",
        index=False
    )

    print(f"Порция {i}: {len(batch)} записей")

# Итоговая информация
print("\nДата разделения:", split_date)
print("Исходная часть:", len(history))
print("Новые данные:", len(new_data))
print("Всего записей:", len(history) + len(new_data))