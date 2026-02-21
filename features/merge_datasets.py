import pandas as pd

df1_path = "data/final_training_dataset_1.parquet"
df2_path = "data/final_training_dataset_2.parquet"

df1 = pd.read_parquet(df1_path)
df2 = pd.read_parquet(df2_path)

# v1'de zaten bulunan sütunları v2'den düşür
common_cols = set(df1.columns) & set(df2.columns) - {"fixture_id"}
df = df1.merge(df2.drop(columns=list(common_cols)), on="fixture_id", how="outer")

df["date"] = pd.to_datetime(df["date"], format="mixed")
df = df.sort_values(by="date", ascending=True)
df["date"] = df["date"].dt.strftime("%Y-%m-%d %H-%M-%S")

df.to_parquet("data/final_training_dataset.parquet", index=False)
print(f"Merged dataset: {len(df)} rows, {len(df.columns)} cols -> data/final_training_dataset.parquet")
print(f"  Ortak sutunlar (v2'den dusuruldu): {common_cols}")