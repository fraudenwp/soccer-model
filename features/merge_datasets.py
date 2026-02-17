import pandas as pd

df1_path = "data/final_training_dataset_1.parquet"
df2_path = "data/final_training_dataset_2.parquet"

df1 = pd.read_parquet(df1_path)
df2 = pd.read_parquet(df2_path)

df = df1.merge(df2.drop(columns=["date", "home_id", "away_id", "home_elo_before", "away_elo_before", "elo_diff"]), on="fixture_id", how="outer")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(by="date", ascending=True)
df["date"] = df["date"].dt.strftime("%Y-%m-%d %H-%M-%S")

df.to_parquet("data/final_training_dataset.parquet", index=False)