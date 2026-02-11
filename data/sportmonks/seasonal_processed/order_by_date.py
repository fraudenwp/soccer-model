import pandas as pd
import os

SEASONS_PATH = r"C:\Users\mutu\Desktop\soccer_bot\sportmonks\seasonal_data"
season_files = [file for file in os.listdir(SEASONS_PATH) if file.endswith("parquet")]

for file in season_files:
    file_path = os.path.join(SEASONS_PATH, file)

    df = pd.read_parquet(file_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(by="date", ascending=True)

    df["date"] = df["date"].dt.strftime("%Y-%m-%d %H-%M-%S")

    df.to_parquet(file_path, index=False)
    print(file, "saved")
