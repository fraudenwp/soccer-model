import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils.class_weight import compute_sample_weight

df = pd.read_parquet("data/final_training_dataset.parquet")

FEATURES = [
    "elo_diff",
    "home_ppg", "away_ppg",
    "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5"
]
TARGET = "target_class"

X = df[FEATURES]
y = df[TARGET]

split = int(len(df)*0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

train_weights = compute_sample_weight(class_weight="balanced", y=y_train)


model = XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    n_estimators=1000,
    max_depth=3,
    learning_rate=0.01,
    gamma=1.0,
    subsample=0.7,
    colsample_bytree=0.7,
    reg_alpha=0.1,
    early_stopping_rounds=50,
    eval_metric=["mlogloss", "merror"]
)

model.fit(X_train, y_train, sample_weight=train_weights, eval_set=[(X_train, y_train), (X_test, y_test)], verbose=100)

joblib.dump(model, "models1/result_model_xgb.pkl")