import joblib
import pandas as pd
from sklearn.metrics import classification_report, log_loss, brier_score_loss
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_parquet("data/final_training_dataset.parquet")

RESULT_MODEL = joblib.load("models1/result_model_xgb.pkl")
HOME_MODEL = joblib.load("models1/home_goals_model_xgb.pkl")
AWAY_MODEL = joblib.load("models1/away_goals_model_xgb.pkl")
OVER_MODEL = joblib.load("models1/over25_model_xgb.pkl")

FEATURES = [
    "elo_diff","home_ppg","away_ppg",
    "home_gd_per_game","away_gd_per_game",
    "home_form_last5","away_form_last5"
]

split = int(len(df)*0.8)
train = df.iloc[:split]
test  = df.iloc[split:]

X_test = test[FEATURES]
y_test = test["target_class"]

pred = RESULT_MODEL.predict(X_test)
proba = RESULT_MODEL.predict_proba(X_test)

print(classification_report(y_test, pred))
print("LogLoss:", log_loss(y_test, proba, labels=[0, 1, 2]))
#BRIER - [0, 1, 2] için 
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
n_classes = 3

brier_scores = []
for i in range(n_classes):
    bs = brier_score_loss(y_test_bin[:, i], proba[:, i])
    brier_scores.append(bs)
print("Brier Score Ortalaması: ", np.mean(brier_scores))
print("Brier Score Detay: \nDeplasman: ", brier_scores[0], " Beraberlik: ", brier_scores[1], " Ev: ", brier_scores[2])
print("### ---------------------------")
# HOME
y_home = test["home_goals"]
home_pred = HOME_MODEL.predict(X_test)

print("HOME MAE:", mean_absolute_error(y_home, home_pred))
print("HOME RMSE:", np.sqrt(mean_squared_error(y_home, home_pred)))

# AWAY
y_away = test["away_goals"]
away_pred = AWAY_MODEL.predict(X_test)

print("AWAY MAE:", mean_absolute_error(y_away, away_pred))
print("AWAY RMSE:", np.sqrt(mean_squared_error(y_away, away_pred)))
print("### ---------------------------")

y_over = (test["home_goals"] + test["away_goals"] > 2.5).astype(int)
pred_over = OVER_MODEL.predict(X_test)
proba_over = OVER_MODEL.predict_proba(X_test)[:,1]

print("Accuracy:", accuracy_score(y_over, pred_over))
print("ROC AUC:", roc_auc_score(y_over, proba_over))

# CALIBRATION CURVE - "Deplasman (0)", "Beraberlik (1)", "Ev Sahibi (2)" için
class_names = ["Deplasman (0)", "Beraberlik (1)", "Ev Sahibi (2)"]

plt.figure(figsize=(10, 10))
plt.plot([0, 1], [0, 1], "k", label="Perfect Curve")

for i in range(n_classes):
    prob_true, prob_pred = calibration_curve(y_test_bin[:, i], y_test_bin[:, i], n_bins=10)
    plt.plot(prob_pred, prob_true, marker="o", label=class_names[i])



plt.xlabel("Predicted Probability")
plt.ylabel("True Fraction")
plt.title("Calibration curve")
plt.legend()
plt.grid()
plt.show()
print("### ---------------------------")
test["p_home"] = proba[:,2]
test["p_draw"] = proba[:,1]
test["p_away"] = proba[:,0]

# naive bookmaker odds simulation
test["market_home_prob"] = 1/2.5  

test["edge"] = test["p_home"] - test["market_home_prob"]
edge_bets = test[test["edge"] > 0.05]

print("Bets count:", len(edge_bets))
print("Edge mean:", edge_bets["edge"].mean())