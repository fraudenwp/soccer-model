# Soccer Model

Football match prediction with XGBoost, served as a FastAPI application. It
started with the Turkish Süper Lig and was later extended to other leagues.

For two teams it returns win, draw and loss probabilities, expected goals and
the probability of more than 2.5 goals. It can also fetch the day's fixtures,
predict them in the background and ask a language model for a written analysis.

The dashboard is in [soccer-frontend](https://github.com/fraudenwp/soccer-frontend).

Built by [@fraudenwp](https://github.com/fraudenwp) and [@mu7u](https://github.com/mu7u).

## Running

```bash
docker compose up --build
```

| | |
|---|---|
| API | http://localhost:8010 |
| Swagger UI | http://localhost:8010/docs |
| PostgreSQL | `localhost:5440` |
| Redis | `localhost:6381` |

This starts the API, a Taskiq worker, a scheduler, PostgreSQL and Redis. The
compose file is meant for local use: the database password is fixed, and the
database ports are open to this machine only.

| Variable | |
|---|---|
| `OPENROUTER_API_KEY` | Needed for the written analysis. Predictions work without it |
| `API_KEY` | If set, requests must send it as `X-API-Key` |
| `SPORTMONKS_API_TOKEN` | Only for `features/api_seasons.py`, which downloads the season list |

## API

| | |
|---|---|
| `GET /health` | Status and number of loaded teams |
| `GET /teams` | Teams that can be predicted |
| `POST /predict` | Prediction for two teams |
| `POST /analyze` | Prediction with a written analysis (in Turkish) |
| `GET /matches`, `POST /matches` | Saved matches |
| `GET /matches/{id}`, `DELETE /matches/{id}` | One match |
| `POST /matches/{id}/predict`, `POST /matches/{id}/analyze` | Predict or analyse a saved match |
| `PATCH /matches/{id}/result` | Enter the real score |
| `DELETE /matches/bulk`, `DELETE /matches/all` | Delete several or all matches |
| `POST /tasks/fetch-daily`, `POST /tasks/fetch-week` | Fetch and predict upcoming fixtures in the background |

```bash
curl -X POST http://localhost:8010/predict \
  -H "Content-Type: application/json" \
  -d '{"home_team_id": 34, "away_team_id": 88}'
```

```json
{
  "home_team_id": 34,
  "away_team_id": 88,
  "p_home_win": 0.3812,
  "p_draw": 0.3162,
  "p_away_win": 0.3026,
  "home_goals": 2.11,
  "away_goals": 0.83,
  "p_over_2_5": 0.607,
  "features_used": { "elo_diff": 406.13, "ppg_diff": 1.45 }
}
```

## Models

Two Poisson regressors predict the goals of each side. Their output is then fed
to two classifiers, one for the result and one for over/under 2.5.

| Folder | |
|---|---|
| `models3/` | Used by the API. Trained on several leagues with `training/train_on_mackolik.py` |
| `models2/` | The earlier Süper Lig version, with a fifth model as a fallback for the result |

The features cover ELO, points and goals per game, form over the last 2, 3 and 5
matches, home and away records, head-to-head, days of rest, and draw
probabilities from a Poisson model.

ELO moves faster after a big win (K is 20 for one goal, 30 for two, 35 and up
beyond that), and every team is pulled 25% back towards 1500 between seasons.

### Results

Measured on the Süper Lig version (`models2/`), with 6,319 matches from 2005/06
to 2025/26 and a split by date:

| Model | Metric | Test set | Walk-forward CV |
|---|---|---|---|
| Result | Accuracy | 0.50 | 0.476 ± 0.038 |
| Result | Log loss | 1.003 | 1.027 ± 0.031 |
| Over 2.5 | AUC | 0.578 | 0.557 ± 0.028 |
| Home goals | MAE | 0.972 | 0.964 ± 0.044 |
| Away goals | MAE | 0.871 | 0.846 ± 0.040 |

For comparison, the first version with only 7 features got 0.471 accuracy on the
same task. The over/under model is only a little better than a coin flip. This is a hobby
project, not betting advice.

## Training pipeline

```bash
python pipeline.py                 # prepare the data
python pipeline.py --list          # list the steps
python pipeline.py --step elo      # run one step
python pipeline.py --from-step elo # run from a step onwards
python pipeline.py --train         # tuning, feature pruning and training
```

`requirements.txt` covers the API only. The training and analysis scripts also
use scikit-learn, Optuna, SHAP, LightGBM and CatBoost.

## Tests

```bash
python -m pytest tests/ -v
```

They cover the ELO calculation and the quality of the training data.

## Layout

```
app/        the API: routes, services, background tasks
features/   data collection and feature engineering
training/   model training
analysis/   tuning, cross-validation, SHAP, benchmarks and their results
data/       match data and team lists
docs/       notes from the modelling work, start with `ANALYSIS_INDEX.md`
tests/
pipeline.py
```

## Data

The match data comes from Sportmonks and Mackolik and belongs to them. Check
their terms before using it for anything else.
