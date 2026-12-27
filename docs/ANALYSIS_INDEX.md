# Documents

Notes from the modelling work, last updated in February 2026. They describe the
Süper Lig version in `models2/`. The API now uses `models3/`, trained on more leagues.

| File | |
|---|---|
| [README.md](../README.md) | Overview, setup, API |
| [PROJECT_INTRO.md](PROJECT_INTRO.md) | Data pipeline, ELO, features and training in detail |
| [QUICK_REFERENCE.md](QUICK_REFERENCE.md) | Numbers and commands on one page |
| [IMPROVEMENTS.md](IMPROVEMENTS.md) | What was improved in each phase, and what was left |
| [MISSING_FEATURES.md](MISSING_FEATURES.md) | Features that were added, and data that is still missing |
| [ANALYSIS_SUMMARY.md](ANALYSIS_SUMMARY.md) | State of the project, results and risks |

Two older files were written before phase 1. Most of what they suggest has been
done since, and they are kept for reference.

| File | |
|---|---|
| [MODEL_IMPROVEMENT_ANALYSIS.md](MODEL_IMPROVEMENT_ANALYSIS.md) | The first long analysis |
| [IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md) | Code suggestions that went with it |

## Phases

- **Phase 1**, done: 7 to 40 features, walk-forward CV, feature importance, the pipeline script, 25 tests.
- **Phase 2**, done: venue split, days of rest, Optuna tuning, stacking.
- **Phase 3**, partly done: feature pruning, calibration, SHAP and a comparison with
  LightGBM and CatBoost are done. Injury data and API caching are not.
