"""
Veri dosyaları integration testleri.
Çalıştırma: python -m pytest tests/test_data_validation.py -v
"""
import pytest
import pandas as pd
from pathlib import Path


@pytest.fixture
def training_data_v2():
    path = Path("data/final_training_dataset_2.parquet")
    if not path.exists():
        pytest.skip(f"{path} bulunamadı")
    return pd.read_parquet(path)


class TestTrainingData:
    def test_no_nulls_in_target(self, training_data_v2):
        assert training_data_v2["target_class"].isnull().sum() == 0

    def test_target_classes(self, training_data_v2):
        assert set(training_data_v2["target_class"].unique()) == {0, 1, 2}

    def test_no_duplicate_fixtures(self, training_data_v2):
        dupes = training_data_v2["fixture_id"].duplicated().sum()
        assert dupes == 0, f"{dupes} duplicate fixture_id"

    def test_goals_non_negative(self, training_data_v2):
        assert (training_data_v2["home_goals"] >= 0).all()
        assert (training_data_v2["away_goals"] >= 0).all()

    def test_elo_range(self, training_data_v2):
        for col in ["home_elo_before", "away_elo_before"]:
            if col in training_data_v2.columns:
                assert training_data_v2[col].min() > 800, f"{col} too low"
                assert training_data_v2[col].max() < 2500, f"{col} too high"

    def test_required_features_exist(self, training_data_v2):
        required = [
            "elo_diff", "home_ppg", "away_ppg",
            "home_gd_per_game", "away_gd_per_game",
            "home_form_last5", "away_form_last5",
        ]
        for col in required:
            assert col in training_data_v2.columns, f"Missing: {col}"

    def test_minimum_rows(self, training_data_v2):
        assert len(training_data_v2) > 3000, "Dataset çok küçük"

    def test_excluded_season(self, training_data_v2):
        if "season_id" in training_data_v2.columns:
            assert 2150 not in training_data_v2["season_id"].values
