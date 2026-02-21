"""
ELO sistemi unit testleri.
Çalıştırma: python -m pytest tests/test_elo.py -v
"""
import pytest
import sys
from pathlib import Path

# features/ dizinini import path'e ekle
sys.path.insert(0, str(Path(__file__).parent.parent / "features"))

from elo_update import expected_score, actual_score, dynamic_k, season_start_revert


class TestExpectedScore:
    def test_equal_elo_gives_half(self):
        result = expected_score(1500, 1500)
        assert abs(result - 0.5) < 0.001

    def test_higher_elo_gives_more(self):
        result = expected_score(1700, 1500)
        assert result > 0.5

    def test_lower_elo_gives_less(self):
        result = expected_score(1300, 1500)
        assert result < 0.5

    def test_sum_equals_one(self):
        e_a = expected_score(1600, 1400)
        e_b = expected_score(1400, 1600)
        assert abs(e_a + e_b - 1.0) < 0.001

    def test_extreme_difference(self):
        result = expected_score(2200, 1000)
        assert result > 0.95


class TestActualScore:
    def test_home_win(self):
        h, a = actual_score(3, 1)
        assert h == 1.0 and a == 0.0

    def test_away_win(self):
        h, a = actual_score(0, 2)
        assert h == 0.0 and a == 1.0

    def test_draw(self):
        h, a = actual_score(1, 1)
        assert h == 0.5 and a == 0.5

    def test_high_score_draw(self):
        h, a = actual_score(4, 4)
        assert h == 0.5 and a == 0.5


class TestDynamicK:
    def test_small_diff(self):
        assert dynamic_k(0) == 20
        assert dynamic_k(1) == 20

    def test_medium_diff(self):
        assert dynamic_k(2) == 30  # 20 * 1.5

    def test_large_diff(self):
        k = dynamic_k(3)
        assert k == 35  # 20 * 1.75

    def test_very_large_diff(self):
        k = dynamic_k(5)
        assert k > 35

    def test_monotonic(self):
        for gd in range(1, 8):
            assert dynamic_k(gd + 1) >= dynamic_k(gd)


class TestSeasonRevert:
    def test_high_elo_reverts_down(self):
        new = season_start_revert(1800)
        assert 1500 < new < 1800

    def test_low_elo_reverts_up(self):
        new = season_start_revert(1200)
        assert 1200 < new < 1500

    def test_average_stays(self):
        new = season_start_revert(1500)
        assert abs(new - 1500) < 0.001
