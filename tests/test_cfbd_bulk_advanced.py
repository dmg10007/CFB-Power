"""Unit tests for bulk advanced game stats normalization and aggregation."""

import pandas as pd
import pytest

from cfb_power.ingestion.cfbd_bulk_advanced import (
    aggregate_bulk_advanced_metrics,
    normalize_bulk_advanced,
    parse_season_advanced_stats,
)


@pytest.fixture
def sample_bulk_payload():
    return [
        {
            "gameId": 401628319,
            "season": 2026,
            "seasonType": "regular",
            "week": 1,
            "team": "Alabama",
            "opponent": "Western Kentucky",
            "offense": {
                "plays": 65,
                "drives": 14,
                "ppa": 0.603,
                "totalPPA": 39.2,
                "successRate": 0.492,
                "explosiveness": 1.865,
                "powerSuccess": 0.625,
                "stuffRate": 0.149,
                "lineYards": 2.41,
                "secondLevelYards": 1.23,
                "openFieldYards": 3.76,
                "standardDowns": {"ppa": 0.298, "successRate": 0.46, "explosiveness": 1.49},
                "passingDowns": {"ppa": 1.623, "successRate": 0.60, "explosiveness": 2.82},
                "rushingPlays": {"ppa": 0.35, "successRate": 0.42, "explosiveness": 1.68},
                "passingPlays": {"ppa": 1.26, "successRate": 0.66, "explosiveness": 2.17},
            },
            "defense": {
                "plays": 67,
                "drives": 14,
                "ppa": -0.391,
                "totalPPA": -26.2,
                "successRate": 0.149,
                "explosiveness": 1.38,
                "powerSuccess": 1.0,
                "stuffRate": 0.346,
                "lineYards": 1.64,
                "secondLevelYards": 0.38,
                "openFieldYards": 0.0,
                "standardDowns": {"ppa": -0.393, "successRate": 0.16, "explosiveness": 0.99},
                "passingDowns": {"ppa": -0.389, "successRate": 0.14, "explosiveness": 1.77},
                "rushingPlays": {"ppa": -0.42, "successRate": 0.12, "explosiveness": 0.82},
                "passingPlays": {"ppa": -0.37, "successRate": 0.17, "explosiveness": 1.63},
            },
        }
    ]


def test_normalize_bulk_advanced(sample_bulk_payload):
    df = normalize_bulk_advanced(sample_bulk_payload)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["game_id"] == 401628319
    assert row["team"] == "Alabama"
    assert row["opponent"] == "Western Kentucky"
    assert row["off_plays"] == 65
    assert row["off_ppa"] == 0.603
    assert row["off_success_rate"] == 0.492
    assert row["off_stuff_rate"] == 0.149
    assert row["off_line_yards"] == 2.41
    assert row["off_power_success"] == 0.625
    assert row["def_stuff_rate"] == 0.346
    assert row["def_ppa"] == -0.391


def test_normalize_bulk_advanced_empty_or_invalid():
    with pytest.raises(ValueError, match="must be a list"):
        normalize_bulk_advanced("invalid")

    df_empty = normalize_bulk_advanced([])
    assert df_empty.empty


def test_aggregate_bulk_advanced_metrics(sample_bulk_payload):
    df = normalize_bulk_advanced(sample_bulk_payload)
    metrics = aggregate_bulk_advanced_metrics(df)

    assert "Alabama" in metrics
    bama = metrics["Alabama"]
    assert bama["success_rate"] == 0.492
    assert bama["success_rate_allowed"] == 0.149
    assert bama["ppa_per_play"] == 0.603
    assert bama["ppa_per_play_allowed"] == -0.391
    assert bama["stuff_rate"] == 0.149
    assert bama["def_stuff_rate"] == 0.346
    assert bama["line_yards"] == 2.41
    assert bama["power_success"] == 0.625
    assert bama["standard_downs_sr"] == 0.46
    assert bama["passing_downs_sr"] == 0.60


def test_parse_season_advanced_stats():
    raw_season_adv = [
        {
            "season": 2026,
            "team": "Georgia",
            "conference": "SEC",
            "offense": {
                "ppa": 0.3546,
                "successRate": 0.5194,
                "explosiveness": 1.266,
                "powerSuccess": 0.8387,
                "stuffRate": 0.1396,
                "lineYards": 3.394,
                "standardDowns": {"successRate": 0.5679},
                "passingDowns": {"successRate": 0.3826},
            },
            "defense": {
                "ppa": -0.0053,
                "successRate": 0.354,
                "explosiveness": 1.2452,
                "powerSuccess": 0.7391,
                "stuffRate": 0.1756,
                "lineYards": 2.611,
                "havoc": {"total": 0.181},
                "standardDowns": {"successRate": 0.4386},
                "passingDowns": {"successRate": 0.2096},
            },
        }
    ]

    metrics = parse_season_advanced_stats(raw_season_adv)
    assert "Georgia" in metrics
    uga = metrics["Georgia"]
    assert uga["ppa_per_play"] == 0.3546
    assert uga["ppa_per_play_allowed"] == -0.0053
    assert uga["success_rate"] == 0.5194
    assert uga["success_rate_allowed"] == 0.354
    assert uga["havoc_rate"] == 0.181
    assert uga["stuff_rate"] == 0.1396
    assert uga["def_stuff_rate"] == 0.1756
    assert uga["line_yards"] == 3.394
    assert uga["power_success"] == 0.8387
    assert uga["standard_downs_sr"] == 0.5679
    assert uga["passing_downs_sr"] == 0.3826
