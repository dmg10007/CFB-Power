"""Tests for the Sunday weekly model update, calibration, and forecast pipeline."""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from cfb_power.cli import app
from cfb_power.weekly_update import (
    SundayUpdateResult,
    _calibrate_model,
    _evaluate_local_week,
    run_sunday_update,
)

runner = CliRunner()


def test_calibrate_model_from_games():
    games = pd.DataFrame(
        {
            "game_id": [1, 2, 3, 4],
            "completed": [True, True, True, True],
            "neutral_site": [False, False, False, False],
            "home_score": [35, 28, 24, 31],
            "away_score": [21, 24, 28, 17],
        }
    )
    eval_summary = {"margin_mae": 8.0}
    calibration = _calibrate_model(games, eval_summary)

    assert "calibrated_hfa" in calibration
    assert 0.5 <= calibration["calibrated_hfa"] <= 5.0
    assert "margin_std" in calibration
    assert calibration["sample_size"] == 4


def test_evaluate_local_week(tmp_path):
    games = pd.DataFrame(
        {
            "game_id": [101, 102],
            "week": [7, 7],
            "completed": [True, True],
            "home_score": [30, 21],
            "away_score": [20, 24],
        }
    )
    runs_dir = tmp_path / "runs" / "ds1" / "predictions_run1"
    runs_dir.mkdir(parents=True)
    preds = pd.DataFrame(
        {
            "game_id": [101, 102],
            "projected_spread_home": [7.0, 3.0],
            "projected_total": [50.0, 48.0],
            "home_win_probability": [0.70, 0.58],
        }
    )
    preds.to_csv(runs_dir / "predictions.csv", index=False)

    summary = _evaluate_local_week(tmp_path, games, week=7)
    assert summary["games_in_scope"] == 2
    assert summary["scored"] == 2
    assert summary["winner_accuracy"] == 0.5  # Game 101 correct, 102 wrong
    assert summary["margin_mae"] == pytest.approx(4.5)  # |7-10|=3, |3 - (-3)|=6 -> avg 4.5


def test_run_sunday_update_offline(tmp_path):
    import hashlib

    from cfb_power.dataset_workflow import DATASET_SCHEMA

    # Setup synthetic dataset with completed week 7 and upcoming week 8
    dataset_dir = tmp_path / "data" / "datasets" / "test_ds"
    dataset_dir.mkdir(parents=True)

    games = []
    stats = []
    # Week 7 completed games
    for gid in range(1, 5):
        games.append(
            {
                "game_id": gid,
                "season": 2026,
                "week": 7,
                "game_date": "2026-10-17T18:00:00Z",
                "home_team_id": 100 + gid,
                "away_team_id": 200 + gid,
                "home_score": 35,
                "away_score": 21,
                "neutral_site": False,
                "completed": True,
                "season_type": "regular",
            }
        )
        for tid, opp, is_h, pts, opp_pts in (
            (100 + gid, 200 + gid, True, 35, 21),
            (200 + gid, 100 + gid, False, 21, 35),
        ):
            stats.append(
                {
                    "game_id": gid,
                    "team_id": tid,
                    "opponent_id": opp,
                    "is_home": is_h,
                    "points": pts,
                    "points_allowed": opp_pts,
                    "total_yards": 400,
                    "offensive_plays": 70,
                    "passing_yards": 250,
                    "rushing_yards": 150,
                    "turnovers": 1,
                    "takeaways": 1,
                    "third_down_attempts": 12,
                    "third_down_conversions": 6,
                    "red_zone_attempts": 4,
                    "red_zone_touchdowns": 3,
                    "penalties": 4,
                    "penalty_yards": 35,
                    "time_of_possession_seconds": 1800,
                }
            )

    # Week 8 upcoming game
    games.append(
        {
            "game_id": 10,
            "season": 2026,
            "week": 8,
            "game_date": "2026-11-07T18:00:00Z",
            "home_team_id": 101,
            "away_team_id": 102,
            "home_score": np.nan,
            "away_score": np.nan,
            "neutral_site": False,
            "completed": False,
            "season_type": "regular",
        }
    )

    games_df = pd.DataFrame(games)
    stats_df = pd.DataFrame(stats)
    games_df.to_csv(dataset_dir / "games.csv", index=False)
    stats_df.to_csv(dataset_dir / "team_game_stats.csv", index=False)

    outputs = [
        {
            "file": "games.csv",
            "rows": len(games_df),
            "sha256": hashlib.sha256((dataset_dir / "games.csv").read_bytes()).hexdigest(),
        },
        {
            "file": "team_game_stats.csv",
            "rows": len(stats_df),
            "sha256": hashlib.sha256(
                (dataset_dir / "team_game_stats.csv").read_bytes()
            ).hexdigest(),
        },
    ]

    (dataset_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dataset_id": "test_ds",
                "schema_version": DATASET_SCHEMA,
                "status": "ready",
                "outputs": outputs,
                "inputs": [],
            }
        ),
        encoding="utf-8",
    )

    result = run_sunday_update(
        data_dir=tmp_path / "data",
        season=2026,
        completed_week=7,
        upcoming_week=8,
        api_key=None,
        as_of="2026-10-20T00:00:00Z",
    )

    assert isinstance(result, SundayUpdateResult)
    assert result.completed_week == 7
    assert result.upcoming_week == 8
    assert result.forecast_dir.is_dir()
    assert (result.forecast_dir / "predictions.csv").is_file()
    assert result.workbook_path.is_file()

    preds = pd.read_csv(result.forecast_dir / "predictions.csv")
    assert len(preds) == 1
    assert preds["game_id"].iloc[0] == 10
    assert preds["model"].iloc[0] == "power_rankings_v1"


def test_cli_sunday_update_command(tmp_path, monkeypatch):
    import hashlib

    from cfb_power.dataset_workflow import DATASET_SCHEMA

    monkeypatch.delenv("CFBD_API_KEY", raising=False)
    monkeypatch.setenv("CFB_DATA_DIR", str(tmp_path / "data"))

    dataset_dir = tmp_path / "data" / "datasets" / "cli_ds"
    dataset_dir.mkdir(parents=True)

    games = [
        {
            "game_id": 1,
            "season": 2026,
            "week": 7,
            "game_date": "2026-10-17T18:00:00Z",
            "home_team_id": 10,
            "away_team_id": 20,
            "home_score": 31,
            "away_score": 24,
            "neutral_site": False,
            "completed": True,
            "season_type": "regular",
        },
        {
            "game_id": 2,
            "season": 2026,
            "week": 8,
            "game_date": "2026-11-07T18:00:00Z",
            "home_team_id": 10,
            "away_team_id": 20,
            "home_score": np.nan,
            "away_score": np.nan,
            "neutral_site": False,
            "completed": False,
            "season_type": "regular",
        },
    ]
    stats = [
        {
            "game_id": 1,
            "team_id": 10,
            "opponent_id": 20,
            "is_home": True,
            "points": 31,
            "points_allowed": 24,
            "total_yards": 410,
            "offensive_plays": 65,
            "passing_yards": 260,
            "rushing_yards": 150,
            "turnovers": 0,
            "takeaways": 2,
            "third_down_attempts": 10,
            "third_down_conversions": 5,
            "red_zone_attempts": 3,
            "red_zone_touchdowns": 2,
            "penalties": 3,
            "penalty_yards": 25,
            "time_of_possession_seconds": 1900,
        },
        {
            "game_id": 1,
            "team_id": 20,
            "opponent_id": 10,
            "is_home": False,
            "points": 24,
            "points_allowed": 31,
            "total_yards": 380,
            "offensive_plays": 62,
            "passing_yards": 240,
            "rushing_yards": 140,
            "turnovers": 2,
            "takeaways": 0,
            "third_down_attempts": 11,
            "third_down_conversions": 4,
            "red_zone_attempts": 4,
            "red_zone_touchdowns": 2,
            "penalties": 5,
            "penalty_yards": 45,
            "time_of_possession_seconds": 1700,
        },
    ]

    games_df = pd.DataFrame(games)
    stats_df = pd.DataFrame(stats)
    games_df.to_csv(dataset_dir / "games.csv", index=False)
    stats_df.to_csv(dataset_dir / "team_game_stats.csv", index=False)

    outputs = [
        {
            "file": "games.csv",
            "rows": len(games_df),
            "sha256": hashlib.sha256((dataset_dir / "games.csv").read_bytes()).hexdigest(),
        },
        {
            "file": "team_game_stats.csv",
            "rows": len(stats_df),
            "sha256": hashlib.sha256(
                (dataset_dir / "team_game_stats.csv").read_bytes()
            ).hexdigest(),
        },
    ]

    (dataset_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dataset_id": "cli_ds",
                "schema_version": DATASET_SCHEMA,
                "status": "ready",
                "outputs": outputs,
                "inputs": [],
            }
        ),
        encoding="utf-8",
    )

    res = runner.invoke(
        app,
        [
            "sunday-update",
            "--season",
            "2026",
            "--completed-week",
            "7",
            "--upcoming-week",
            "8",
            "--as-of",
            "2026-10-20T00:00:00Z",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Sunday update cycle for Season 2026" in res.output
    assert "Adaptive Model Calibration" in res.output
    assert "Updated Power Rankings" in res.output


def test_run_sunday_update_auto_resolves_revisions(tmp_path):
    from unittest.mock import MagicMock

    from cfb_power import dataset_workflow as dw

    cfbd_dir = tmp_path / "data" / "processed" / "cfbd"
    cfbd_dir.mkdir(parents=True)

    def write_snap(name, attempts, conversions, started_at):
        p = cfbd_dir / name
        p.mkdir()
        games = [
            {
                "game_id": 1,
                "season": 2026,
                "week": 7,
                "game_date": "2026-10-17T18:00:00Z",
                "home_team_id": 10,
                "away_team_id": 20,
                "home_score": 35,
                "away_score": 21,
                "neutral_site": False,
                "completed": True,
                "season_type": "regular",
            },
            {
                "game_id": 2,
                "season": 2026,
                "week": 8,
                "game_date": "2026-10-24T18:00:00Z",
                "home_team_id": 10,
                "away_team_id": 20,
                "home_score": None,
                "away_score": None,
                "neutral_site": False,
                "completed": False,
                "season_type": "regular",
            },
        ]
        stats = [
            {
                "game_id": 1,
                "team_id": 10,
                "opponent_id": 20,
                "is_home": True,
                "points": 35,
                "points_allowed": 21,
                "total_yards": 400,
                "offensive_plays": 65,
                "passing_yards": 250,
                "rushing_yards": 150,
                "turnovers": 1,
                "takeaways": 2,
                "third_down_attempts": attempts,
                "third_down_conversions": conversions,
                "red_zone_attempts": None,
                "red_zone_touchdowns": None,
                "penalties": 4,
                "penalty_yards": 35,
                "time_of_possession_seconds": 1800,
                "offensive_plays_basis": dw.PLAY_COUNT_BASIS,
            },
            {
                "game_id": 1,
                "team_id": 20,
                "opponent_id": 10,
                "is_home": False,
                "points": 21,
                "points_allowed": 35,
                "total_yards": 300,
                "offensive_plays": 60,
                "passing_yards": 200,
                "rushing_yards": 100,
                "turnovers": 2,
                "takeaways": 1,
                "third_down_attempts": 10,
                "third_down_conversions": 4,
                "red_zone_attempts": None,
                "red_zone_touchdowns": None,
                "penalties": 5,
                "penalty_yards": 45,
                "time_of_possession_seconds": 1800,
                "offensive_plays_basis": dw.PLAY_COUNT_BASIS,
            },
        ]
        pd.DataFrame(games).to_csv(p / "games.csv", index=False)
        pd.DataFrame(stats).to_csv(p / "team_game_stats.csv", index=False)
        outputs = [
            {"file": "games.csv", "rows": len(games), "sha256": dw._sha256(p / "games.csv")},
            {
                "file": "team_game_stats.csv",
                "rows": len(stats),
                "sha256": dw._sha256(p / "team_game_stats.csv"),
            },
        ]
        (p / "manifest.json").write_text(
            json.dumps(
                {
                    "status": "ready",
                    "schema_version": dw.SNAPSHOT_SCHEMA,
                    "run_id": name,
                    "started_at_utc": started_at,
                    "offensive_plays_basis": dw.PLAY_COUNT_BASIS,
                    "outputs": outputs,
                }
            )
        )

    write_snap("snap_old", attempts=9, conversions=3, started_at="2026-10-18T00:00:00Z")
    write_snap("snap_new", attempts=8, conversions=2, started_at="2026-10-20T00:00:00Z")

    mock_client = MagicMock()
    mock_client.get_lines.return_value = []
    mock_client.get_season_advanced_stats.return_value = []
    mock_client.get_game_advanced_stats.return_value = []
    mock_client.get_weather.return_value = []
    mock_client.get_talent.return_value = []
    mock_client.get_returning_production.return_value = []

    import cfb_power.weekly_update as wu

    messages = []
    orig_ingest = wu.ingest_cfbd_batch
    try:
        wu.ingest_cfbd_batch = MagicMock()
        result = run_sunday_update(
            data_dir=tmp_path / "data",
            season=2026,
            completed_week=7,
            upcoming_week=8,
            client=mock_client,
            emit=messages.append,
            as_of="2026-10-21T00:00:00Z",
            min_history_games=1,
        )
        assert isinstance(result, SundayUpdateResult)
        assert any("Resolved 1 snapshot revision conflicts" in m for m in messages)
    finally:
        wu.ingest_cfbd_batch = orig_ingest


def _build_completed_regular_dataset(tmp_path, name="final_ds"):
    import hashlib

    from cfb_power.dataset_workflow import DATASET_SCHEMA

    dataset_dir = tmp_path / "data" / "datasets" / name
    dataset_dir.mkdir(parents=True)

    games = []
    stats = []
    gid = 1
    for week, date_str in (
        (13, "2026-11-28T18:00:00Z"),
        (14, "2026-12-05T18:00:00Z"),
    ):
        for idx in range(2):
            home, away = 101 + idx * 2, 102 + idx * 2
            games.append(
                {
                    "game_id": gid,
                    "season": 2026,
                    "week": week,
                    "game_date": date_str,
                    "home_team_id": home,
                    "away_team_id": away,
                    "home_score": 31 + idx,
                    "away_score": 20 + idx,
                    "neutral_site": week == 14,
                    "completed": True,
                    "season_type": "regular",
                }
            )
            for tid, opp, is_h, pts, opp_pts in (
                (home, away, True, 31 + idx, 20 + idx),
                (away, home, False, 20 + idx, 31 + idx),
            ):
                stats.append(
                    {
                        "game_id": gid,
                        "team_id": tid,
                        "opponent_id": opp,
                        "is_home": is_h,
                        "points": pts,
                        "points_allowed": opp_pts,
                        "total_yards": 410,
                        "offensive_plays": 66,
                        "passing_yards": 250,
                        "rushing_yards": 160,
                        "turnovers": 1,
                        "takeaways": 1,
                        "third_down_attempts": 12,
                        "third_down_conversions": 6,
                        "red_zone_attempts": 4,
                        "red_zone_touchdowns": 3,
                        "penalties": 4,
                        "penalty_yards": 35,
                        "time_of_possession_seconds": 1800,
                    }
                )
            gid += 1

    games_df = pd.DataFrame(games)
    stats_df = pd.DataFrame(stats)
    games_df.to_csv(dataset_dir / "games.csv", index=False)
    stats_df.to_csv(dataset_dir / "team_game_stats.csv", index=False)
    outputs = [
        {
            "file": "games.csv",
            "rows": len(games_df),
            "sha256": hashlib.sha256((dataset_dir / "games.csv").read_bytes()).hexdigest(),
        },
        {
            "file": "team_game_stats.csv",
            "rows": len(stats_df),
            "sha256": hashlib.sha256(
                (dataset_dir / "team_game_stats.csv").read_bytes()
            ).hexdigest(),
        },
    ]
    (dataset_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dataset_id": name,
                "schema_version": DATASET_SCHEMA,
                "status": "ready",
                "outputs": outputs,
                "inputs": [],
            }
        ),
        encoding="utf-8",
    )
    return dataset_dir


def test_run_final_set_without_upcoming_games(tmp_path):
    _build_completed_regular_dataset(tmp_path)

    result = run_sunday_update(
        data_dir=tmp_path / "data",
        season=2026,
        completed_week=14,
        upcoming_week=None,
        offline=True,
        mode="final",
    )
    assert result.mode == "final"
    assert result.forecast_dir is None
    assert result.final_rankings_dir is not None
    assert (result.final_rankings_dir / "power_rankings.csv").is_file()
    assert (result.final_rankings_dir / "manifest.json").is_file()
    assert result.workbook_path.is_file()
    assert result.rankings_count == 4
    assert result.upcoming_predictions_count == 0


def test_run_postseason_update_non_weekly_with_tbd_and_bowls(tmp_path):
    from unittest.mock import MagicMock

    # Seed regular season snapshot so completed history exists
    _build_completed_regular_dataset(tmp_path, name="base_reg")
    # Also create a snapshot in processed/cfbd so discover_snapshots includes regular season
    from cfb_power import dataset_workflow as dw

    reg_snap = tmp_path / "data" / "processed" / "cfbd" / "reg_snap"
    reg_snap.mkdir(parents=True)
    base_dir = tmp_path / "data" / "datasets" / "base_reg"
    reg_games = pd.read_csv(base_dir / "games.csv")
    reg_stats = pd.read_csv(base_dir / "team_game_stats.csv")
    reg_stats["offensive_plays_basis"] = dw.PLAY_COUNT_BASIS
    reg_games.to_csv(reg_snap / "games.csv", index=False)
    reg_stats.to_csv(reg_snap / "team_game_stats.csv", index=False)
    (reg_snap / "manifest.json").write_text(
        json.dumps(
            {
                "status": "ready",
                "schema_version": dw.SNAPSHOT_SCHEMA,
                "run_id": "reg_snap",
                "started_at_utc": "2026-12-06T00:00:00Z",
                "offensive_plays_basis": dw.PLAY_COUNT_BASIS,
                "outputs": [
                    {
                        "file": "games.csv",
                        "rows": len(reg_games),
                        "sha256": dw._sha256(reg_snap / "games.csv"),
                    },
                    {
                        "file": "team_game_stats.csv",
                        "rows": len(reg_stats),
                        "sha256": dw._sha256(reg_snap / "team_game_stats.csv"),
                    },
                ],
            }
        )
    )

    # Postseason schedule: 1 upcoming bowl (neutral) + 1 campus CFP R1 + 1 TBD CFP Final placeholder
    postseason_games = [
        {
            "id": 9001,
            "season": 2026,
            "week": 1,
            "seasonType": "postseason",
            "homeId": 101,
            "awayId": 103,
            "homeTeam": "Team 101",
            "awayTeam": "Team 103",
            "homeClassification": "fbs",
            "awayClassification": "fbs",
            "homePoints": None,
            "awayPoints": None,
            "completed": False,
            "neutralSite": True,
            "startTimeTBD": False,
            "startDate": "2026-12-28T20:00:00Z",
            "notes": "Rose Bowl",
        },
        {
            "id": 9002,
            "season": 2026,
            "week": 1,
            "seasonType": "postseason",
            "homeId": 102,
            "awayId": 104,
            "homeTeam": "Team 102",
            "awayTeam": "Team 104",
            "homeClassification": "fbs",
            "awayClassification": "fbs",
            "homePoints": None,
            "awayPoints": None,
            "completed": False,
            "neutralSite": False,
            "startTimeTBD": False,
            "startDate": "2026-12-20T20:00:00Z",
            "notes": "CFP First Round",
        },
        {
            "id": 9003,
            "season": 2026,
            "week": 1,
            "seasonType": "postseason",
            "homeId": None,
            "awayId": None,
            "homeTeam": "TBD",
            "awayTeam": "TBD",
            "homeClassification": None,
            "awayClassification": None,
            "homePoints": None,
            "awayPoints": None,
            "completed": False,
            "neutralSite": True,
            "startTimeTBD": True,
            "startDate": "2027-01-19T00:30:00Z",
            "notes": "CFP National Championship",
        },
    ]

    def fake_get_json(endpoint, params=None):
        if endpoint == "/games":
            return postseason_games
        if endpoint == "/lines":
            return [
                {
                    "id": 9001,
                    "lines": [{"provider": "consensus", "spread": -3.5, "overUnder": 52.5}],
                }
            ]
        return []

    mock_client = MagicMock()
    mock_client.get_json.side_effect = fake_get_json
    mock_client.get_lines.return_value = [
        {"id": 9001, "lines": [{"provider": "consensus", "spread": -3.5, "overUnder": 52.5}]}
    ]
    mock_client.get_season_advanced_stats.return_value = []
    mock_client.get_weather.return_value = []
    mock_client.get_talent.return_value = []
    mock_client.get_returning_production.return_value = []

    result = run_sunday_update(
        data_dir=tmp_path / "data",
        season=2026,
        completed_week=None,
        upcoming_week=None,
        client=mock_client,
        as_of="2026-12-17T12:00:00Z",
        min_history_games=1,
        mode="postseason",
    )

    assert result.mode == "postseason"
    assert result.forecast_dir is not None
    assert result.upcoming_predictions_count == 2
    preds = pd.read_csv(result.forecast_dir / "predictions.csv")
    assert set(preds["game_id"]) == {9001, 9002}
    assert set(preds["game_notes"]) == {"Rose Bowl", "CFP First Round"}
    assert preds["season_type"].eq("postseason").all()


def test_cli_final_postseason_and_bracket_commands(tmp_path, monkeypatch):
    monkeypatch.delenv("CFBD_API_KEY", raising=False)
    monkeypatch.setenv("CFB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CFB_EXPORT_DIR", str(tmp_path / "exports"))
    _build_completed_regular_dataset(tmp_path, name="cli_final")

    res_final = runner.invoke(app, ["final-update", "--season", "2026", "--offline"])
    assert res_final.exit_code == 0, res_final.output
    assert "Final power rankings saved" in res_final.output

    res_bracket = runner.invoke(app, ["simulate-bracket", "--size", "4", "--season", "2026"])
    assert res_bracket.exit_code == 0, res_bracket.output
    assert "Bracket Simulation" in res_bracket.output

    res_matrix = runner.invoke(app, ["matchup-matrix", "--top", "4", "--season", "2026"])
    assert res_matrix.exit_code == 0, res_matrix.output
    assert "Matchup Matrix" in res_matrix.output
