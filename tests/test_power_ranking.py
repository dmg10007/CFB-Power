"""Tests for CFB Power Rankings, statistical efficiency metrics, and team comparison."""

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from cfb_power.cli import app
from cfb_power.power_ranking import (
    DEFAULT_HOME_ADVANTAGE,
    PowerRankings,
    fit_power_rankings,
)
from cfb_power.schemas import PREDICTION_COLUMNS

runner = CliRunner()


def make_sample_season_data(teams=6, weeks=8, seed=42):
    rng = np.random.default_rng(seed)
    team_ids = [f"TEAM_{i:02d}" for i in range(1, teams + 1)]
    # True latent strengths: TEAM_01 is strongest (+10), TEAM_06 is weakest (-10)
    strengths = {team_ids[i]: 10.0 - (20.0 / (teams - 1)) * i for i in range(teams)}

    game_rows = []
    stat_rows = []
    gid = 1

    for week in range(1, weeks + 1):
        perm = list(rng.permutation(team_ids))
        for idx in range(0, len(perm) - 1, 2):
            away, home = perm[idx], perm[idx + 1]
            h_score = max(
                3, int(round(28 + strengths[home] - 0.3 * strengths[away] + 2.5 + rng.normal(0, 5)))
            )
            a_score = max(
                3, int(round(24 + strengths[away] - 0.3 * strengths[home] + rng.normal(0, 5)))
            )

            game_rows.append(
                {
                    "game_id": gid,
                    "season": 2026,
                    "week": week,
                    "game_date": f"2026-09-{min(28, week * 3):02d}T18:00:00Z",
                    "home_team_id": home,
                    "away_team_id": away,
                    "home_score": h_score,
                    "away_score": a_score,
                    "neutral_site": False,
                    "completed": True,
                }
            )

            for team, opp, is_h, pts, opp_pts in [
                (home, away, True, h_score, a_score),
                (away, home, False, a_score, h_score),
            ]:
                plays = int(rng.integers(60, 75))
                yds = max(180, int(pts * 12 + strengths[team] * 6 + rng.normal(0, 30)))
                stat_rows.append(
                    {
                        "game_id": gid,
                        "team_id": team,
                        "opponent_id": opp,
                        "is_home": is_h,
                        "points": pts,
                        "points_allowed": opp_pts,
                        "total_yards": yds,
                        "offensive_plays": plays,
                        "passing_yards": int(yds * 0.6),
                        "rushing_yards": int(yds * 0.4),
                        "turnovers": int(rng.integers(0, 3)),
                        "takeaways": int(rng.integers(0, 3)),
                        "third_down_attempts": 12,
                        "third_down_conversions": int(rng.integers(3, 8)),
                        "red_zone_attempts": 4,
                        "red_zone_touchdowns": int(rng.integers(1, 4)),
                        "penalties": 5,
                        "penalty_yards": 45,
                        "time_of_possession_seconds": 1800,
                    }
                )
            gid += 1

    return pd.DataFrame(game_rows), pd.DataFrame(stat_rows)


def test_fit_power_rankings_ordering_and_components():
    games, stats = make_sample_season_data()
    rankings = fit_power_rankings(games, stats)

    assert isinstance(rankings, PowerRankings)
    df = rankings.to_dataframe()
    assert len(df) == 6
    assert list(df["rank"]) == [1, 2, 3, 4, 5, 6]

    # Strongest team (TEAM_01) should rank higher than weakest team (TEAM_06)
    team_01 = rankings.get_team("TEAM_01")
    team_06 = rankings.get_team("TEAM_06")
    assert team_01.rank < team_06.rank
    assert team_01.power_rating > team_06.power_rating

    # Net power rating should equal offensive + defensive rating
    for profile in rankings.teams.values():
        assert profile.power_rating == pytest.approx(
            profile.offensive_rating + profile.defensive_rating, abs=0.01
        )
        assert profile.yards_per_play > 0
        assert 0.0 <= profile.third_down_rate <= 1.0
        assert 0.0 <= profile.red_zone_td_rate <= 1.0


def test_compare_teams_head_to_head():
    games, stats = make_sample_season_data()
    rankings = fit_power_rankings(games, stats)

    # Neutral site matchup
    comp_neutral = rankings.compare_teams("TEAM_01", "TEAM_06", neutral_site=True)
    assert comp_neutral.team_a.team_id == "TEAM_01"
    assert comp_neutral.team_b.team_id == "TEAM_06"
    assert comp_neutral.neutral_site is True
    assert comp_neutral.projected_spread > 0  # TEAM_01 favored
    assert comp_neutral.team_a_win_probability > 0.5
    assert (
        comp_neutral.team_a_win_probability + comp_neutral.team_b_win_probability
        == pytest.approx(1.0)
    )
    assert comp_neutral.projected_total == pytest.approx(
        comp_neutral.team_a_expected_points + comp_neutral.team_b_expected_points
    )

    # Home matchup for Team A
    comp_home_a = rankings.compare_teams(
        "TEAM_01", "TEAM_06", neutral_site=False, home_team="TEAM_01"
    )
    # Spread should favor Team A more when playing at home by exactly home_advantage
    assert comp_home_a.projected_spread == pytest.approx(
        comp_neutral.projected_spread + DEFAULT_HOME_ADVANTAGE, abs=0.2
    )

    # Stat comparison table
    assert not comp_neutral.stat_comparison.empty
    assert "Metric" in comp_neutral.stat_comparison.columns


def test_roster_and_qb_adjustments():
    games, stats = make_sample_season_data()
    rankings = fit_power_rankings(games, stats)

    base = rankings.compare_teams("TEAM_01", "TEAM_02", neutral_site=True)

    # Apply penalty for Team A starting backup QB (-4.0 pts)
    adjusted = rankings.compare_teams(
        "TEAM_01",
        "TEAM_02",
        neutral_site=True,
        roster_adjustments={"TEAM_01": -4.0},
    )

    assert adjusted.team_a_expected_points == pytest.approx(
        base.team_a_expected_points - 4.0, abs=0.1
    )
    assert adjusted.projected_spread == pytest.approx(base.projected_spread - 4.0, abs=0.1)
    assert adjusted.team_a_win_probability < base.team_a_win_probability


def test_predict_slate_schema_compliance():
    games, stats = make_sample_season_data()
    rankings = fit_power_rankings(games, stats)

    # Predict upcoming slate of fixtures
    fixtures = pd.DataFrame(
        [
            {
                "game_id": 901,
                "season": 2026,
                "week": 9,
                "game_date": "2026-10-31T19:00:00Z",
                "home_team_id": "TEAM_01",
                "away_team_id": "TEAM_02",
                "neutral_site": False,
            },
            {
                "game_id": 902,
                "season": 2026,
                "week": 9,
                "game_date": "2026-10-31T22:30:00Z",
                "home_team_id": "TEAM_03",
                "away_team_id": "TEAM_04",
                "neutral_site": True,
            },
        ]
    )

    preds = rankings.predict_slate(fixtures)
    assert list(preds.columns) == PREDICTION_COLUMNS
    assert len(preds) == 2
    assert preds["home_expected_points"].iloc[0] > 0
    assert 0.0 < preds["home_win_probability"].iloc[0] < 1.0


def test_cli_power_rankings_and_compare(tmp_path, monkeypatch):
    monkeypatch.setenv("CFB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CFB_EXPORT_DIR", str(tmp_path / "exports"))
    monkeypatch.setenv("CFB_MODEL_DIR", str(tmp_path / "models"))

    # 1. Create synthetic data
    runner.invoke(app, ["create-demo-data", "--seasons", "1", "--teams", "6", "--weeks", "6"])

    # 2. Test power-rankings CLI command
    rank_res = runner.invoke(app, ["power-rankings", "--top", "5"])
    assert rank_res.exit_code == 0, rank_res.output
    assert "CFB Power Rankings" in rank_res.output
    assert "TEAM_01" in rank_res.output or "Rank" in rank_res.output

    # 3. Test compare CLI command
    comp_res = runner.invoke(app, ["compare", "TEAM_01", "TEAM_02", "--neutral"])
    assert comp_res.exit_code == 0, comp_res.output
    assert "Matchup Forecast" in comp_res.output
    assert "Tale of the Tape" in comp_res.output
    assert "TEAM_01" in comp_res.output
    assert "TEAM_02" in comp_res.output


def test_compare_teams_with_individual_adjustments():
    games, stats = make_sample_season_data(teams=4, weeks=4)
    rankings = fit_power_rankings(games, stats)

    # Base matchup
    base = rankings.compare_teams("TEAM_01", "TEAM_02", neutral_site=True)

    # Matchup with team_a_adj and team_b_adj
    adj = rankings.compare_teams(
        "TEAM_01", "TEAM_02", neutral_site=True, team_a_adj=3.5, team_b_adj=-2.0
    )

    assert adj.team_a_expected_points > base.team_a_expected_points
    assert adj.team_b_expected_points < base.team_b_expected_points
    assert adj.projected_spread > base.projected_spread
    assert base.team_a_profile.time_of_possession_min > 0.0
    assert base.team_b_profile.time_of_possession_min > 0.0


def test_conference_rankings_and_weighting():
    games, stats = make_sample_season_data(teams=6, weeks=6)
    confs = {
        "TEAM_01": "SEC",
        "TEAM_02": "SEC",
        "TEAM_03": "Big Ten",
        "TEAM_04": "Big Ten",
        "TEAM_05": "MAC",
        "TEAM_06": "MAC",
    }
    # Fit with conference weighting
    rankings = fit_power_rankings(
        games, stats, team_conferences=confs, conference_weight=0.25, prior_weight=4.0
    )
    conf_df = rankings.conference_rankings()
    assert len(conf_df) == 3
    assert set(conf_df["conference"]) == {"SEC", "Big Ten", "MAC"}
    assert "avg_rating" in conf_df.columns
    assert "top_team" in conf_df.columns

    # Verify team profile has conference set
    p1 = rankings.get_team("TEAM_01")
    assert p1.conference == "SEC"

    # Fit without conference weighting (conference_weight=0.0)
    rankings_unweighted = fit_power_rankings(
        games, stats, team_conferences=confs, conference_weight=0.0, prior_weight=4.0
    )
    # The top conference team (in SEC) gets a relative boost under positive conference weight
    # compared to unweighted baseline
    p1_weighted = rankings.get_team("TEAM_01").power_rating
    p1_unweighted = rankings_unweighted.get_team("TEAM_01").power_rating
    p6_weighted = rankings.get_team("TEAM_06").power_rating
    p6_unweighted = rankings_unweighted.get_team("TEAM_06").power_rating
    # Relative spread between SEC and MAC is wider when conference strength is weighted
    assert (p1_weighted - p6_weighted) > (p1_unweighted - p6_unweighted)


def test_advanced_metrics_integration():
    games, stats = make_sample_season_data(teams=4, weeks=4)
    adv = {
        "TEAM_01": {
            "success_rate": 0.495,
            "success_rate_allowed": 0.350,
            "ppa_per_play": 0.245,
            "ppa_per_play_allowed": -0.050,
            "explosiveness": 1.25,
            "havoc_rate": 0.175,
        },
        "TEAM_02": {
            "success_rate": 0.380,
            "success_rate_allowed": 0.440,
            "ppa_per_play": 0.050,
            "ppa_per_play_allowed": 0.120,
            "explosiveness": 0.95,
            "havoc_rate": 0.110,
        },
    }
    rankings = fit_power_rankings(games, stats, advanced_metrics=adv)
    t1 = rankings.get_team("TEAM_01")
    assert t1.success_rate == 0.495
    assert t1.ppa_per_play == 0.245
    assert t1.havoc_rate == 0.175

    comp = rankings.compare_teams("TEAM_01", "TEAM_02", neutral_site=True)
    table_metrics = list(comp.stat_comparison["Metric"])
    assert "Success Rate % (Off / Def)" in table_metrics
    assert "EPA / PPA per Play (Off / Def)" in table_metrics
    assert "Explosiveness" in table_metrics
    assert "Havoc Rate" in table_metrics

    # Edge analysis should pick up the efficiency and havoc edges
    edges_str = " ".join(comp.edge_summary)
    assert "Success Rate" in edges_str or "Havoc" in edges_str


def test_movement_indicator_properties_and_formatting():
    from cfb_power.power_ranking import TeamPowerProfile

    # Moved up 2 spots
    p_up = TeamPowerProfile(team_id="T1", rank=3, previous_rank=5)
    assert p_up.rank_change == 2
    assert p_up.movement == "▲ 2"
    assert p_up.movement_indicator == "▲ 2"

    # Moved down 4 spots
    p_down = TeamPowerProfile(team_id="T2", rank=6, previous_rank=2)
    assert p_down.rank_change == -4
    assert p_down.movement == "▼ 4"

    # Unchanged rank
    p_even = TeamPowerProfile(team_id="T3", rank=4, previous_rank=4)
    assert p_even.rank_change == 0
    assert p_even.movement == "—"

    # No previous rank (week 1)
    p_no_prev = TeamPowerProfile(team_id="T4", rank=1)
    assert p_no_prev.previous_rank is None
    assert p_no_prev.rank_change is None
    assert p_no_prev.movement == "—"

    # Newly ranked team
    p_new = TeamPowerProfile(team_id="T5", rank=10, is_new=True)
    assert p_new.movement == "NEW"

    # to_dict verification
    d = p_up.to_dict()
    assert d["rank"] == 3
    assert d["movement"] == "▲ 2"
    assert d["previous_rank"] == 5
    assert d["rank_change"] == 2


def test_fit_power_rankings_auto_movement_calculation():
    games, stats = make_sample_season_data(teams=8, weeks=6, seed=123)
    rankings = fit_power_rankings(games, stats)

    df = rankings.to_dataframe()
    assert "movement" in df.columns
    assert "previous_rank" in df.columns
    assert "rank_change" in df.columns

    # Verify that rank_change equals previous_rank - rank for all ranked teams with previous_rank
    for _, row in df.iterrows():
        if pd.notna(row["previous_rank"]):
            assert row["rank_change"] == int(row["previous_rank"]) - row["rank"]
            if row["rank_change"] > 0:
                assert row["movement"] == f"▲ {row['rank_change']}"
            elif row["rank_change"] < 0:
                assert row["movement"] == f"▼ {abs(row['rank_change'])}"
            else:
                assert row["movement"] == "—"


def test_fit_power_rankings_explicit_previous_ranks():
    games, stats = make_sample_season_data(teams=6, weeks=4)
    custom_prev = {
        "TEAM_01": 5,
        "TEAM_02": 1,
    }
    rankings = fit_power_rankings(games, stats, previous_ranks=custom_prev)

    t1 = rankings.get_team("TEAM_01")
    assert t1.previous_rank == 5
    assert t1.rank_change == 5 - t1.rank

    # Also test passing a PowerRankings object as previous_ranks
    prior_rankings = fit_power_rankings(
        games[games["week"] <= 2], stats[stats["game_id"] <= 6], calculate_movement=False
    )
    next_rankings = fit_power_rankings(games, stats, previous_ranks=prior_rankings)
    for team_id in prior_rankings.teams:
        p = next_rankings.get_team(team_id)
        assert p.previous_rank == prior_rankings.get_team(team_id).rank


def test_fit_power_rankings_single_week_no_movement():
    games, stats = make_sample_season_data(teams=4, weeks=1)
    rankings = fit_power_rankings(games, stats)

    for p in rankings.teams.values():
        assert p.previous_rank is None
        assert p.rank_change is None
        assert p.movement == "—"


def test_fit_power_rankings_calculate_movement_disabled():
    games, stats = make_sample_season_data(teams=6, weeks=5)
    rankings = fit_power_rankings(games, stats, calculate_movement=False)

    for p in rankings.teams.values():
        assert p.previous_rank is None
        assert p.rank_change is None
        assert p.movement == "—"


def test_talent_and_returning_production_prior_shrinkage():
    games, stats = make_sample_season_data(teams=4, weeks=2)

    talent = {"TEAM_01": 950.0, "TEAM_02": 600.0, "TEAM_03": 550.0, "TEAM_04": 400.0}
    ret_prod = {"TEAM_01": 0.85, "TEAM_02": 0.55, "TEAM_03": 0.50, "TEAM_04": 0.30}

    rankings = fit_power_rankings(games, stats, talent_scores=talent, returning_production=ret_prod)
    t1 = rankings.get_team("TEAM_01")
    t4 = rankings.get_team("TEAM_04")

    assert t1.talent_score == 950.0
    assert t1.returning_production == 0.85
    assert t4.talent_score == 400.0
    assert t4.returning_production == 0.30

    assert t1.prior_rating > 0.0
    assert t4.prior_rating < 0.0


def test_trench_metrics_and_weather_adjustments():
    games, stats = make_sample_season_data(teams=4, weeks=4)

    adv = {
        "TEAM_01": {
            "success_rate": 0.48,
            "success_rate_allowed": 0.35,
            "ppa_per_play": 0.30,
            "ppa_per_play_allowed": -0.10,
            "line_yards": 3.2,
            "stuff_rate": 0.12,
            "def_stuff_rate": 0.32,
            "power_success": 0.75,
            "standard_downs_sr": 0.50,
            "passing_downs_sr": 0.45,
            "passing_downs_sr_allowed": 0.20,
        },
        "TEAM_02": {
            "success_rate": 0.38,
            "success_rate_allowed": 0.45,
            "ppa_per_play": 0.05,
            "ppa_per_play_allowed": 0.20,
            "line_yards": 2.1,
            "stuff_rate": 0.28,
            "def_stuff_rate": 0.15,
            "power_success": 0.50,
            "standard_downs_sr": 0.38,
            "passing_downs_sr": 0.25,
            "passing_downs_sr_allowed": 0.42,
        },
    }

    rankings = fit_power_rankings(games, stats, advanced_metrics=adv)

    # Standard comparison
    comp_normal = rankings.compare_teams("TEAM_01", "TEAM_02", neutral_site=True)
    assert comp_normal.trench_edge_a is not None
    table_metrics = list(comp_normal.stat_comparison["Metric"])
    assert "Line Yards / Defensive Stuff Rate" in table_metrics
    assert "Power Success Rate" in table_metrics

    # Weather comparison: High wind (22 mph)
    weather_wind = {"windSpeed": 22.0, "gameIndoors": False, "weatherCondition": "Windy"}
    comp_wind = rankings.compare_teams(
        "TEAM_01", "TEAM_02", neutral_site=True, weather=weather_wind
    )
    assert comp_wind.projected_total < comp_normal.projected_total
    assert comp_wind.weather_advisory is not None
    assert "High wind" in comp_wind.weather_advisory
    assert any("Environment:" in e for e in comp_wind.edge_summary)

    # Weather comparison: Dome / indoors
    weather_dome = {"gameIndoors": True}
    comp_dome = rankings.compare_teams(
        "TEAM_01", "TEAM_02", neutral_site=True, weather=weather_dome
    )
    assert comp_dome.projected_total > comp_normal.projected_total


def test_team_name_int_str_resolution_and_enrichment():
    # Test games with integer team IDs (e.g. 61, 87) and string-keyed team_names mapping
    games_df, stats_df = make_sample_season_data(teams=4, weeks=2)
    team_int_map = {"TEAM_01": 61, "TEAM_02": 87, "TEAM_03": 194, "TEAM_04": 333}
    games_df["home_team_id"] = games_df["home_team_id"].map(team_int_map)
    games_df["away_team_id"] = games_df["away_team_id"].map(team_int_map)
    stats_df["team_id"] = stats_df["team_id"].map(team_int_map)
    stats_df["opponent_id"] = stats_df["opponent_id"].map(team_int_map)

    team_names = {"61": "Georgia", "87": "Notre Dame", "194": "Ohio State", "333": "Alabama"}
    talent = {"Georgia": 1003.67, "Notre Dame": 953.0}
    adv = {
        "Georgia": {
            "success_rate": 0.519,
            "success_rate_allowed": 0.354,
            "ppa_per_play": 0.355,
            "ppa_per_play_allowed": -0.005,
            "havoc_rate": 0.181,
            "stuff_rate": 0.140,
            "def_stuff_rate": 0.176,
            "line_yards": 3.39,
            "power_success": 0.839,
        },
        "Notre Dame": {
            "success_rate": 0.509,
            "success_rate_allowed": 0.357,
            "ppa_per_play": 0.345,
            "ppa_per_play_allowed": -0.047,
            "havoc_rate": 0.206,
            "stuff_rate": 0.147,
            "def_stuff_rate": 0.222,
            "line_yards": 3.22,
            "power_success": 0.789,
        },
    }

    rankings = fit_power_rankings(
        games_df,
        stats_df,
        team_names=team_names,
        talent_scores=talent,
        advanced_metrics=adv,
    )

    p61 = rankings.get_team(61)
    p87 = rankings.get_team(87)

    assert p61.team_name == "Georgia"
    assert p61.talent_score == 1003.67
    assert p61.to_dict()["talent_score"] == 1003.7
    assert p61.success_rate == 0.519
    assert p61.ppa_per_play == 0.355
    assert p61.havoc_rate == 0.181
    assert p61.stuff_rate == 0.140
    assert p61.line_yards == 3.39
    assert p61.power_success == 0.839

    assert p87.team_name == "Notre Dame"
    assert p87.talent_score == 953.0
    assert p87.success_rate == 0.509
    assert p87.havoc_rate == 0.206


def test_postseason_effective_week_recency_and_movement():
    from cfb_power.power_ranking import _compute_effective_weeks

    games, stats = make_sample_season_data(teams=4, weeks=4, seed=9)
    games["season_type"] = "regular"

    # Add a completed postseason bowl game labeled week=1 in December
    bowl_gid = int(games["game_id"].max()) + 1
    bowl_game = pd.DataFrame(
        [
            {
                "game_id": bowl_gid,
                "season": 2026,
                "week": 1,
                "game_date": "2026-12-28T20:00:00Z",
                "home_team_id": "TEAM_04",
                "away_team_id": "TEAM_01",
                "home_score": 45,
                "away_score": 10,
                "neutral_site": True,
                "completed": True,
                "season_type": "postseason",
            }
        ]
    )
    bowl_stats = pd.DataFrame(
        [
            {
                "game_id": bowl_gid,
                "team_id": "TEAM_04",
                "opponent_id": "TEAM_01",
                "is_home": True,
                "points": 45,
                "points_allowed": 10,
                "total_yards": 500,
                "offensive_plays": 70,
                "passing_yards": 300,
                "rushing_yards": 200,
                "turnovers": 0,
                "takeaways": 3,
                "third_down_attempts": 12,
                "third_down_conversions": 8,
                "red_zone_attempts": 5,
                "red_zone_touchdowns": 4,
                "penalties": 3,
                "penalty_yards": 25,
                "time_of_possession_seconds": 1950,
            },
            {
                "game_id": bowl_gid,
                "team_id": "TEAM_01",
                "opponent_id": "TEAM_04",
                "is_home": False,
                "points": 10,
                "points_allowed": 45,
                "total_yards": 220,
                "offensive_plays": 55,
                "passing_yards": 150,
                "rushing_yards": 70,
                "turnovers": 3,
                "takeaways": 0,
                "third_down_attempts": 12,
                "third_down_conversions": 3,
                "red_zone_attempts": 2,
                "red_zone_touchdowns": 1,
                "penalties": 6,
                "penalty_yards": 55,
                "time_of_possession_seconds": 1650,
            },
        ]
    )
    combined_games = pd.concat([games, bowl_game], ignore_index=True)
    combined_stats = pd.concat([stats, bowl_stats], ignore_index=True)

    eff_weeks = _compute_effective_weeks(combined_games)
    # Postseason game week=1 must sort AFTER regular season week=4 (eff_week > 4)
    assert eff_weeks.iloc[-1] > 4.0

    # Movement should compare postseason against regular season (not against week 1!)
    reg_only = fit_power_rankings(games, stats, calculate_movement=False)
    with_bowl = fit_power_rankings(combined_games, combined_stats)
    assert with_bowl.get_team("TEAM_04").previous_rank == reg_only.get_team("TEAM_04").rank


def test_matchup_matrix_and_bracket_simulation():
    games, stats = make_sample_season_data(teams=12, weeks=6, seed=7)
    rankings = fit_power_rankings(games, stats)
    top12 = rankings.to_dataframe().head(12)["team_id"].tolist()

    # 12-team CFP bracket simulation
    cfp = rankings.simulate_bracket(top12, first_round_home=True)
    assert len(cfp) == 12
    assert cfp["prob_champion"].sum() == pytest.approx(1.0, abs=1e-3)
    assert cfp["prob_championship"].sum() == pytest.approx(2.0, abs=1e-3)
    assert cfp["prob_semifinals"].sum() == pytest.approx(4.0, abs=1e-3)
    # Top 4 seeds have a bye, so P(Quarterfinals) == 1.0
    assert (cfp.iloc[:4]["prob_quarterfinals"] == 1.0).all()

    # Roster opt-out penalty lowers champion probability
    cfp_penalized = rankings.simulate_bracket(
        top12, first_round_home=True, roster_adjustments={top12[0]: -10.0}
    )
    assert (
        cfp_penalized.loc[cfp_penalized["seed"] == 1, "prob_champion"].iloc[0]
        < cfp.loc[cfp["seed"] == 1, "prob_champion"].iloc[0]
    )

    # 4-team bracket
    b4 = rankings.simulate_bracket(top12[:4])
    assert len(b4) == 4
    assert b4["prob_champion"].sum() == pytest.approx(1.0, abs=1e-3)

    # Pairwise matrix
    matrix = rankings.matchup_matrix(top12[:4], neutral_site=True)
    assert len(matrix) == 16
    row_12 = matrix[(matrix["team_a_id"] == top12[0]) & (matrix["team_b_id"] == top12[1])].iloc[0]
    row_21 = matrix[(matrix["team_a_id"] == top12[1]) & (matrix["team_b_id"] == top12[0])].iloc[0]
    assert row_12["win_probability"] + row_21["win_probability"] == pytest.approx(1.0, abs=1e-3)
