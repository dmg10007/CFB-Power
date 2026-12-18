"""Opponent-adjusted Power Rankings, statistical profiling, and head-to-head comparison engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt
from typing import Any

import numpy as np
import pandas as pd

from .model import _normal_cdf
from .schemas import PREDICTION_COLUMNS
from .validation import validate_games, validate_team_game_stats

DEFAULT_HOME_ADVANTAGE = 2.5
DEFAULT_LEAGUE_POINTS = 27.0
DEFAULT_MARGIN_STD = 14.0
DEFAULT_RECENCY_DECAY = 0.94
DEFAULT_PRIOR_WEIGHT = 3.0


@dataclass
class TeamPowerProfile:
    """Complete power rating and statistical efficiency profile for a team."""

    team_id: str | int
    team_name: str | None = None
    rank: int = 0
    previous_rank: int | None = None
    rank_change: int | None = None
    is_new: bool = False
    tier: str = "Average"
    power_rating: float = 0.0
    offensive_rating: float = 0.0
    defensive_rating: float = 0.0
    strength_of_schedule: float = 0.0
    recent_form_rating: float = 0.0
    prior_rating: float = 0.0
    games_played: int = 0
    wins: int = 0
    losses: int = 0
    ties: int = 0

    # Efficiency statistics
    yards_per_play: float = 0.0
    yards_per_play_allowed: float = 0.0
    passing_yards_per_play: float = 0.0
    rushing_yards_per_play: float = 0.0
    third_down_rate: float = 0.0
    third_down_rate_allowed: float = 0.0
    red_zone_td_rate: float = 0.0
    red_zone_td_rate_allowed: float = 0.0
    turnovers_pg: float = 0.0
    takeaways_pg: float = 0.0
    turnover_margin_pg: float = 0.0
    penalties_pg: float = 0.0
    penalty_yards_pg: float = 0.0
    time_of_possession_sec: float = 0.0

    # Conference & advanced efficiency metrics
    conference: str = "FBS"
    success_rate: float = 0.0
    success_rate_allowed: float = 0.0
    ppa_per_play: float = 0.0
    ppa_per_play_allowed: float = 0.0
    explosiveness: float = 0.0
    havoc_rate: float = 0.0

    # Roster talent & trench efficiency metrics
    talent_score: float = 0.0
    returning_production: float = 0.0
    stuff_rate: float = 0.0
    def_stuff_rate: float = 0.0
    line_yards: float = 0.0
    power_success: float = 0.0
    standard_downs_sr: float = 0.0
    passing_downs_sr: float = 0.0
    standard_downs_sr_allowed: float = 0.0
    passing_downs_sr_allowed: float = 0.0

    def __post_init__(self) -> None:
        if (
            self.rank_change is None
            and self.previous_rank is not None
            and self.previous_rank > 0
            and self.rank > 0
        ):
            self.rank_change = self.previous_rank - self.rank

    @property
    def movement(self) -> str:
        """Display indicator of rank movement since last week (e.g. '▲ 2', '▼ 3', '—', 'NEW')."""
        if self.is_new:
            return "NEW"
        if self.rank_change is not None:
            if self.rank_change > 0:
                return f"▲ {self.rank_change}"
            if self.rank_change < 0:
                return f"▼ {abs(self.rank_change)}"
            return "—"
        if self.previous_rank is not None and self.previous_rank > 0 and self.rank > 0:
            diff = self.previous_rank - self.rank
            if diff > 0:
                return f"▲ {diff}"
            if diff < 0:
                return f"▼ {abs(diff)}"
            return "—"
        return "—"

    @property
    def movement_indicator(self) -> str:
        """Alias for movement property."""
        return self.movement

    @property
    def record(self) -> str:
        if self.ties > 0:
            return f"{self.wins}-{self.losses}-{self.ties}"
        return f"{self.wins}-{self.losses}"

    @property
    def display_name(self) -> str:
        return self.team_name if self.team_name else str(self.team_id)

    @property
    def time_of_possession_min(self) -> float:
        return round(self.time_of_possession_sec / 60.0, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "movement": self.movement,
            "previous_rank": self.previous_rank,
            "rank_change": self.rank_change if self.rank_change is not None else 0,
            "team_id": self.team_id,
            "team_name": self.display_name,
            "conference": self.conference,
            "tier": self.tier,
            "record": self.record,
            "power_rating": round(self.power_rating, 2),
            "offensive_rating": round(self.offensive_rating, 2),
            "defensive_rating": round(self.defensive_rating, 2),
            "strength_of_schedule": round(self.strength_of_schedule, 2),
            "recent_form_rating": round(self.recent_form_rating, 2),
            "games_played": self.games_played,
            "yards_per_play": round(self.yards_per_play, 2),
            "yards_per_play_allowed": round(self.yards_per_play_allowed, 2),
            "passing_yards_per_play": round(self.passing_yards_per_play, 2),
            "rushing_yards_per_play": round(self.rushing_yards_per_play, 2),
            "third_down_rate": round(self.third_down_rate, 3),
            "third_down_rate_allowed": round(self.third_down_rate_allowed, 3),
            "red_zone_td_rate": round(self.red_zone_td_rate, 3),
            "red_zone_td_rate_allowed": round(self.red_zone_td_rate_allowed, 3),
            "turnover_margin_pg": round(self.turnover_margin_pg, 2),
            "penalties_pg": round(self.penalties_pg, 1),
            "penalty_yards_pg": round(self.penalty_yards_pg, 1),
            "time_of_possession_min": round(self.time_of_possession_sec / 60.0, 1),
            "success_rate": round(self.success_rate, 3),
            "success_rate_allowed": round(self.success_rate_allowed, 3),
            "ppa_per_play": round(self.ppa_per_play, 3),
            "ppa_per_play_allowed": round(self.ppa_per_play_allowed, 3),
            "explosiveness": round(self.explosiveness, 3),
            "havoc_rate": round(self.havoc_rate, 3),
            "talent_score": round(self.talent_score, 1),
            "returning_production": round(self.returning_production, 3),
            "stuff_rate": round(self.stuff_rate, 3),
            "def_stuff_rate": round(self.def_stuff_rate, 3),
            "line_yards": round(self.line_yards, 2),
            "power_success": round(self.power_success, 3),
            "standard_downs_sr": round(self.standard_downs_sr, 3),
            "passing_downs_sr": round(self.passing_downs_sr, 3),
            "standard_downs_sr_allowed": round(self.standard_downs_sr_allowed, 3),
            "passing_downs_sr_allowed": round(self.passing_downs_sr_allowed, 3),
        }


@dataclass
class MatchupComparison:
    """Head-to-head comparison and projection between two teams."""

    team_a: TeamPowerProfile
    team_b: TeamPowerProfile
    neutral_site: bool
    home_team: str | int | None
    team_a_expected_points: float
    team_b_expected_points: float
    projected_spread: float  # Positive favors Team A, negative favors Team B
    projected_total: float
    team_a_win_probability: float
    team_b_win_probability: float
    team_a_score_low: float
    team_a_score_high: float
    team_b_score_low: float
    team_b_score_high: float
    confidence_tier: str
    edge_summary: list[str] = field(default_factory=list)
    trench_edge_a: float = 0.0
    trench_edge_b: float = 0.0
    weather_advisory: str | None = None
    stat_comparison: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def favored_team(self) -> str:
        if abs(self.projected_spread) < 0.2:
            return "Even / Pick'em"
        if self.projected_spread > 0:
            return f"{self.team_a.display_name} -{abs(self.projected_spread):.1f}"
        return f"{self.team_b.display_name} -{abs(self.projected_spread):.1f}"

    @property
    def favored_team_name(self) -> str:
        if abs(self.projected_spread) < 0.2:
            return "Even / Pick'em"
        return self.team_a.display_name if self.projected_spread > 0 else self.team_b.display_name

    @property
    def team_a_profile(self) -> TeamPowerProfile:
        return self.team_a

    @property
    def team_b_profile(self) -> TeamPowerProfile:
        return self.team_b


@dataclass
class PowerRankings:
    """Collection of power-ranked teams with comparison and forecast tools."""

    season: int
    teams: dict[str | int, TeamPowerProfile]
    home_advantage: float = DEFAULT_HOME_ADVANTAGE
    league_points: float = DEFAULT_LEAGUE_POINTS
    margin_std: float = DEFAULT_MARGIN_STD
    team_conferences: dict[str | int, str] = field(default_factory=dict)

    def get_team(self, team_id: str | int, allow_fallback: bool = True) -> TeamPowerProfile:
        if team_id in self.teams:
            return self.teams[team_id]
        # Match by string representation or display name
        for team in self.teams.values():
            if str(team.team_id) == str(team_id) or (
                team.team_name and team.team_name.lower() == str(team_id).lower()
            ):
                return team
        if allow_fallback:
            return TeamPowerProfile(
                team_id=team_id,
                team_name=str(team_id),
                rank=len(self.teams) + 1,
                tier="Average",
                power_rating=0.0,
                offensive_rating=0.0,
                defensive_rating=0.0,
                strength_of_schedule=0.0,
            )
        raise KeyError(f"Team '{team_id}' not found in power rankings.")

    def to_dataframe(self) -> pd.DataFrame:
        """Convert all team profiles to a sorted pandas DataFrame."""
        rows = [profile.to_dict() for profile in self.teams.values()]
        return pd.DataFrame(rows).sort_values("rank").reset_index(drop=True)

    def conference_rankings(self) -> pd.DataFrame:
        """Compute aggregate conference ratings and rankings."""
        df = self.to_dataframe()
        if "conference" not in df.columns or df.empty:
            return pd.DataFrame()
        grouped = df.groupby("conference")
        conf_rows = []
        for conf, g in grouped:
            if not conf or conf == "Unknown":
                continue
            top_row = g.sort_values("power_rating", ascending=False).iloc[0]
            conf_rows.append(
                {
                    "conference": str(conf),
                    "teams_count": len(g),
                    "avg_rating": round(float(g["power_rating"].mean()), 2),
                    "median_rating": round(float(g["power_rating"].median()), 2),
                    "avg_offense": round(float(g["offensive_rating"].mean()), 2),
                    "avg_defense": round(float(g["defensive_rating"].mean()), 2),
                    "top_team": str(top_row["team_name"]),
                    "top_team_rating": round(float(top_row["power_rating"]), 2),
                }
            )
        conf_df = pd.DataFrame(conf_rows)
        if not conf_df.empty:
            conf_df = conf_df.sort_values("avg_rating", ascending=False).reset_index(drop=True)
            conf_df.insert(0, "rank", range(1, len(conf_df) + 1))
        return conf_df

    def compare_teams(
        self,
        team_a_id: str | int,
        team_b_id: str | int,
        neutral_site: bool = False,
        home_team: str | int | None = None,
        roster_adjustments: dict[str | int, float] | None = None,
        team_a_adj: float = 0.0,
        team_b_adj: float = 0.0,
        weather: dict[str, Any] | None = None,
    ) -> MatchupComparison:
        """Compare any two teams and forecast score, spread, and statistical edges."""
        team_a = self.get_team(team_a_id)
        team_b = self.get_team(team_b_id)

        # Determine home-field bonus
        hfa_a = 0.0
        hfa_b = 0.0
        if not neutral_site:
            if home_team is not None:
                if str(home_team) == str(team_a.team_id) or home_team == team_a.display_name:
                    hfa_a = self.home_advantage
                elif str(home_team) == str(team_b.team_id) or home_team == team_b.display_name:
                    hfa_b = self.home_advantage
            else:
                # Default: Team A is considered home if home_team not specified and not neutral
                hfa_a = self.home_advantage

        # Apply optional player / QB / roster availability adjustments
        adj_a = team_a_adj + (roster_adjustments or {}).get(
            team_a.team_id, (roster_adjustments or {}).get(str(team_a.team_id), 0.0)
        )
        adj_b = team_b_adj + (roster_adjustments or {}).get(
            team_b.team_id, (roster_adjustments or {}).get(str(team_b.team_id), 0.0)
        )

        # Environmental & weather adjustments
        weather_advisory = None
        weather_pts_adj = 0.0
        if weather:
            indoors = bool(weather.get("gameIndoors") or weather.get("game_indoors"))
            wind = (
                weather.get("windSpeed")
                if weather.get("windSpeed") is not None
                else weather.get("wind_speed")
            )
            cond = str(weather.get("weatherCondition") or weather.get("weather_condition") or "")

            if indoors:
                weather_pts_adj += 1.0  # +2.0 total points in controlled dome
            elif wind is not None and float(wind) >= 15.0:
                w_val = float(wind)
                w_penalty = min(6.0, (w_val - 15.0) * 0.3)
                weather_pts_adj -= w_penalty / 2.0
                weather_advisory = f"High wind ({w_val:.0f} mph) projected to suppress game total by {w_penalty:.1f} pts"
            elif any(w_word in cond.lower() for w_word in ("rain", "snow", "shower")):
                weather_pts_adj -= 1.2
                weather_advisory = f"{cond} projected to slow tempo and suppress total by 2.4 pts"

        # Expected scores: League baseline + team offense - opponent defense + HFA/adjustments
        exp_a = max(
            3.0,
            round(
                self.league_points
                + team_a.offensive_rating
                - team_b.defensive_rating
                + (hfa_a - hfa_b) / 2.0
                + adj_a
                + weather_pts_adj,
                1,
            ),
        )
        exp_b = max(
            3.0,
            round(
                self.league_points
                + team_b.offensive_rating
                - team_a.defensive_rating
                + (hfa_b - hfa_a) / 2.0
                + adj_b
                + weather_pts_adj,
                1,
            ),
        )

        projected_spread = round((exp_a - exp_b), 1)
        projected_total = round((exp_a + exp_b), 1)

        z = projected_spread / self.margin_std
        win_prob_a = float(np.clip(_normal_cdf(np.array([z]))[0], 0.01, 0.99))
        win_prob_b = float(np.clip(1.0 - win_prob_a, 0.01, 0.99))

        band = self.margin_std / sqrt(2.0)
        score_low_a = max(0.0, round(exp_a - band, 1))
        score_high_a = round(exp_a + band, 1)
        score_low_b = max(0.0, round(exp_b - band, 1))
        score_high_b = round(exp_b + band, 1)

        prob_diff = abs(win_prob_a - 0.5) * 2
        confidence_tier = "High" if prob_diff >= 0.35 else "Medium" if prob_diff >= 0.15 else "Low"

        # Edge analysis
        edges: list[str] = []
        if team_a.power_rating > team_b.power_rating + 5.0:
            edges.append(
                f"Overall Rating: {team_a.display_name} (+{team_a.power_rating - team_b.power_rating:.1f} pts)"
            )
        elif team_b.power_rating > team_a.power_rating + 5.0:
            edges.append(
                f"Overall Rating: {team_b.display_name} (+{team_b.power_rating - team_a.power_rating:.1f} pts)"
            )

        # Yards per play differential
        ypp_diff_a = team_a.yards_per_play - team_b.yards_per_play_allowed
        ypp_diff_b = team_b.yards_per_play - team_a.yards_per_play_allowed
        if ypp_diff_a > 0.6:
            edges.append(
                f"Offensive Efficiency: {team_a.display_name} gains {team_a.yards_per_play:.2f} YPP vs {team_b.display_name} defense allowing {team_b.yards_per_play_allowed:.2f}"
            )
        if ypp_diff_b > 0.6:
            edges.append(
                f"Offensive Efficiency: {team_b.display_name} gains {team_b.yards_per_play:.2f} YPP vs {team_a.display_name} defense allowing {team_a.yards_per_play_allowed:.2f}"
            )

        # Third down conversion edge
        if team_a.third_down_rate > team_b.third_down_rate_allowed + 0.08:
            edges.append(
                f"3rd Down: {team_a.display_name} converts {team_a.third_down_rate:.1%} vs {team_b.display_name} allowing {team_b.third_down_rate_allowed:.1%}"
            )
        if team_b.third_down_rate > team_a.third_down_rate_allowed + 0.08:
            edges.append(
                f"3rd Down: {team_b.display_name} converts {team_b.third_down_rate:.1%} vs {team_a.display_name} allowing {team_a.third_down_rate_allowed:.1%}"
            )

        # Turnover edge
        to_diff = team_a.turnover_margin_pg - team_b.turnover_margin_pg
        if to_diff >= 0.7:
            edges.append(
                f"Turnover Margin: {team_a.display_name} ({team_a.turnover_margin_pg:+.1f}/gm) vs {team_b.display_name} ({team_b.turnover_margin_pg:+.1f}/gm)"
            )
        elif to_diff <= -0.7:
            edges.append(
                f"Turnover Margin: {team_b.display_name} ({team_b.turnover_margin_pg:+.1f}/gm) vs {team_a.display_name} ({team_a.turnover_margin_pg:+.1f}/gm)"
            )

        # Advanced Efficiency & Havoc edges
        if team_a.success_rate > 0 and team_b.success_rate_allowed > 0:
            if team_a.success_rate > team_b.success_rate_allowed + 0.04:
                edges.append(
                    f"Success Rate: {team_a.display_name} ({team_a.success_rate:.1%}) vs {team_b.display_name} defense ({team_b.success_rate_allowed:.1%})"
                )
            elif team_b.success_rate > team_a.success_rate_allowed + 0.04:
                edges.append(
                    f"Success Rate: {team_b.display_name} ({team_b.success_rate:.1%}) vs {team_a.display_name} defense ({team_a.success_rate_allowed:.1%})"
                )

        if team_a.havoc_rate >= 0.15 and team_a.havoc_rate > team_b.havoc_rate + 0.03:
            edges.append(
                f"Disruptive Havoc: {team_a.display_name} defense generates {team_a.havoc_rate:.1%} havoc"
            )
        elif team_b.havoc_rate >= 0.15 and team_b.havoc_rate > team_a.havoc_rate + 0.03:
            edges.append(
                f"Disruptive Havoc: {team_b.display_name} defense generates {team_b.havoc_rate:.1%} havoc"
            )

        # Trench & situational edges
        trench_edge_a = round(team_a.line_yards - (team_b.def_stuff_rate * 5.0), 2)
        trench_edge_b = round(team_b.line_yards - (team_a.def_stuff_rate * 5.0), 2)
        if team_a.def_stuff_rate >= 0.25 and (team_b.line_yards == 0.0 or team_b.line_yards <= 2.6):
            edges.append(
                f"Trench Advantage: {team_a.display_name} front ({team_a.def_stuff_rate:.1%} stuff rate) vs {team_b.display_name} offensive line ({team_b.line_yards:.2f} line yds)"
            )
        elif team_b.def_stuff_rate >= 0.25 and (
            team_a.line_yards == 0.0 or team_a.line_yards <= 2.6
        ):
            edges.append(
                f"Trench Advantage: {team_b.display_name} front ({team_b.def_stuff_rate:.1%} stuff rate) vs {team_a.display_name} offensive line ({team_a.line_yards:.2f} line yds)"
            )

        if team_a.passing_downs_sr > 0 and team_b.passing_downs_sr_allowed > 0:
            if team_a.passing_downs_sr > team_b.passing_downs_sr_allowed + 0.08:
                edges.append(
                    f"Passing Downs Edge: {team_a.display_name} converts {team_a.passing_downs_sr:.1%} on passing downs vs {team_b.display_name} defense ({team_b.passing_downs_sr_allowed:.1%})"
                )
            elif team_b.passing_downs_sr > team_a.passing_downs_sr_allowed + 0.08:
                edges.append(
                    f"Passing Downs Edge: {team_b.display_name} converts {team_b.passing_downs_sr:.1%} on passing downs vs {team_a.display_name} defense ({team_a.passing_downs_sr_allowed:.1%})"
                )

        if weather_advisory:
            edges.append(f"Environment: {weather_advisory}")

        # Build side-by-side comparison table
        rows: list[dict[str, Any]] = [
            {
                "Metric": "Power Rank",
                team_a.display_name: f"#{team_a.rank} ({team_a.movement})",
                team_b.display_name: f"#{team_b.rank} ({team_b.movement})",
            },
            {
                "Metric": "Conference",
                team_a.display_name: team_a.conference,
                team_b.display_name: team_b.conference,
            },
            {
                "Metric": "Power Rating (Net pts)",
                team_a.display_name: f"{team_a.power_rating:+.1f}",
                team_b.display_name: f"{team_b.power_rating:+.1f}",
            },
            {
                "Metric": "Tier",
                team_a.display_name: team_a.tier,
                team_b.display_name: team_b.tier,
            },
            {
                "Metric": "Record",
                team_a.display_name: team_a.record,
                team_b.display_name: team_b.record,
            },
        ]

        if team_a.talent_score > 0 or team_b.talent_score > 0:
            rows.append(
                {
                    "Metric": "Roster Talent Composite",
                    team_a.display_name: f"{team_a.talent_score:.1f}",
                    team_b.display_name: f"{team_b.talent_score:.1f}",
                }
            )

        rows.extend(
            [
                {
                    "Metric": "Offensive Rating",
                    team_a.display_name: f"{team_a.offensive_rating:+.1f}",
                    team_b.display_name: f"{team_b.offensive_rating:+.1f}",
                },
                {
                    "Metric": "Defensive Rating",
                    team_a.display_name: f"{team_a.defensive_rating:+.1f}",
                    team_b.display_name: f"{team_b.defensive_rating:+.1f}",
                },
                {
                    "Metric": "Strength of Schedule",
                    team_a.display_name: f"{team_a.strength_of_schedule:+.1f}",
                    team_b.display_name: f"{team_b.strength_of_schedule:+.1f}",
                },
                {
                    "Metric": "Recent Form Rating",
                    team_a.display_name: f"{team_a.recent_form_rating:+.1f}",
                    team_b.display_name: f"{team_b.recent_form_rating:+.1f}",
                },
                {
                    "Metric": "Yards / Play (Off / Def)",
                    team_a.display_name: f"{team_a.yards_per_play:.2f} / {team_a.yards_per_play_allowed:.2f}",
                    team_b.display_name: f"{team_b.yards_per_play:.2f} / {team_b.yards_per_play_allowed:.2f}",
                },
                {
                    "Metric": "Pass Yds / Play",
                    team_a.display_name: f"{team_a.passing_yards_per_play:.2f}",
                    team_b.display_name: f"{team_b.passing_yards_per_play:.2f}",
                },
                {
                    "Metric": "Rush Yds / Play",
                    team_a.display_name: f"{team_a.rushing_yards_per_play:.2f}",
                    team_b.display_name: f"{team_b.rushing_yards_per_play:.2f}",
                },
                {
                    "Metric": "3rd Down % (Off / Def)",
                    team_a.display_name: f"{team_a.third_down_rate:.1%} / {team_a.third_down_rate_allowed:.1%}",
                    team_b.display_name: f"{team_b.third_down_rate:.1%} / {team_b.third_down_rate_allowed:.1%}",
                },
                {
                    "Metric": "Red Zone TD % (Off / Def)",
                    team_a.display_name: f"{team_a.red_zone_td_rate:.1%} / {team_a.red_zone_td_rate_allowed:.1%}",
                    team_b.display_name: f"{team_b.red_zone_td_rate:.1%} / {team_b.red_zone_td_rate_allowed:.1%}",
                },
                {
                    "Metric": "Turnover Margin / Game",
                    team_a.display_name: f"{team_a.turnover_margin_pg:+.2f}",
                    team_b.display_name: f"{team_b.turnover_margin_pg:+.2f}",
                },
                {
                    "Metric": "Penalties / Penalty Yds",
                    team_a.display_name: f"{team_a.penalties_pg:.1f} / {team_a.penalty_yards_pg:.0f} yds",
                    team_b.display_name: f"{team_b.penalties_pg:.1f} / {team_b.penalty_yards_pg:.0f} yds",
                },
                {
                    "Metric": "Time of Possession",
                    team_a.display_name: f"{int(team_a.time_of_possession_sec // 60)}:{int(team_a.time_of_possession_sec % 60):02d}",
                    team_b.display_name: f"{int(team_b.time_of_possession_sec // 60)}:{int(team_b.time_of_possession_sec % 60):02d}",
                },
            ]
        )

        # Add advanced efficiency rows if metrics are available
        if (
            team_a.success_rate > 0
            or team_b.success_rate > 0
            or team_a.ppa_per_play != 0
            or team_b.ppa_per_play != 0
        ):
            rows.extend(
                [
                    {
                        "Metric": "Success Rate % (Off / Def)",
                        team_a.display_name: f"{team_a.success_rate:.1%} / {team_a.success_rate_allowed:.1%}",
                        team_b.display_name: f"{team_b.success_rate:.1%} / {team_b.success_rate_allowed:.1%}",
                    },
                    {
                        "Metric": "EPA / PPA per Play (Off / Def)",
                        team_a.display_name: f"{team_a.ppa_per_play:+.3f} / {team_a.ppa_per_play_allowed:+.3f}",
                        team_b.display_name: f"{team_b.ppa_per_play:+.3f} / {team_b.ppa_per_play_allowed:+.3f}",
                    },
                    {
                        "Metric": "Explosiveness",
                        team_a.display_name: f"{team_a.explosiveness:.2f}",
                        team_b.display_name: f"{team_b.explosiveness:.2f}",
                    },
                    {
                        "Metric": "Havoc Rate",
                        team_a.display_name: f"{team_a.havoc_rate:.1%}",
                        team_b.display_name: f"{team_b.havoc_rate:.1%}",
                    },
                ]
            )

        if (
            team_a.line_yards > 0
            or team_b.line_yards > 0
            or team_a.def_stuff_rate > 0
            or team_b.def_stuff_rate > 0
        ):
            rows.extend(
                [
                    {
                        "Metric": "Line Yards / Defensive Stuff Rate",
                        team_a.display_name: f"{team_a.line_yards:.2f} yds / {team_a.def_stuff_rate:.1%}",
                        team_b.display_name: f"{team_b.line_yards:.2f} yds / {team_b.def_stuff_rate:.1%}",
                    },
                    {
                        "Metric": "Power Success Rate",
                        team_a.display_name: f"{team_a.power_success:.1%}",
                        team_b.display_name: f"{team_b.power_success:.1%}",
                    },
                ]
            )

        stat_table = pd.DataFrame(rows)

        return MatchupComparison(
            team_a=team_a,
            team_b=team_b,
            neutral_site=neutral_site,
            home_team=home_team,
            team_a_expected_points=exp_a,
            team_b_expected_points=exp_b,
            projected_spread=projected_spread,
            projected_total=projected_total,
            team_a_win_probability=win_prob_a,
            team_b_win_probability=win_prob_b,
            team_a_score_low=score_low_a,
            team_a_score_high=score_high_a,
            team_b_score_low=score_low_b,
            team_b_score_high=score_high_b,
            confidence_tier=confidence_tier,
            edge_summary=edges,
            stat_comparison=stat_table,
            trench_edge_a=trench_edge_a,
            trench_edge_b=trench_edge_b,
            weather_advisory=weather_advisory,
        )

    def predict_slate(
        self,
        fixtures: pd.DataFrame,
        roster_adjustments: dict[str | int, float] | None = None,
        model_version: str = "v1.2.0-power-rankings",
    ) -> pd.DataFrame:
        """Generate full predictions for a DataFrame of fixtures."""
        predictions: list[dict] = []
        for _, row in fixtures.iterrows():
            home_id = row["home_team_id"]
            away_id = row["away_team_id"]
            neutral = bool(row.get("neutral_site", False))

            try:
                comp = self.compare_teams(
                    team_a_id=home_id,
                    team_b_id=away_id,
                    neutral_site=neutral,
                    home_team=home_id,
                    roster_adjustments=roster_adjustments,
                )
                exp_home = comp.team_a_expected_points
                exp_away = comp.team_b_expected_points
                spread_home = comp.projected_spread
                total = comp.projected_total
                win_prob_home = comp.team_a_win_probability
                home_low = comp.team_a_score_low
                home_high = comp.team_a_score_high
                away_low = comp.team_b_score_low
                away_high = comp.team_b_score_high
                tier = comp.confidence_tier
            except KeyError:
                # If either team lacks history, fall back to league mean
                exp_home = self.league_points + (self.home_advantage / 2 if not neutral else 0.0)
                exp_away = self.league_points - (self.home_advantage / 2 if not neutral else 0.0)
                spread_home = exp_home - exp_away
                total = exp_home + exp_away
                win_prob_home = float(_normal_cdf(np.array([spread_home / self.margin_std]))[0])
                band = self.margin_std / sqrt(2.0)
                home_low, home_high = max(0.0, exp_home - band), exp_home + band
                away_low, away_high = max(0.0, exp_away - band), exp_away + band
                tier = "Low"

            record = {
                "game_id": row["game_id"],
                "season": row.get("season", self.season),
                "week": row.get("week", 1),
                "game_date": row.get("game_date", ""),
                "away_team_id": away_id,
                "home_team_id": home_id,
                "away_expected_points": round(exp_away, 1),
                "home_expected_points": round(exp_home, 1),
                "projected_spread_home": round(spread_home, 1),
                "projected_total": round(total, 1),
                "home_win_probability": round(win_prob_home, 4),
                "away_score_low": round(away_low, 1),
                "away_score_high": round(away_high, 1),
                "home_score_low": round(home_low, 1),
                "home_score_high": round(home_high, 1),
                "confidence_tier": tier,
                "model_version": model_version,
            }
            predictions.append(record)

        result_df = pd.DataFrame(predictions)
        # Ensure exact PREDICTION_COLUMNS ordering
        for col in PREDICTION_COLUMNS:
            if col not in result_df.columns:
                result_df[col] = np.nan
        return result_df[PREDICTION_COLUMNS]

    def matchup_matrix(
        self,
        team_ids: list[str | int],
        neutral_site: bool = True,
        roster_adjustments: dict[str | int, float] | None = None,
    ) -> pd.DataFrame:
        """Compute pairwise projected margins and win probabilities for postseason analysis."""
        profiles = [self.get_team(tid, allow_fallback=False) for tid in team_ids]
        rows: list[dict[str, Any]] = []
        for team_a in profiles:
            for team_b in profiles:
                if team_a.team_id == team_b.team_id:
                    rows.append(
                        {
                            "team_a_id": team_a.team_id,
                            "team_a": team_a.display_name,
                            "team_b_id": team_b.team_id,
                            "team_b": team_b.display_name,
                            "projected_spread": 0.0,
                            "projected_total": 0.0,
                            "win_probability": 0.5,
                        }
                    )
                    continue
                comp = self.compare_teams(
                    team_a.team_id,
                    team_b.team_id,
                    neutral_site=neutral_site,
                    home_team=None if neutral_site else team_a.team_id,
                    roster_adjustments=roster_adjustments,
                )
                rows.append(
                    {
                        "team_a_id": team_a.team_id,
                        "team_a": team_a.display_name,
                        "team_b_id": team_b.team_id,
                        "team_b": team_b.display_name,
                        "projected_spread": comp.projected_spread,
                        "projected_total": comp.projected_total,
                        "win_probability": round(comp.team_a_win_probability, 4),
                    }
                )
        return pd.DataFrame(rows)

    def simulate_bracket(
        self,
        seeds: list[str | int],
        first_round_home: bool = True,
        roster_adjustments: dict[str | int, float] | None = None,
    ) -> pd.DataFrame:
        """Analytically compute round-by-round advancement probabilities for a 4, 8, 12, or 16-team bracket."""
        n_teams = len(seeds)
        if n_teams not in (4, 8, 12, 16):
            raise ValueError("Bracket simulation supports 4, 8, 12, or 16 seeded teams.")
        profiles = [self.get_team(tid, allow_fallback=False) for tid in seeds]
        if len({p.team_id for p in profiles}) != n_teams:
            raise ValueError("Bracket seeds must contain unique teams.")

        prob_cache: dict[tuple[str | int, str | int, bool], float] = {}

        def _win_prob(team_a_id: str | int, team_b_id: str | int, a_is_home: bool) -> float:
            key = (team_a_id, team_b_id, a_is_home)
            if key not in prob_cache:
                comp = self.compare_teams(
                    team_a_id,
                    team_b_id,
                    neutral_site=not a_is_home,
                    home_team=team_a_id if a_is_home else None,
                    roster_adjustments=roster_adjustments,
                )
                prob_cache[key] = comp.team_a_win_probability
            return prob_cache[key]

        def _play_match(
            dist_a: dict[int, float], dist_b: dict[int, float], first_is_home: bool = False
        ) -> dict[int, float]:
            winner_dist: dict[int, float] = {}
            for idx_a, p_a in dist_a.items():
                for idx_b, p_b in dist_b.items():
                    pair_p = p_a * p_b
                    if pair_p == 0.0:
                        continue
                    win_a = _win_prob(
                        profiles[idx_a].team_id, profiles[idx_b].team_id, first_is_home
                    )
                    winner_dist[idx_a] = winner_dist.get(idx_a, 0.0) + pair_p * win_a
                    winner_dist[idx_b] = winner_dist.get(idx_b, 0.0) + pair_p * (1.0 - win_a)
            return winner_dist

        round_probs: dict[str, dict[int, float]] = {}

        if n_teams == 12:
            # Official 12-team CFP bracket: top 4 receive first-round byes
            r1_5_12 = _play_match({4: 1.0}, {11: 1.0}, first_is_home=first_round_home)
            r1_8_9 = _play_match({7: 1.0}, {8: 1.0}, first_is_home=first_round_home)
            r1_6_11 = _play_match({5: 1.0}, {10: 1.0}, first_is_home=first_round_home)
            r1_7_10 = _play_match({6: 1.0}, {9: 1.0}, first_is_home=first_round_home)

            qf_reach: dict[int, float] = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}
            for dist in (r1_5_12, r1_8_9, r1_6_11, r1_7_10):
                for idx, val in dist.items():
                    qf_reach[idx] = val
            round_probs["Quarterfinals"] = qf_reach

            qf_1 = _play_match({0: 1.0}, r1_8_9, first_is_home=False)
            qf_4 = _play_match({3: 1.0}, r1_5_12, first_is_home=False)
            qf_3 = _play_match({2: 1.0}, r1_6_11, first_is_home=False)
            qf_2 = _play_match({1: 1.0}, r1_7_10, first_is_home=False)

            sf_reach: dict[int, float] = {}
            for dist in (qf_1, qf_4, qf_3, qf_2):
                for idx, val in dist.items():
                    sf_reach[idx] = val
            round_probs["Semifinals"] = sf_reach

            sf_top = _play_match(qf_1, qf_4, first_is_home=False)
            sf_bot = _play_match(qf_2, qf_3, first_is_home=False)

            champ_reach: dict[int, float] = {}
            for dist in (sf_top, sf_bot):
                for idx, val in dist.items():
                    champ_reach[idx] = val
            round_probs["Championship"] = champ_reach

            title_dist = _play_match(sf_top, sf_bot, first_is_home=False)
            round_probs["Champion"] = title_dist
        else:
            # Standard power-of-2 bracket (4, 8, 16)
            def _seed_order(size: int) -> list[int]:
                order = [0, 1]
                while len(order) < size:
                    nxt_size = len(order) * 2
                    order = [x for pair in ((s, nxt_size - 1 - s) for s in order) for x in pair]
                return order

            current = [{idx: 1.0} for idx in _seed_order(n_teams)]
            round_idx = 0
            round_labels = {
                16: ["Quarterfinals", "Semifinals", "Championship", "Champion"],
                8: ["Semifinals", "Championship", "Champion"],
                4: ["Championship", "Champion"],
            }[n_teams]
            while len(current) > 1:
                next_round = []
                use_home = first_round_home and round_idx == 0 and n_teams >= 8
                for i in range(0, len(current), 2):
                    # Higher seed (smaller index) gets home if campus first round
                    a_dist, b_dist = current[i], current[i + 1]
                    a_seed = min(a_dist.keys())
                    b_seed = min(b_dist.keys())
                    if a_seed <= b_seed:
                        next_round.append(_play_match(a_dist, b_dist, first_is_home=use_home))
                    else:
                        next_round.append(_play_match(b_dist, a_dist, first_is_home=use_home))
                label = round_labels[round_idx]
                merged_dist: dict[int, float] = {}
                for dist in next_round:
                    for idx, val in dist.items():
                        merged_dist[idx] = val
                round_probs[label] = merged_dist
                current = next_round
                round_idx += 1

        rows = []
        for seed_idx, prof in enumerate(profiles):
            row: dict[str, Any] = {
                "seed": seed_idx + 1,
                "team_id": prof.team_id,
                "team_name": prof.display_name,
                "power_rank": prof.rank,
                "power_rating": round(prof.power_rating, 2),
            }
            for label, dist in round_probs.items():
                col_name = f"prob_{label.lower()}"
                row[col_name] = round(dist.get(seed_idx, 0.0), 4)
            rows.append(row)
        return pd.DataFrame(rows)


def _compute_effective_weeks(games: pd.DataFrame) -> pd.Series:
    """Compute chronological effective week across regular and postseason games.

    Regular-season games keep their integer week unchanged. When postseason games are
    present in a season, they are placed chronologically after the regular season using
    their date offset (so bowl/CFP rounds in Dec/Jan never wrap back to week 1 weights).
    """
    eff = games["week"].astype(float).copy()
    if "season_type" not in games.columns:
        return eff
    season_types = games["season_type"].astype(str).str.lower()
    if not (season_types == "postseason").any():
        return eff

    for season_val in games["season"].unique():
        s_mask = games["season"] == season_val
        post_mask = s_mask & (season_types == "postseason")
        if not post_mask.any():
            continue
        reg_mask = s_mask & (season_types != "postseason")
        reg_max = float(games.loc[reg_mask, "week"].max()) if reg_mask.any() else 0.0
        post_dates = pd.to_datetime(games.loc[post_mask, "game_date"], utc=True)
        post_start = post_dates.min()
        date_weeks = 1.0 + np.floor((post_dates - post_start).dt.total_seconds() / (7.0 * 86400.0))
        post_weeks = games.loc[post_mask, "week"].astype(float)
        eff.loc[post_mask] = reg_max + np.maximum(post_weeks, date_weeks)
    return eff


def _assign_tier(rating: float) -> str:
    if rating >= 14.0:
        return "Tier 1: Elite"
    if rating >= 7.0:
        return "Tier 2: Contender"
    if rating >= 1.0:
        return "Tier 3: Above Average"
    if rating >= -5.0:
        return "Tier 4: Average"
    if rating >= -12.0:
        return "Tier 5: Below Average"
    return "Tier 6: Rebuilding"


def fit_power_rankings(
    games: pd.DataFrame,
    stats: pd.DataFrame,
    team_names: dict[str | int, str] | None = None,
    team_conferences: dict[str | int, str] | None = None,
    conference_weight: float = 0.15,
    advanced_metrics: dict[str | int, dict[str, float]]
    | pd.DataFrame
    | list[dict[str, Any]]
    | None = None,
    priors: dict[str | int, float] | None = None,
    talent_scores: dict[str | int, float] | None = None,
    returning_production: dict[str | int, float] | None = None,
    home_advantage: float = DEFAULT_HOME_ADVANTAGE,
    recency_decay: float = DEFAULT_RECENCY_DECAY,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
    iterations: int = 15,
    previous_ranks: dict[str | int, int] | PowerRankings | None = None,
    calculate_movement: bool = True,
    margin_std: float | None = None,
) -> PowerRankings:
    """Compute opponent-adjusted offensive, defensive, and net power ratings."""
    games = validate_games(games)
    stats = validate_team_game_stats(stats, games)

    done = games["completed"].astype(bool)
    completed_games = games[done].copy()
    if completed_games.empty:
        raise ValueError("Cannot fit power rankings without completed games.")

    completed_games["_eff_week"] = _compute_effective_weeks(completed_games)
    season = int(completed_games["season"].max())
    season_games = completed_games[completed_games["season"] == season]
    max_eff_week = float(season_games["_eff_week"].max())

    # Resolve previous period rankings for movement calculation
    resolved_prev_ranks: dict[str | int, int] = {}
    if previous_ranks is not None:
        if isinstance(previous_ranks, PowerRankings):
            resolved_prev_ranks = {tid: prof.rank for tid, prof in previous_ranks.teams.items()}
        elif isinstance(previous_ranks, dict):
            resolved_prev_ranks = dict(previous_ranks)
    elif calculate_movement:
        prev_games = completed_games[
            (completed_games["season"] < season)
            | (
                (completed_games["season"] == season)
                & (completed_games["_eff_week"] < max_eff_week)
            )
        ].copy()
        if not prev_games.empty:
            prev_game_ids = set(prev_games["game_id"])
            prev_stats = stats[stats["game_id"].isin(prev_game_ids)].copy()
            try:
                prev_rankings = fit_power_rankings(
                    games=prev_games,
                    stats=prev_stats,
                    team_names=team_names,
                    team_conferences=team_conferences,
                    conference_weight=conference_weight,
                    advanced_metrics=advanced_metrics,
                    priors=priors,
                    talent_scores=talent_scores,
                    returning_production=returning_production,
                    home_advantage=home_advantage,
                    recency_decay=recency_decay,
                    prior_weight=prior_weight,
                    iterations=iterations,
                    calculate_movement=False,
                    margin_std=margin_std,
                )
                resolved_prev_ranks = {tid: prof.rank for tid, prof in prev_rankings.teams.items()}
            except Exception:
                resolved_prev_ranks = {}

    # Resolve conference mappings
    team_conf_map: dict[str | int, str] = {}
    if team_conferences:
        team_conf_map.update(team_conferences)
    else:
        try:
            from .team_names import resolve_team_conferences

            team_conf_map = resolve_team_conferences()
        except Exception:
            team_conf_map = {}

    def _resolve_name(tid: str | int) -> str | None:
        if not team_names:
            return None
        val = team_names.get(tid)
        if val is not None:
            return val
        val = team_names.get(str(tid))
        if val is not None:
            return val
        if isinstance(tid, str) and tid.isdigit():
            return team_names.get(int(tid))
        return None

    def _team_conf(tid: str | int) -> str:
        name = _resolve_name(tid)
        return (
            team_conf_map.get(tid)
            or team_conf_map.get(str(tid))
            or (name and team_conf_map.get(name))
            or "FBS"
        )

    # Resolve advanced metrics lookup
    adv_lookup: dict[str | int, dict[str, float]] = {}
    if advanced_metrics is not None:
        if isinstance(advanced_metrics, (pd.DataFrame, list)):
            try:
                from .ingestion.cfbd_advanced import aggregate_advanced_metrics

                adv_lookup = aggregate_advanced_metrics(advanced_metrics)
            except Exception:
                adv_lookup = {}
        elif isinstance(advanced_metrics, dict):
            adv_lookup = advanced_metrics

    # Build per-team box game records
    merged = stats.merge(
        completed_games[["game_id", "season", "week", "_eff_week", "neutral_site", "game_date"]],
        on="game_id",
        how="inner",
    )

    all_teams = sorted(set(merged["team_id"].unique()))

    # Calculate league points per game and margin standard deviation
    league_points = float(merged["points"].mean())
    margins = completed_games["home_score"] - completed_games["away_score"]
    computed_margin_std = (
        max(float(margins.std(ddof=1)), 8.0) if len(margins) > 1 else DEFAULT_MARGIN_STD
    )
    margin_std = max(float(margin_std), 8.0) if margin_std is not None else computed_margin_std

    # Pre-calculate game weights using chronological effective week recency decay
    merged["recency_weight"] = recency_decay ** (max_eff_week - merged["_eff_week"]).clip(lower=0.0)
    merged["recent_form_weight"] = 0.78 ** (max_eff_week - merged["_eff_week"]).clip(lower=0.0)

    # Pre-index team and opponent records for fast O(1) retrieval
    team_games_map: dict[str | int, pd.DataFrame] = {
        tid: sub for tid, sub in merged.groupby("team_id")
    }
    opp_games_map: dict[str | int, pd.DataFrame] = {
        oid: sub for oid, sub in merged.groupby("opponent_id")
    }

    # Compile basic win/loss/tie and statistical efficiency metrics for each team
    stat_profiles: dict[str | int, dict[str, Any]] = {}
    for team_id in all_teams:
        team_rows = team_games_map.get(team_id)
        if team_rows is None or team_rows.empty:
            continue
        n_games = len(team_rows)

        wins = int((team_rows["points"] > team_rows["points_allowed"]).sum())
        losses = int((team_rows["points"] < team_rows["points_allowed"]).sum())
        ties = int((team_rows["points"] == team_rows["points_allowed"]).sum())

        tot_plays = float(team_rows["offensive_plays"].sum())
        tot_yds = float(team_rows["total_yards"].sum())
        tot_pass = float(team_rows["passing_yards"].sum())
        tot_rush = float(team_rows["rushing_yards"].sum())

        tot_3rd_att = float(team_rows["third_down_attempts"].sum())
        tot_3rd_conv = float(team_rows["third_down_conversions"].sum())

        tot_rz_att = float(team_rows["red_zone_attempts"].sum())
        tot_rz_td = float(team_rows["red_zone_touchdowns"].sum())

        tot_to = float(team_rows["turnovers"].sum())
        tot_tak = float(team_rows["takeaways"].sum())

        tot_pen = float(team_rows["penalties"].sum())
        tot_pen_yds = float(team_rows["penalty_yards"].sum())
        tot_top = float(team_rows["time_of_possession_seconds"].sum())

        # Opponent stats allowed
        opp_candidates = opp_games_map.get(team_id)
        if opp_candidates is not None and not opp_candidates.empty:
            team_game_ids = set(team_rows["game_id"])
            opp_games = opp_candidates[opp_candidates["game_id"].isin(team_game_ids)]
        else:
            opp_games = pd.DataFrame()

        opp_plays = float(opp_games["offensive_plays"].sum()) if not opp_games.empty else 0.0
        opp_yds = float(opp_games["total_yards"].sum()) if not opp_games.empty else 0.0
        opp_3rd_att = float(opp_games["third_down_attempts"].sum()) if not opp_games.empty else 0.0
        opp_3rd_conv = (
            float(opp_games["third_down_conversions"].sum()) if not opp_games.empty else 0.0
        )
        opp_rz_att = float(opp_games["red_zone_attempts"].sum()) if not opp_games.empty else 0.0
        opp_rz_td = float(opp_games["red_zone_touchdowns"].sum()) if not opp_games.empty else 0.0

        stat_profiles[team_id] = {
            "games_played": n_games,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "yards_per_play": tot_yds / tot_plays if tot_plays > 0 else 0.0,
            "yards_per_play_allowed": opp_yds / opp_plays if opp_plays > 0 else 0.0,
            "passing_yards_per_play": tot_pass / tot_plays if tot_plays > 0 else 0.0,
            "rushing_yards_per_play": tot_rush / tot_plays if tot_plays > 0 else 0.0,
            "third_down_rate": tot_3rd_conv / tot_3rd_att if tot_3rd_att > 0 else 0.0,
            "third_down_rate_allowed": opp_3rd_conv / opp_3rd_att if opp_3rd_att > 0 else 0.0,
            "red_zone_td_rate": tot_rz_td / tot_rz_att if tot_rz_att > 0 else 0.0,
            "red_zone_td_rate_allowed": opp_rz_td / opp_rz_att if opp_rz_att > 0 else 0.0,
            "turnovers_pg": tot_to / n_games,
            "takeaways_pg": tot_tak / n_games,
            "turnover_margin_pg": (tot_tak - tot_to) / n_games,
            "penalties_pg": tot_pen / n_games,
            "penalty_yards_pg": tot_pen_yds / n_games,
            "time_of_possession_sec": tot_top / n_games,
        }

    # Initialize ratings
    # Base prior from talent, returning production, or manual priors if provided
    team_priors: dict[str | int, float] = {}
    valid_talents = (
        [float(v) for v in talent_scores.values() if v is not None] if talent_scores else []
    )
    avg_talent = float(np.mean(valid_talents)) if valid_talents else 600.0

    valid_rets = (
        [float(v) for v in returning_production.values() if v is not None]
        if returning_production
        else []
    )
    avg_ret = float(np.mean(valid_rets)) if valid_rets else 0.55

    for team_id in all_teams:
        team_name = _resolve_name(team_id)
        prior_val = 0.0
        if priors:
            p_val = priors.get(team_id)
            if p_val is None:
                p_val = priors.get(str(team_id))
            if p_val is None and team_name:
                p_val = priors.get(team_name)
            if p_val is not None:
                prior_val = float(p_val)
        else:
            if talent_scores:
                t_score = talent_scores.get(team_id)
                if t_score is None:
                    t_score = talent_scores.get(str(team_id))
                if t_score is None and team_name:
                    t_score = talent_scores.get(team_name)
                if t_score is not None:
                    prior_val += (float(t_score) - avg_talent) * 0.045

            if returning_production:
                r_score = returning_production.get(team_id)
                if r_score is None:
                    r_score = returning_production.get(str(team_id))
                if r_score is None and team_name:
                    r_score = returning_production.get(team_name)
                if r_score is not None:
                    prior_val += (float(r_score) - avg_ret) * 12.0

        team_priors[team_id] = prior_val

    # Initialize offensive and defensive ratings
    off_ratings = {team: team_priors[team] / 2.0 for team in all_teams}
    def_ratings = {team: team_priors[team] / 2.0 for team in all_teams}

    # Iterative Opponent Adjustment Solver
    # Points = League_Mean + Offense_Team - Defense_Opponent + HFA
    ridge_lambda = 4.0

    # Pre-extract numpy matrices for each team to avoid repeated DataFrame slicing inside solver loop
    team_solver_data: dict[
        str | int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[Any], float]
    ] = {}
    for team in all_teams:
        rows = team_games_map.get(team)
        if rows is None or len(rows) == 0:
            continue
        weights = rows["recency_weight"].to_numpy()
        pts = rows["points"].to_numpy()
        pts_allowed = rows["points_allowed"].to_numpy()
        is_neutral = rows["neutral_site"].astype(bool).to_numpy()
        is_home = rows["is_home"].astype(bool).to_numpy()
        hfa_term = np.where(
            is_neutral, 0.0, np.where(is_home, home_advantage / 2.0, -home_advantage / 2.0)
        )
        opps = rows["opponent_id"].tolist()
        denom = float(np.sum(weights) + ridge_lambda)
        team_solver_data[team] = (weights, pts, pts_allowed, hfa_term, opps, denom)

    for _ in range(iterations):
        new_off = {}
        new_def = {}
        for team in all_teams:
            solver_entry = team_solver_data.get(team)
            if solver_entry is None:
                new_off[team] = off_ratings[team]
                new_def[team] = def_ratings[team]
                continue

            weights, pts, pts_allowed, hfa_term, opps, denom = solver_entry
            opp_def = np.array([def_ratings.get(opp, 0.0) for opp in opps])
            opp_off = np.array([off_ratings.get(opp, 0.0) for opp in opps])

            # Offense: how much above (League + HFA - Opp_Def) did team score?
            off_numer = np.sum(weights * (pts - (league_points + hfa_term) + opp_def))
            # Defense: how much below (League - HFA + Opp_Off) did team allow?
            def_numer = np.sum(weights * ((league_points - hfa_term) - pts_allowed + opp_off))

            new_off[team] = float(off_numer / denom)
            new_def[team] = float(def_numer / denom)

        # Center ratings to keep league mean consistent
        avg_off = float(np.mean(list(new_off.values())))
        avg_def = float(np.mean(list(new_def.values())))
        off_ratings = {k: v - avg_off for k, v in new_off.items()}
        def_ratings = {k: v - avg_def for k, v in new_def.items()}

    # Calculate raw conference ratings from converged ratings
    conf_teams: dict[str, list[str | int]] = {}
    for team in all_teams:
        c = _team_conf(team)
        conf_teams.setdefault(c, []).append(team)

    conf_mean_rating: dict[str, float] = {}
    for c, c_tids in conf_teams.items():
        ratings = [off_ratings[t] + def_ratings[t] for t in c_tids]
        conf_mean_rating[c] = float(np.mean(ratings)) if ratings else 0.0

    # Calculate baseline advanced metrics across all teams for centering
    all_adv = [
        adv_lookup.get(t)
        or adv_lookup.get(str(t))
        or (adv_lookup.get(_resolve_name(t)) if _resolve_name(t) else None)
        for t in all_teams
    ]
    valid_ppa = [
        float(a["ppa_per_play"])
        for a in all_adv
        if isinstance(a, dict) and "ppa_per_play" in a and a["ppa_per_play"] != 0.0
    ]
    valid_ppa_opp = [
        float(a["ppa_per_play_allowed"])
        for a in all_adv
        if isinstance(a, dict) and "ppa_per_play_allowed" in a and a["ppa_per_play_allowed"] != 0.0
    ]
    valid_sr = [
        float(a["success_rate"])
        for a in all_adv
        if isinstance(a, dict) and "success_rate" in a and a["success_rate"] != 0.0
    ]
    valid_sr_opp = [
        float(a["success_rate_allowed"])
        for a in all_adv
        if isinstance(a, dict) and "success_rate_allowed" in a and a["success_rate_allowed"] != 0.0
    ]

    avg_ppa = float(np.mean(valid_ppa)) if valid_ppa else 0.15
    avg_ppa_opp = float(np.mean(valid_ppa_opp)) if valid_ppa_opp else 0.15
    avg_sr = float(np.mean(valid_sr)) if valid_sr else 0.40
    avg_sr_opp = float(np.mean(valid_sr_opp)) if valid_sr_opp else 0.40

    # Apply Bayesian prior shrinkage with conference strength weighting
    final_power: dict[str | int, float] = {}
    final_off: dict[str | int, float] = {}
    final_def: dict[str | int, float] = {}
    for team in all_teams:
        n = stat_profiles.get(team, {}).get("games_played", 0)
        p_base = team_priors.get(team, 0.0)
        c = _team_conf(team)
        conf_prior = conf_mean_rating.get(c, 0.0)

        # Conference weighting: blend team talent prior with conference baseline
        if conference_weight > 0.0 and len(conf_teams) > 1:
            effective_prior = (1.0 - conference_weight) * p_base + conference_weight * conf_prior
        else:
            effective_prior = p_base

        denom = n + prior_weight
        raw_off = (n * off_ratings[team] + (prior_weight * effective_prior / 2.0)) / denom
        raw_def = (n * def_ratings[team] + (prior_weight * effective_prior / 2.0)) / denom

        team_name = _resolve_name(team)
        adv = (
            adv_lookup.get(team)
            or adv_lookup.get(str(team))
            or (team_name and adv_lookup.get(team_name))
            or {}
        )
        if adv and ("ppa_per_play" in adv or "success_rate" in adv):
            team_ppa = float(adv.get("ppa_per_play", avg_ppa))
            team_ppa_opp = float(adv.get("ppa_per_play_allowed", avg_ppa_opp))
            team_sr = float(adv.get("success_rate", avg_sr))
            team_sr_opp = float(adv.get("success_rate_allowed", avg_sr_opp))

            ppa_off = (team_ppa - avg_ppa) * 65.0
            ppa_def = (avg_ppa_opp - team_ppa_opp) * 65.0
            sr_off = (team_sr - avg_sr) * 70.0
            sr_def = (avg_sr_opp - team_sr_opp) * 70.0

            # Option A Blended Power Rating: 50% score margin, 35% EPA/PPA, 15% Success Rate
            final_off[team] = float(0.50 * raw_off + 0.35 * ppa_off + 0.15 * sr_off)
            final_def[team] = float(0.50 * raw_def + 0.35 * ppa_def + 0.15 * sr_def)
        else:
            final_off[team] = float(raw_off)
            final_def[team] = float(raw_def)

        final_power[team] = float(final_off[team] + final_def[team])

    # Calculate Strength of Schedule (SOS)
    sos_dict: dict[str | int, float] = {}
    for team in all_teams:
        rows = team_games_map.get(team)
        if rows is not None and len(rows) > 0:
            opp_ratings = [final_power.get(opp, 0.0) for opp in rows["opponent_id"]]
            sos_dict[team] = float(np.mean(opp_ratings))
        else:
            sos_dict[team] = 0.0

    # Calculate Recent Form Rating (higher decay on recent 3-4 games)
    recent_form: dict[str | int, float] = {}
    for team in all_teams:
        rows = team_games_map.get(team)
        if rows is not None and len(rows) > 0:
            recent_weights = rows["recent_form_weight"].to_numpy()
            margin = (rows["points"] - rows["points_allowed"]).to_numpy()
            hfa_offset = np.where(
                rows["neutral_site"].astype(bool),
                0.0,
                np.where(rows["is_home"].astype(bool), home_advantage, -home_advantage),
            )
            adj_margin = margin - hfa_offset
            opp_ratings = np.array([final_power.get(opp, 0.0) for opp in rows["opponent_id"]])
            form_numer = np.sum(recent_weights * (adj_margin + opp_ratings))
            form_denom = np.sum(recent_weights)
            recent_form[team] = (
                float(form_numer / form_denom) if form_denom > 0 else final_power[team]
            )
        else:
            recent_form[team] = final_power[team]

    # Sort teams by power rating and build profiles
    sorted_teams = sorted(all_teams, key=lambda t: final_power[t], reverse=True)
    profiles: dict[str | int, TeamPowerProfile] = {}
    has_prev_data = bool(resolved_prev_ranks)

    for rank, team in enumerate(sorted_teams, start=1):
        pr = final_power[team]
        stats_dict = stat_profiles.get(team, {})
        team_name = _resolve_name(team)
        adv_entry = (
            adv_lookup.get(team)
            or adv_lookup.get(str(team))
            or (team_name and adv_lookup.get(team_name))
            or {}
        )

        prev_rank = resolved_prev_ranks.get(team)
        if prev_rank is None and str(team) in resolved_prev_ranks:
            prev_rank = resolved_prev_ranks[str(team)]
        if prev_rank is None and isinstance(team, str) and team.isdigit():
            prev_rank = resolved_prev_ranks.get(int(team))
        if prev_rank is None and team_name and team_name in resolved_prev_ranks:
            prev_rank = resolved_prev_ranks.get(team_name)

        is_new = has_prev_data and (prev_rank is None)
        rank_change = (prev_rank - rank) if prev_rank is not None else None

        t_val = 0.0
        if talent_scores:
            t_raw = (
                talent_scores.get(team)
                or talent_scores.get(str(team))
                or (team_name and talent_scores.get(team_name))
            )
            if t_raw is not None:
                t_val = float(t_raw)

        ret_val = 0.0
        if returning_production:
            ret_raw = (
                returning_production.get(team)
                or returning_production.get(str(team))
                or (team_name and returning_production.get(team_name))
            )
            if ret_raw is not None:
                ret_val = float(ret_raw)

        profiles[team] = TeamPowerProfile(
            team_id=team,
            team_name=team_name,
            rank=rank,
            previous_rank=prev_rank,
            rank_change=rank_change,
            is_new=is_new,
            conference=_team_conf(team),
            tier=_assign_tier(pr),
            power_rating=pr,
            offensive_rating=final_off[team],
            defensive_rating=final_def[team],
            strength_of_schedule=sos_dict[team],
            recent_form_rating=recent_form[team],
            prior_rating=team_priors[team],
            games_played=stats_dict.get("games_played", 0),
            wins=stats_dict.get("wins", 0),
            losses=stats_dict.get("losses", 0),
            ties=stats_dict.get("ties", 0),
            yards_per_play=stats_dict.get("yards_per_play", 0.0),
            yards_per_play_allowed=stats_dict.get("yards_per_play_allowed", 0.0),
            passing_yards_per_play=stats_dict.get("passing_yards_per_play", 0.0),
            rushing_yards_per_play=stats_dict.get("rushing_yards_per_play", 0.0),
            third_down_rate=stats_dict.get("third_down_rate", 0.0),
            third_down_rate_allowed=stats_dict.get("third_down_rate_allowed", 0.0),
            red_zone_td_rate=stats_dict.get("red_zone_td_rate", 0.0),
            red_zone_td_rate_allowed=stats_dict.get("red_zone_td_rate_allowed", 0.0),
            turnovers_pg=stats_dict.get("turnovers_pg", 0.0),
            takeaways_pg=stats_dict.get("takeaways_pg", 0.0),
            turnover_margin_pg=stats_dict.get("turnover_margin_pg", 0.0),
            penalties_pg=stats_dict.get("penalties_pg", 0.0),
            penalty_yards_pg=stats_dict.get("penalty_yards_pg", 0.0),
            time_of_possession_sec=stats_dict.get("time_of_possession_sec", 0.0),
            success_rate=adv_entry.get("success_rate", 0.0),
            success_rate_allowed=adv_entry.get("success_rate_allowed", 0.0),
            ppa_per_play=adv_entry.get("ppa_per_play", 0.0),
            ppa_per_play_allowed=adv_entry.get("ppa_per_play_allowed", 0.0),
            explosiveness=adv_entry.get("explosiveness", 0.0),
            havoc_rate=adv_entry.get("havoc_rate", 0.0),
            talent_score=t_val,
            returning_production=ret_val,
            stuff_rate=adv_entry.get("stuff_rate", 0.0),
            def_stuff_rate=adv_entry.get("def_stuff_rate", 0.0),
            line_yards=adv_entry.get("line_yards", 0.0),
            power_success=adv_entry.get("power_success", 0.0),
            standard_downs_sr=adv_entry.get("standard_downs_sr", 0.0),
            passing_downs_sr=adv_entry.get("passing_downs_sr", 0.0),
            standard_downs_sr_allowed=adv_entry.get("standard_downs_sr_allowed", 0.0),
            passing_downs_sr_allowed=adv_entry.get("passing_downs_sr_allowed", 0.0),
        )

    return PowerRankings(
        season=season,
        teams=profiles,
        home_advantage=home_advantage,
        league_points=league_points,
        margin_std=margin_std,
        team_conferences={t: _team_conf(t) for t in all_teams},
    )
