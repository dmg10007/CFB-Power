"""Normalize CFBD bulk advanced game statistics payloads into flat team-game records."""

from __future__ import annotations

from typing import Any

import pandas as pd


def normalize_bulk_advanced(payload: list[dict[str, Any]]) -> pd.DataFrame:
    """Normalize raw `/stats/game/advanced` records into a flat DataFrame.

    Each row represents one team's offensive and defensive advanced efficiency in a game.
    """
    if not isinstance(payload, list):
        raise ValueError("Payload must be a list of game advanced stat objects")

    rows: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        game_id = item.get("gameId")
        team = item.get("team")
        opp = item.get("opponent")
        season = item.get("season")
        week = item.get("week")
        if not game_id or not team:
            continue

        off = item.get("offense") or {}
        deff = item.get("defense") or {}

        off_std = off.get("standardDowns") or {}
        off_pass_d = off.get("passingDowns") or {}
        off_rush = off.get("rushingPlays") or {}
        off_pass = off.get("passingPlays") or {}

        def_std = deff.get("standardDowns") or {}
        def_pass_d = deff.get("passingDowns") or {}
        def_rush = deff.get("rushingPlays") or {}
        def_pass = deff.get("passingPlays") or {}

        row: dict[str, Any] = {
            "game_id": int(game_id),
            "season": int(season) if season is not None else None,
            "week": int(week) if week is not None else None,
            "team": str(team),
            "opponent": str(opp) if opp else None,
            # Offense counts
            "off_plays": off.get("plays"),
            "off_drives": off.get("drives"),
            # Offense efficiency
            "off_ppa": off.get("ppa"),
            "off_total_ppa": off.get("totalPPA"),
            "off_success_rate": off.get("successRate"),
            "off_explosiveness": off.get("explosiveness"),
            "off_power_success": off.get("powerSuccess"),
            "off_stuff_rate": off.get("stuffRate"),
            "off_line_yards": off.get("lineYards"),
            "off_second_level_yards": off.get("secondLevelYards"),
            "off_open_field_yards": off.get("openFieldYards"),
            # Offense situational
            "off_standard_downs_sr": off_std.get("successRate"),
            "off_standard_downs_ppa": off_std.get("ppa"),
            "off_passing_downs_sr": off_pass_d.get("successRate"),
            "off_passing_downs_ppa": off_pass_d.get("ppa"),
            "off_rushing_sr": off_rush.get("successRate"),
            "off_rushing_ppa": off_rush.get("ppa"),
            "off_passing_sr": off_pass.get("successRate"),
            "off_passing_ppa": off_pass.get("ppa"),
            # Defense counts & efficiency
            "def_plays": deff.get("plays"),
            "def_drives": deff.get("drives"),
            "def_ppa": deff.get("ppa"),
            "def_total_ppa": deff.get("totalPPA"),
            "def_success_rate": deff.get("successRate"),
            "def_explosiveness": deff.get("explosiveness"),
            "def_power_success": deff.get("powerSuccess"),
            "def_stuff_rate": deff.get("stuffRate"),
            "def_line_yards": deff.get("lineYards"),
            "def_second_level_yards": deff.get("secondLevelYards"),
            "def_open_field_yards": deff.get("openFieldYards"),
            # Defense situational
            "def_standard_downs_sr": def_std.get("successRate"),
            "def_standard_downs_ppa": def_std.get("ppa"),
            "def_passing_downs_sr": def_pass_d.get("successRate"),
            "def_passing_downs_ppa": def_pass_d.get("ppa"),
            "def_rushing_sr": def_rush.get("successRate"),
            "def_rushing_ppa": def_rush.get("ppa"),
            "def_passing_sr": def_pass.get("successRate"),
            "def_passing_ppa": def_pass.get("ppa"),
        }
        rows.append(row)

    return pd.DataFrame(rows)


def aggregate_bulk_advanced_metrics(
    records: list[dict[str, Any]] | pd.DataFrame,
) -> dict[str | int, dict[str, float]]:
    """Aggregate game-level bulk advanced records into season-level team efficiency metrics."""
    if isinstance(records, list):
        df = pd.DataFrame(records)
    else:
        df = records.copy()

    if df.empty or "team" not in df.columns:
        return {}

    def _mean_val(grp: pd.DataFrame, col: str) -> float:
        if col in grp and not grp[col].dropna().empty:
            return float(grp[col].dropna().mean())
        return 0.0

    metrics: dict[str | int, dict[str, float]] = {}
    for team, group in df.groupby("team"):
        sr = _mean_val(group, "off_success_rate")
        sr_allowed = _mean_val(group, "def_success_rate")
        ppa = _mean_val(group, "off_ppa")
        ppa_allowed = _mean_val(group, "def_ppa")
        exp = _mean_val(group, "off_explosiveness")
        exp_allowed = _mean_val(group, "def_explosiveness")
        stuff = _mean_val(group, "off_stuff_rate")
        def_stuff = _mean_val(group, "def_stuff_rate")
        line_yds = _mean_val(group, "off_line_yards")
        pwr_succ = _mean_val(group, "off_power_success")
        std_sr = _mean_val(group, "off_standard_downs_sr")
        pass_sr = _mean_val(group, "off_passing_downs_sr")
        std_sr_opp = _mean_val(group, "def_standard_downs_sr")
        pass_sr_opp = _mean_val(group, "def_passing_downs_sr")

        metrics[team] = {
            "success_rate": round(sr, 4),
            "success_rate_allowed": round(sr_allowed, 4),
            "ppa_per_play": round(ppa, 4),
            "ppa_per_play_allowed": round(ppa_allowed, 4),
            "explosiveness": round(exp, 4),
            "explosiveness_allowed": round(exp_allowed, 4),
            "stuff_rate": round(stuff, 4),
            "def_stuff_rate": round(def_stuff, 4),
            "line_yards": round(line_yds, 3),
            "power_success": round(pwr_succ, 4),
            "standard_downs_sr": round(std_sr, 4),
            "passing_downs_sr": round(pass_sr, 4),
            "standard_downs_sr_allowed": round(std_sr_opp, 4),
            "passing_downs_sr_allowed": round(pass_sr_opp, 4),
        }
    return metrics


def parse_season_advanced_stats(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Parse `/stats/season/advanced` payload into team-level metrics including Havoc rate."""
    if not isinstance(records, list):
        return {}

    metrics: dict[str, dict[str, float]] = {}
    for item in records:
        if not isinstance(item, dict):
            continue
        team = item.get("team")
        if not team:
            continue

        off = item.get("offense") if isinstance(item.get("offense"), dict) else {}
        def_ = item.get("defense") if isinstance(item.get("defense"), dict) else {}
        std_off = off.get("standardDowns") if isinstance(off.get("standardDowns"), dict) else {}
        pass_off = off.get("passingDowns") if isinstance(off.get("passingDowns"), dict) else {}
        std_def = def_.get("standardDowns") if isinstance(def_.get("standardDowns"), dict) else {}
        pass_def = def_.get("passingDowns") if isinstance(def_.get("passingDowns"), dict) else {}
        havoc_def = def_.get("havoc") if isinstance(def_.get("havoc"), dict) else {}

        metrics[str(team)] = {
            "success_rate": round(float(off.get("successRate") or 0.0), 4),
            "success_rate_allowed": round(float(def_.get("successRate") or 0.0), 4),
            "ppa_per_play": round(float(off.get("ppa") or 0.0), 4),
            "ppa_per_play_allowed": round(float(def_.get("ppa") or 0.0), 4),
            "explosiveness": round(float(off.get("explosiveness") or 0.0), 4),
            "explosiveness_allowed": round(float(def_.get("explosiveness") or 0.0), 4),
            "stuff_rate": round(float(off.get("stuffRate") or 0.0), 4),
            "def_stuff_rate": round(float(def_.get("stuffRate") or 0.0), 4),
            "line_yards": round(float(off.get("lineYards") or 0.0), 3),
            "power_success": round(float(off.get("powerSuccess") or 0.0), 4),
            "havoc_rate": round(float(havoc_def.get("total") or 0.0), 4),
            "standard_downs_sr": round(float(std_off.get("successRate") or 0.0), 4),
            "passing_downs_sr": round(float(pass_off.get("successRate") or 0.0), 4),
            "standard_downs_sr_allowed": round(float(std_def.get("successRate") or 0.0), 4),
            "passing_downs_sr_allowed": round(float(pass_def.get("successRate") or 0.0), 4),
        }
    return metrics
