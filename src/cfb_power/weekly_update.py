"""Sunday weekly update pipeline: evaluate completed week against actuals, calibrate model, and forecast upcoming slate."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import Paths
from .dataset_workflow import assemble_dataset, discover_snapshots
from .exports import export_all
from .ingestion.cfbd_batch import ingest_cfbd_batch
from .ingestion.cfbd_client import CfbdClient
from .power_ranking import PowerRankings, fit_power_rankings
from .results_report import generate_report
from .revisions import ReviewRequired, assemble_or_review
from .team_names import resolve_team_names
from .upcoming import predict_upcoming


@dataclass
class SundayUpdateResult:
    """Summary of the model evaluation, calibration, rankings, and forecast generation."""

    season: int
    completed_week: int | None = None
    upcoming_week: int | None = None
    mode: str = "weekly"
    completed_season_type: str = "regular"
    upcoming_season_type: str | None = None
    evaluation: dict[str, Any] = field(default_factory=dict)
    calibration: dict[str, Any] = field(default_factory=dict)
    dataset_dir: Path = field(default_factory=Path)
    forecast_dir: Path | None = None
    final_rankings_dir: Path | None = None
    report_dir: Path | None = None
    workbook_path: Path = field(default_factory=Path)
    rankings_count: int = 0
    upcoming_predictions_count: int = 0
    top_teams: list[dict[str, Any]] = field(default_factory=list)
    conference_rankings: list[dict[str, Any]] = field(default_factory=list)


def run_sunday_update(
    data_dir: Path | str,
    season: int,
    completed_week: int | None = None,
    upcoming_week: int | None = None,
    api_key: str | None = None,
    emit: Callable[[str], None] | None = None,
    client: CfbdClient | None = None,
    min_history_games: int = 3,
    offline: bool = False,
    as_of: pd.Timestamp | str | None = None,
    *,
    mode: str = "weekly",
    completed_season_type: str = "regular",
    upcoming_season_type: str | None = None,
) -> SundayUpdateResult:
    """Execute a weekly, final end-of-season, or postseason model update cycle.

    Modes:
    - 'weekly': Ingest completed week + upcoming week, evaluate, calibrate, and forecast next week.
    - 'final': Finalize completed games (regular or postseason), evaluate, calibrate, save final
      Power Rankings and workbook exports without requiring an upcoming week.
    - 'postseason': Non-weekly bowl & CFP mode; ingests the full postseason slate (week=None),
      evaluates completed games, updates Power Rankings, and forecasts all remaining bowl/CFP games.
    """
    if mode not in ("weekly", "final", "postseason"):
        raise ValueError("mode must be 'weekly', 'final', or 'postseason'")
    if completed_season_type not in ("regular", "postseason"):
        raise ValueError("completed_season_type must be 'regular' or 'postseason'")
    if upcoming_season_type is not None and upcoming_season_type not in ("regular", "postseason"):
        raise ValueError("upcoming_season_type must be 'regular' or 'postseason'")

    eff_upcoming_type = (
        upcoming_season_type
        if upcoming_season_type is not None
        else ("postseason" if mode == "postseason" else (None if mode == "final" else "regular"))
    )

    data_path = Path(data_dir)
    paths = Paths(data_dir=data_path)
    paths.ensure()
    logger = emit or (lambda msg: None)

    # 1. Ingestion & Dataset Assembly
    dataset_dir: Path | None = None
    lines_data: list[dict[str, Any]] | None = None
    weather_data: list[dict[str, Any]] | None = None
    talent_scores: dict[str | int, float] | None = None
    returning_production: dict[str | int, float] | None = None
    advanced_metrics: dict[str | int, dict[str, float]] | None = None

    if not offline and (api_key or client):
        if client is None:
            client = CfbdClient(api_key=api_key)  # type: ignore[arg-type]
        try:
            ingested_postseason = False
            if completed_season_type == "postseason" and completed_week is None:
                logger(f"Ingesting postseason results and box scores for Season {season}...")
                ingest_cfbd_batch(
                    season=season,
                    season_type="postseason",
                    week=None,
                    data_dir=data_path,
                    client=client,
                )
                ingested_postseason = True
            elif completed_week is not None:
                logger(
                    f"Ingesting completed {completed_season_type} Week {completed_week} results and box scores..."
                )
                ingest_cfbd_batch(
                    season=season,
                    season_type=completed_season_type,
                    week=completed_week,
                    data_dir=data_path,
                    client=client,
                )

            if eff_upcoming_type == "postseason":
                if not ingested_postseason:
                    logger(
                        f"Ingesting postseason schedule and bowl/CFP box scores for Season {season}..."
                    )
                    ingest_cfbd_batch(
                        season=season,
                        season_type="postseason",
                        week=None,
                        data_dir=data_path,
                        client=client,
                    )
                try:
                    logger(f"Capturing postseason betting market lines for Season {season}...")
                    lines_data = client.get_lines(
                        season=season, week=None, season_type="postseason"
                    )
                except Exception as line_err:
                    logger(f"Note: Betting market lines skipped: {line_err}")
            elif mode == "weekly" and upcoming_week is not None:
                logger(f"Ingesting upcoming Week {upcoming_week} schedule...")
                ingest_cfbd_batch(
                    season=season,
                    season_type="regular",
                    week=upcoming_week,
                    data_dir=data_path,
                    client=client,
                )
                try:
                    logger(f"Capturing betting market lines for Week {upcoming_week}...")
                    lines_data = client.get_lines(
                        season=season, week=upcoming_week, season_type="regular"
                    )
                except Exception as line_err:
                    logger(f"Note: Betting market lines skipped: {line_err}")

            try:
                logger(f"Capturing advanced efficiency stats for Season {season}...")
                season_adv = client.get_season_advanced_stats(season=season)
                if season_adv:
                    from .ingestion.cfbd_bulk_advanced import parse_season_advanced_stats

                    advanced_metrics = parse_season_advanced_stats(season_adv)
                elif completed_week is not None:
                    logger(f"Capturing game advanced stats for Week {completed_week}...")
                    adv_stats = client.get_game_advanced_stats(
                        season=season,
                        week=completed_week,
                        season_type=completed_season_type,
                    )
                    if adv_stats:
                        from .ingestion.cfbd_bulk_advanced import (
                            aggregate_bulk_advanced_metrics,
                            normalize_bulk_advanced,
                        )

                        adv_df = normalize_bulk_advanced(adv_stats)
                        advanced_metrics = aggregate_bulk_advanced_metrics(adv_df)
            except Exception as adv_err:
                logger(f"Note: Advanced efficiency stats skipped: {adv_err}")

            if eff_upcoming_type == "postseason":
                try:
                    logger(f"Capturing postseason weather forecasts for Season {season}...")
                    weather_data = client.get_weather(
                        season=season, week=None, season_type="postseason"
                    )
                except Exception as w_err:
                    logger(f"Note: Weather data skipped: {w_err}")
            elif mode == "weekly" and upcoming_week is not None:
                try:
                    logger(f"Capturing weather forecasts for Week {upcoming_week}...")
                    weather_data = client.get_weather(
                        season=season, week=upcoming_week, season_type="regular"
                    )
                except Exception as w_err:
                    logger(f"Note: Weather data skipped: {w_err}")

            try:
                logger("Capturing team talent composite rankings...")
                talent_data = client.get_talent(season=season)
                if talent_data:
                    talent_scores = {
                        row["team"]: float(row["talent"])
                        for row in talent_data
                        if isinstance(row, dict)
                        and "team" in row
                        and "talent" in row
                        and row["talent"] is not None
                    }
            except Exception as t_err:
                logger(f"Note: Talent data skipped: {t_err}")

            try:
                logger("Capturing returning production metrics...")
                ret_data = client.get_returning_production(season=season)
                if ret_data:
                    returning_production = {
                        row["team"]: float(row["percentPPA"])
                        for row in ret_data
                        if isinstance(row, dict)
                        and "team" in row
                        and "percentPPA" in row
                        and row["percentPPA"] is not None
                    }
            except Exception as r_err:
                logger(f"Note: Returning production skipped: {r_err}")

            logger("Assembling verified dataset snapshots...")
            snapshots = discover_snapshots(data_path)
            try:
                dataset_dir = assemble_or_review(snapshots, data_path)
            except ReviewRequired as rev_err:
                plan = rev_err.plan
                decisions = {}
                for game_id, candidates in plan["conflicts"].items():
                    latest_candidate = max(candidates, key=lambda c: c["captured_at"])
                    decisions[game_id] = latest_candidate["run_id"]
                logger(
                    f"Resolved {len(decisions)} snapshot revision conflicts using latest verified captures..."
                )
                dataset_dir = assemble_dataset(
                    snapshots,
                    data_path,
                    revision_decisions=decisions,
                    review_token=plan["token"],
                )
        except Exception as exc:
            logger(f"⚠️ Live ingestion failed: {exc}")
            datasets_dir = data_path / "datasets"
            candidates = (
                sorted(
                    [
                        d
                        for d in datasets_dir.iterdir()
                        if d.is_dir() and (d / "games.csv").is_file()
                    ],
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if datasets_dir.is_dir()
                else []
            )
            if candidates:
                logger(f"Falling back to existing local dataset: {candidates[0].name}")
                dataset_dir = candidates[0]
            else:
                raise

    if dataset_dir is None:
        # Offline mode: use latest verified dataset or processed data
        datasets_dir = data_path / "datasets"
        candidates = (
            sorted(
                [d for d in datasets_dir.iterdir() if d.is_dir() and (d / "games.csv").is_file()],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if datasets_dir.is_dir()
            else []
        )
        if not candidates:
            raise ValueError("No verified datasets found for Sunday update.")
        dataset_dir = candidates[0]

    # Activate dataset into data/processed/
    games_src = dataset_dir / "games.csv"
    stats_src = dataset_dir / "team_game_stats.csv"
    games_dst = paths.processed_dir / "games.csv"
    stats_dst = paths.processed_dir / "team_game_stats.csv"
    games_dst.write_bytes(games_src.read_bytes())
    stats_dst.write_bytes(stats_src.read_bytes())

    # Sync enrichment files (talent, returning production, advanced metrics)
    if talent_scores:
        try:
            (paths.processed_dir / "team_talent.json").write_text(
                json.dumps(talent_scores, indent=2), encoding="utf-8"
            )
            if dataset_dir:
                (dataset_dir / "team_talent.json").write_text(
                    json.dumps(talent_scores, indent=2), encoding="utf-8"
                )
        except Exception:
            pass
    elif dataset_dir and (dataset_dir / "team_talent.json").is_file():
        try:
            talent_scores = json.loads(
                (dataset_dir / "team_talent.json").read_text(encoding="utf-8")
            )
            (paths.processed_dir / "team_talent.json").write_text(
                json.dumps(talent_scores, indent=2), encoding="utf-8"
            )
        except Exception:
            pass

    if returning_production:
        try:
            (paths.processed_dir / "returning_production.json").write_text(
                json.dumps(returning_production, indent=2), encoding="utf-8"
            )
            if dataset_dir:
                (dataset_dir / "returning_production.json").write_text(
                    json.dumps(returning_production, indent=2), encoding="utf-8"
                )
        except Exception:
            pass
    elif dataset_dir and (dataset_dir / "returning_production.json").is_file():
        try:
            returning_production = json.loads(
                (dataset_dir / "returning_production.json").read_text(encoding="utf-8")
            )
            (paths.processed_dir / "returning_production.json").write_text(
                json.dumps(returning_production, indent=2), encoding="utf-8"
            )
        except Exception:
            pass

    if advanced_metrics:
        try:
            (paths.processed_dir / "advanced_metrics.json").write_text(
                json.dumps(advanced_metrics, indent=2), encoding="utf-8"
            )
            if dataset_dir:
                (dataset_dir / "advanced_metrics.json").write_text(
                    json.dumps(advanced_metrics, indent=2), encoding="utf-8"
                )
        except Exception:
            pass
    elif dataset_dir and (dataset_dir / "advanced_metrics.json").is_file():
        try:
            advanced_metrics = json.loads(
                (dataset_dir / "advanced_metrics.json").read_text(encoding="utf-8")
            )
            (paths.processed_dir / "advanced_metrics.json").write_text(
                json.dumps(advanced_metrics, indent=2), encoding="utf-8"
            )
        except Exception:
            pass

    games_df = pd.read_csv(games_dst)
    stats_df = pd.read_csv(stats_dst)
    team_names = resolve_team_names(data_path)

    # 2. Evaluate Completed Games vs Actual Results
    eval_season_type = (
        "postseason"
        if (
            completed_season_type == "postseason"
            or (mode == "postseason" and completed_week is None)
        )
        else "regular"
    )
    eval_week = completed_week
    report_dir = None
    eval_summary: dict[str, Any] = {}

    if eval_week is not None or eval_season_type == "postseason":
        scope_label = (
            f"Week {eval_week}" if eval_week is not None else f"Season {season} Postseason"
        )
        logger(f"Evaluating model predictions vs actual results for {scope_label}...")

        if client is not None:
            try:
                report_dir = generate_report(
                    data_dir=data_path,
                    season=season,
                    week=eval_week,
                    season_type=eval_season_type,
                    client=client,
                )
                summary_csv = report_dir / "summary.csv"
                if summary_csv.is_file():
                    summary_df = pd.read_csv(summary_csv)
                    all_row = summary_df[summary_df["group"] == "all"]
                    if not all_row.empty:
                        row_data = all_row.iloc[0]
                        eval_summary = {
                            "games_in_scope": int(
                                row_data.get("games_scored", row_data.get("games", 0))
                            ),
                            "scored": int(row_data.get("games_scored", row_data.get("scored", 0))),
                            "winner_accuracy": float(row_data.get("winner_accuracy", 0.0) or 0.0),
                            "margin_mae": float(row_data.get("margin_mae", 0.0) or 0.0),
                            "total_mae": float(row_data.get("total_mae", 0.0) or 0.0),
                            "brier_score": float(row_data.get("brier_score", 0.0) or 0.0),
                        }
            except Exception as exc:
                logger(f"Live results report note: {exc}")

        # Fallback / Local evaluation if live report wasn't generated
        if not eval_summary:
            eval_summary = _evaluate_local_week(
                data_path,
                games_df,
                week=eval_week,
                season=season,
                season_type=eval_season_type,
            )

    # 3. Model Calibration Based on Actual Results
    logger("Calibrating model parameters and updating Power Rankings...")
    calibration = _calibrate_model(games_df, eval_summary)

    # Fit updated Power Rankings incorporating all completed games
    from .dataset_workflow import _run_id, _sha256, _utc, _write_json
    from .team_names import resolve_team_conferences
    from .upcoming import _as_of

    team_confs = resolve_team_conferences(data_path)
    completed_games = games_df[games_df["completed"].astype(bool)].copy()
    rankings: PowerRankings = fit_power_rankings(
        completed_games,
        stats_df,
        team_names=team_names,
        team_conferences=team_confs,
        home_advantage=calibration["calibrated_hfa"],
        margin_std=calibration["margin_std"],
        talent_scores=talent_scores,
        returning_production=returning_production,
        advanced_metrics=advanced_metrics,
    )
    rankings_df = rankings.to_dataframe()
    conf_df = rankings.conference_rankings()

    # Persist rankings CSV to processed/ and a verified rankings run directory
    rankings_df.to_csv(paths.processed_dir / "power_rankings.csv", index=False)
    ds_manifest_path = dataset_dir / "manifest.json"
    dataset_id = dataset_dir.name
    if ds_manifest_path.is_file():
        try:
            dataset_id = json.loads(ds_manifest_path.read_text(encoding="utf-8")).get(
                "dataset_id", dataset_dir.name
            )
        except (OSError, ValueError):
            pass
    final_rankings_dir = data_path / "runs" / dataset_id / ("rankings_" + _run_id())
    final_rankings_dir.mkdir(parents=True, exist_ok=True)
    rankings_df.to_csv(final_rankings_dir / "power_rankings.csv", index=False)
    if not conf_df.empty:
        conf_df.to_csv(final_rankings_dir / "conference_rankings.csv", index=False)
    _write_json(
        final_rankings_dir / "manifest.json",
        {
            "kind": "power_rankings",
            "status": "ready",
            "mode": mode,
            "season": season,
            "created_at_utc": _utc(),
            "dataset_id": dataset_id,
            "calibration": calibration,
            "rankings_count": len(rankings_df),
            "outputs": [
                {
                    "file": "power_rankings.csv",
                    "sha256": _sha256(final_rankings_dir / "power_rankings.csv"),
                }
            ],
        },
    )

    # 4. Generate Upcoming Slate Predictions using Power Rankings (if upcoming games exist)
    moment = _as_of(as_of)
    game_dates = pd.to_datetime(games_df["game_date"], utc=True)
    has_forecastable_upcoming = bool(
        (~games_df["completed"].astype(bool) & (game_dates > moment)).any()
    )

    forecast_dir: Path | None = None
    if has_forecastable_upcoming or (mode == "weekly" and upcoming_week is not None):
        slate_label = (
            "Postseason (Bowls & CFP)"
            if eff_upcoming_type == "postseason" or mode == "postseason"
            else (f"Week {upcoming_week}" if upcoming_week is not None else "Upcoming Slate")
        )
        logger(f"Generating opponent-adjusted Power Rankings forecasts for {slate_label}...")
        forecast_dir = predict_upcoming(
            dataset_dir=dataset_dir,
            data_dir=data_path,
            as_of=as_of,
            min_history_games=min_history_games,
            model="power_rankings",
            lines_data=lines_data,
            talent_scores=talent_scores,
            returning_production=returning_production,
            advanced_metrics=advanced_metrics,
            weather_data=weather_data,
            home_advantage=calibration["calibrated_hfa"],
            margin_std=calibration["margin_std"],
        )
        predictions_df = pd.read_csv(forecast_dir / "predictions.csv")
    else:
        logger(
            "No remaining unplayed games to forecast; publishing final Power Rankings and exports."
        )
        predictions_df = pd.DataFrame(
            columns=[
                "game_id",
                "season_type",
                "game_notes",
                "kickoff_utc",
                "matchup",
                "home_team_id",
                "away_team_id",
                "home_team",
                "away_team",
                "neutral_site",
                "home_expected_points",
                "away_expected_points",
                "projected_spread_home",
                "projected_total",
                "home_win_probability",
                "confidence_tier",
            ]
        )

    # 5. Export Updated Workbook Package
    logger("Exporting updated Excel workbook and summary outputs...")
    historical_df = completed_games.copy()
    performance_df = pd.DataFrame([eval_summary]) if eval_summary else pd.DataFrame()

    export_all(
        predictions=predictions_df,
        team_stats=stats_df,
        historical_results=historical_df,
        performance=performance_df,
        paths=paths,
        power_rankings=rankings_df,
        team_names=team_names,
    )

    top_cols = [
        c
        for c in [
            "rank",
            "movement",
            "previous_rank",
            "rank_change",
            "team_name",
            "power_rating",
            "tier",
        ]
        if c in rankings_df.columns
    ]
    top_teams = rankings_df.head(10)[top_cols].to_dict(orient="records")
    conf_records = conf_df.to_dict(orient="records") if not conf_df.empty else []

    if forecast_dir is not None:
        logger(f"Update complete! New forecasts published to {forecast_dir.name}")
    else:
        logger(f"Final update complete! Power rankings published to {final_rankings_dir.name}")

    return SundayUpdateResult(
        season=season,
        completed_week=completed_week,
        upcoming_week=upcoming_week,
        mode=mode,
        completed_season_type=completed_season_type,
        upcoming_season_type=eff_upcoming_type,
        evaluation=eval_summary,
        calibration=calibration,
        dataset_dir=dataset_dir,
        forecast_dir=forecast_dir,
        final_rankings_dir=final_rankings_dir,
        report_dir=report_dir,
        workbook_path=paths.workbook_xlsx,
        rankings_count=len(rankings_df),
        upcoming_predictions_count=len(predictions_df),
        top_teams=top_teams,
        conference_rankings=conf_records,
    )


def _calibrate_model(games_df: pd.DataFrame, eval_summary: dict[str, Any]) -> dict[str, Any]:
    """Calculate adaptive model calibration updates from season actuals and prediction errors."""
    completed = games_df[games_df["completed"].astype(bool)]
    if completed.empty:
        return {"calibrated_hfa": 2.5, "margin_std": 13.5, "sample_size": 0}

    # 1. Calibrate empirical Home Field Advantage (HFA)
    non_neutral = completed[~completed["neutral_site"].astype(bool)]
    if len(non_neutral) > 0:
        actual_hfa_mean = float((non_neutral["home_score"] - non_neutral["away_score"]).mean())
        # Shrink toward classical +2.5 prior with sample size weighting
        n = len(non_neutral)
        prior_weight = 10.0 / (10.0 + n)
        calibrated_hfa = round(prior_weight * 2.5 + (1.0 - prior_weight) * actual_hfa_mean, 2)
    else:
        calibrated_hfa = 2.5

    # 2. Calibrate score margin error variance (residual std)
    # If we have actual MAE from predictions, use normal conversion (std ~ MAE * sqrt(pi/2))
    if "margin_mae" in eval_summary and eval_summary["margin_mae"] > 0:
        emp_margin_std = round(eval_summary["margin_mae"] * np.sqrt(np.pi / 2.0), 2)
    else:
        margins = completed["home_score"] - completed["away_score"]
        emp_margin_std = round(float(margins.std(ddof=1)), 2) if len(completed) > 1 else 13.5

    return {
        "calibrated_hfa": max(0.5, min(calibrated_hfa, 5.0)),
        "margin_std": max(8.0, min(emp_margin_std, 20.0)),
        "sample_size": len(completed),
        "actual_home_margin_avg": round(actual_hfa_mean, 2) if len(non_neutral) > 0 else 2.5,
    }


def _evaluate_local_week(
    data_dir: Path,
    games_df: pd.DataFrame,
    week: int | None = None,
    *,
    season: int | None = None,
    season_type: str | None = None,
) -> dict[str, Any]:
    """Find local candidate predictions for week/postseason scope and evaluate against completed scores."""
    mask = games_df["completed"].astype(bool)
    if season is not None and "season" in games_df.columns:
        mask = mask & (games_df["season"] == season)
    if season_type is not None and "season_type" in games_df.columns:
        mask = mask & (games_df["season_type"].astype(str).str.lower() == season_type.lower())
    if week is not None:
        mask = mask & (games_df["week"] == week)
    week_games = games_df[mask]
    if week_games.empty:
        return {}

    # Check for past predictions in runs/
    runs_dir = data_dir / "runs"
    pred_files = sorted(runs_dir.glob("*/predictions_*/predictions.csv"), reverse=True)
    if not pred_files:
        return {"games_in_scope": len(week_games), "scored": 0, "winner_accuracy": 0.0}

    # Look for matching game IDs
    week_gids = set(week_games["game_id"])
    matches = []
    for p_file in pred_files:
        try:
            preds = pd.read_csv(p_file)
            overlap = preds[preds["game_id"].isin(week_gids)]
            if not overlap.empty:
                matches.append(overlap)
                if len(overlap) >= len(week_games) * 0.7:
                    break
        except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, KeyError):
            continue

    if not matches:
        return {"games_in_scope": len(week_games), "scored": 0, "winner_accuracy": 0.0}

    combined_preds = pd.concat(matches).drop_duplicates(subset=["game_id"], keep="first")
    merged = week_games.merge(
        combined_preds[
            ["game_id", "projected_spread_home", "projected_total", "home_win_probability"]
        ],
        on="game_id",
        how="inner",
    )
    if merged.empty:
        return {"games_in_scope": len(week_games), "scored": 0, "winner_accuracy": 0.0}

    actual_margin = merged["home_score"] - merged["away_score"]
    actual_total = merged["home_score"] + merged["away_score"]
    predicted_home_win = merged["projected_spread_home"] > 0
    actual_home_win = actual_margin > 0

    winner_correct = (predicted_home_win == actual_home_win) & (actual_margin != 0)
    margin_errors = (merged["projected_spread_home"] - actual_margin).abs()
    total_errors = (merged["projected_total"] - actual_total).abs()
    brier = (merged["home_win_probability"] - actual_home_win.astype(int)) ** 2

    return {
        "games_in_scope": len(week_games),
        "scored": len(merged),
        "winner_accuracy": round(float(winner_correct.mean()), 3),
        "margin_mae": round(float(margin_errors.mean()), 2),
        "total_mae": round(float(total_errors.mean()), 2),
        "brier_score": round(float(brier.mean()), 3),
        "margin_bias": round(float((actual_margin - merged["projected_spread_home"]).mean()), 2),
    }
