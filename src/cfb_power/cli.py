from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config import Paths
from .evaluation import evaluate_predictions
from .exports import export_all
from .features import build_matchup_features, build_team_pregame_features
from .model import fit_score_models, predict_matchups
from .power_ranking import fit_power_rankings
from .upcoming import _team_names

app = typer.Typer(add_completion=False, help="CFB Power V1 forecast pipeline")
console = Console()


def _find_dataset_names(dataset_dir: Path) -> dict[str | int, str]:
    manifest_path = dataset_dir / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            return _team_names(manifest, [])
        except (OSError, json.JSONDecodeError, KeyError):
            pass
    return {}


def _resolve_source_data(
    pipeline_paths: Paths, dataset: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str | int, str]]:
    """Resolve games, team stats, and team display names from dataset or processed dir."""
    if dataset:
        target = Path(dataset)
        if not target.is_dir():
            target = pipeline_paths.data_dir / "datasets" / dataset
        if not (target / "games.csv").exists() or not (target / "team_game_stats.csv").exists():
            raise typer.BadParameter(f"Dataset directory not found: {dataset}")
        games = pd.read_csv(target / "games.csv")
        stats = pd.read_csv(target / "team_game_stats.csv")
        names = _find_dataset_names(target)
        return games, stats, names

    if pipeline_paths.games_csv.exists() and pipeline_paths.team_game_stats_csv.exists():
        games = pd.read_csv(pipeline_paths.games_csv)
        stats = pd.read_csv(pipeline_paths.team_game_stats_csv)
        names: dict[str | int, str] = {}
        datasets_dir = pipeline_paths.data_dir / "datasets"
        if datasets_dir.exists():
            candidates = sorted(
                datasets_dir.glob("*/manifest.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if candidates:
                names = _find_dataset_names(candidates[0].parent)
        return games, stats, names

    # Fallback to latest dataset if active processed dir is unpopulated
    datasets_dir = pipeline_paths.data_dir / "datasets"
    if datasets_dir.exists():
        candidates = sorted(
            [d for d in datasets_dir.iterdir() if d.is_dir() and (d / "games.csv").exists()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            latest = candidates[0]
            games = pd.read_csv(latest / "games.csv")
            stats = pd.read_csv(latest / "team_game_stats.csv")
            names = _find_dataset_names(latest)
            return games, stats, names

    raise typer.BadParameter(
        "Missing normalized source data. Run create-demo-data or capture a CFBD dataset."
    )


def _load_source(pipeline_paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load normalized games and team game statistics CSVs."""
    games, stats, _ = _resolve_source_data(pipeline_paths)
    return games, stats


@app.command()
def create_demo_data(
    seasons: int = typer.Option(3, min=1, help="Number of seasons to generate (minimum 1)"),
    teams: int = typer.Option(12, min=2, help="Number of teams to generate (minimum 2)"),
    weeks: int = typer.Option(10, min=1, help="Number of regular season weeks (minimum 1)"),
) -> None:
    """Create synthetic data only to verify the V1 pipeline and workbook exports."""
    paths = Paths()
    paths.ensure()
    rng = np.random.default_rng(42)
    team_ids = [f"TEAM_{index:02d}" for index in range(1, teams + 1)]
    strength = {team: rng.normal(0, 5) for team in team_ids}
    game_rows: list[dict] = []
    stat_rows: list[dict] = []
    game_number = 0
    for season in range(2023, 2023 + seasons):
        for week in range(1, weeks + 1):
            order = list(rng.permutation(team_ids))
            for index in range(0, len(order) - 1, 2):
                away, home = order[index], order[index + 1]
                game_number += 1
                game_id = f"{season}-{week}-{game_number}"
                home_score = max(
                    0,
                    int(
                        round(27 + strength[home] - 0.35 * strength[away] + 2.5 + rng.normal(0, 8))
                    ),
                )
                away_score = max(
                    0, int(round(25 + strength[away] - 0.35 * strength[home] + rng.normal(0, 8)))
                )
                game_rows.append(
                    {
                        "game_id": game_id,
                        "season": season,
                        "week": week,
                        "game_date": f"{season}-{min(12, week):02d}-{min(28, 1 + week * 2):02d}T18:00:00Z",
                        "home_team_id": home,
                        "away_team_id": away,
                        "home_score": home_score,
                        "away_score": away_score,
                        "neutral_site": False,
                        "completed": True,
                    }
                )
                for team, opponent, is_home, points, allowed in [
                    (home, away, True, home_score, away_score),
                    (away, home, False, away_score, home_score),
                ]:
                    plays = int(rng.integers(55, 82))
                    total_yards = max(
                        150, int(points * 12 + strength[team] * 8 + rng.normal(0, 55))
                    )
                    stat_rows.append(
                        {
                            "game_id": game_id,
                            "team_id": team,
                            "opponent_id": opponent,
                            "is_home": is_home,
                            "points": points,
                            "points_allowed": allowed,
                            "total_yards": total_yards,
                            "offensive_plays": plays,
                            "passing_yards": int(total_yards * rng.uniform(0.45, 0.72)),
                            "rushing_yards": int(total_yards * rng.uniform(0.28, 0.55)),
                            "turnovers": int(rng.integers(0, 4)),
                            "takeaways": int(rng.integers(0, 4)),
                            "third_down_attempts": int(rng.integers(9, 18)),
                            "third_down_conversions": int(rng.integers(3, 10)),
                            "red_zone_attempts": int(rng.integers(1, 6)),
                            "red_zone_touchdowns": int(rng.integers(0, 5)),
                            "penalties": int(rng.integers(2, 11)),
                            "penalty_yards": int(rng.integers(15, 105)),
                            "time_of_possession_seconds": int(rng.integers(1350, 2251)),
                        }
                    )
    pd.DataFrame(game_rows).to_csv(paths.games_csv, index=False)
    pd.DataFrame(stat_rows).to_csv(paths.team_game_stats_csv, index=False)
    console.print(f"[green]Created synthetic source data:[/] {paths.processed_dir}")


@app.command()
def train() -> None:
    """Build pregame features, fit V1 models, and export completed-game predictions."""
    paths = Paths()
    games, stats = _load_source(paths)
    team_features = build_team_pregame_features(games, stats)
    matchups = build_matchup_features(games, team_features)
    training = matchups[matchups["completed"].astype(bool)].copy()
    models = fit_score_models(training, paths)
    predictions = predict_matchups(matchups, models)
    predictions.to_parquet(paths.processed_dir / "predictions.parquet", index=False)
    team_features.to_parquet(paths.processed_dir / "team_pregame_features.parquet", index=False)
    console.print(
        f"[green]Trained {len(training)} completed matchups and saved model:[/] {paths.model_file}"
    )


@app.command()
def export_workbook() -> None:
    """Write CSV and formatted XLSX exports from the latest predictions and power rankings."""
    paths = Paths()
    prediction_path = paths.processed_dir / "predictions.parquet"
    feature_path = paths.processed_dir / "team_pregame_features.parquet"
    if not prediction_path.exists() or not feature_path.exists():
        raise typer.BadParameter("Run train before export-workbook.")
    predictions = pd.read_parquet(prediction_path)
    team_stats = pd.read_parquet(feature_path)
    performance = evaluate_predictions(predictions)
    historical_results = predictions[predictions["completed"].astype(bool)].copy()

    # Compute power rankings if source tables are available
    rankings_df = None
    names: dict[str | int, str] = {}
    if paths.games_csv.exists() and paths.team_game_stats_csv.exists():
        try:
            games, stats, names = _resolve_source_data(paths)
            rankings = fit_power_rankings(games, stats, team_names=names)
            rankings_df = rankings.to_dataframe()
        except Exception:
            rankings_df = None

    export_all(
        predictions,
        team_stats,
        historical_results,
        performance,
        paths,
        power_rankings=rankings_df,
        team_names=names,
    )
    console.print(f"[green]Wrote Excel workbook:[/] {paths.workbook_xlsx}")


@app.command()
def activate_dataset(
    dataset: str = typer.Argument(
        None,
        help="Dataset ID or directory to activate into data/processed/. If omitted, uses latest verified dataset.",
    ),
) -> None:
    """Copy an assembled dataset into active data/processed/ for pipeline training."""
    paths = Paths()
    paths.ensure()
    datasets_dir = paths.data_dir / "datasets"

    if dataset:
        target = Path(dataset)
        if not target.is_dir():
            target = datasets_dir / dataset
    else:
        if not datasets_dir.exists():
            raise typer.BadParameter("No datasets directory found.")
        candidates = sorted(
            [d for d in datasets_dir.iterdir() if d.is_dir() and (d / "games.csv").exists()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise typer.BadParameter("No verified datasets found to activate.")
        target = candidates[0]

    if not (target / "games.csv").exists() or not (target / "team_game_stats.csv").exists():
        raise typer.BadParameter(f"Dataset incomplete or not found: {target}")

    shutil.copy2(target / "games.csv", paths.games_csv)
    shutil.copy2(target / "team_game_stats.csv", paths.team_game_stats_csv)
    console.print(f"[green]Activated dataset into processed directory:[/] {target.name}")


@app.command()
def power_rankings(
    top: int = typer.Option(25, min=1, help="Number of teams to display"),
    season: int | None = typer.Option(None, help="Filter to specific season"),
    conference: str | None = typer.Option(
        None, "--conference", "-c", help="Filter to specific conference (e.g. SEC, Big Ten)"
    ),
    dataset: str | None = typer.Option(
        None,
        "--dataset",
        "-d",
        help="Optional dataset ID or path (defaults to active data or latest dataset)",
    ),
) -> None:
    """Compute and display opponent-adjusted CFB Power Rankings."""
    paths = Paths()
    games, stats, names = _resolve_source_data(paths, dataset=dataset)
    if season is not None:
        games = games[games["season"] == season]
    rankings = fit_power_rankings(games, stats, team_names=names)
    df = rankings.to_dataframe()

    if conference is not None:
        df = df[df["conference"].astype(str).str.lower() == conference.lower()]

    table = Table(
        title=f"CFB Power Rankings ({rankings.season})"
        + (f" - {conference}" if conference else ""),
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Rank", justify="right", style="bold")
    table.add_column("Chg", justify="center")
    table.add_column("Team", style="bold white")
    table.add_column("Conf", style="cyan")
    table.add_column("Rating", justify="right", style="green")
    table.add_column("Tier", style="yellow")
    table.add_column("Record", justify="center")
    table.add_column("Offense", justify="right")
    table.add_column("Defense", justify="right")
    table.add_column("SOS", justify="right")
    table.add_column("Recent", justify="right")
    table.add_column("YPP", justify="right")
    table.add_column("3rd Down", justify="right")
    table.add_column("TO Marg", justify="right")

    for _, row in df.head(top).iterrows():
        move_val = str(row.get("movement", "—"))
        rc = row.get("rank_change", 0)
        if pd.isna(rc):
            rc = 0
        if move_val == "NEW":
            chg_style = "[cyan]NEW[/]"
        elif rc > 0:
            chg_style = f"[green]{move_val}[/]"
        elif rc < 0:
            chg_style = f"[red]{move_val}[/]"
        else:
            chg_style = f"[dim]{move_val}[/]"

        table.add_row(
            str(row["rank"]),
            chg_style,
            str(row["team_name"]),
            str(row.get("conference", "FBS")),
            f"{row['power_rating']:+.1f}",
            str(row["tier"]).replace("Tier ", "T"),
            str(row["record"]),
            f"{row['offensive_rating']:+.1f}",
            f"{row['defensive_rating']:+.1f}",
            f"{row['strength_of_schedule']:+.1f}",
            f"{row['recent_form_rating']:+.1f}",
            f"{row['yards_per_play']:.2f}",
            f"{row['third_down_rate']:.1%}",
            f"{row['turnover_margin_pg']:+.1f}",
        )
    console.print(table)


@app.command()
def compare(
    team_a: str = typer.Argument(..., help="Team A ID or display name"),
    team_b: str = typer.Argument(..., help="Team B ID or display name"),
    neutral: bool = typer.Option(False, "--neutral", "-n", help="Played at neutral site"),
    home_team: str | None = typer.Option(
        None,
        "--home-team",
        "-h",
        help="Explicit home team (defaults to Team A if not neutral)",
    ),
    adj_a: float = typer.Option(
        0.0, "--adj-a", help="Point adjustment for Team A (e.g. -4.0 for bowl opt-out/QB injury)"
    ),
    adj_b: float = typer.Option(
        0.0, "--adj-b", help="Point adjustment for Team B (e.g. -4.0 for bowl opt-out/QB injury)"
    ),
    season: int | None = typer.Option(None, "--season", "-s", help="Filter to specific season"),
    dataset: str | None = typer.Option(
        None,
        "--dataset",
        "-d",
        help="Optional dataset ID or path (defaults to active data or latest dataset)",
    ),
) -> None:
    """Compare any two teams head-to-head and project score, spread, and statistical edges."""
    paths = Paths()
    games, stats, names = _resolve_source_data(paths, dataset=dataset)
    if season is not None:
        games = games[games["season"] == season]
    rankings = fit_power_rankings(games, stats, team_names=names)

    try:
        comparison = rankings.compare_teams(
            team_a_id=team_a,
            team_b_id=team_b,
            neutral_site=neutral,
            home_team=home_team,
            team_a_adj=adj_a,
            team_b_adj=adj_b,
        )
    except KeyError as exc:
        raise typer.BadParameter(str(exc)) from exc

    site_str = (
        "Neutral Field"
        if comparison.neutral_site
        else f"Home: {comparison.home_team or comparison.team_a.display_name}"
    )
    forecast_text = (
        f"[bold cyan]{comparison.team_a.display_name}[/] vs [bold cyan]{comparison.team_b.display_name}[/]\n"
        f"Site: [bold]{site_str}[/]\n"
        f"Projected Score: [bold green]{comparison.team_a.display_name} {comparison.team_a_expected_points:.1f}[/] - "
        f"[bold green]{comparison.team_b.display_name} {comparison.team_b_expected_points:.1f}[/]\n"
        f"Projected Spread: [bold yellow]{comparison.favored_team}[/] | Projected Total: [bold]{comparison.projected_total:.1f}[/]\n"
        f"Win Probability: [bold]{comparison.team_a.display_name} {comparison.team_a_win_probability:.1%}[/] | "
        f"[bold]{comparison.team_b.display_name} {comparison.team_b_win_probability:.1%}[/] (Confidence: {comparison.confidence_tier})"
    )
    console.print(Panel(forecast_text, title="Matchup Forecast", expand=False))

    if comparison.edge_summary:
        console.print("[bold yellow]Key Matchup Edges:[/]")
        for edge in comparison.edge_summary:
            console.print(f" • {edge}")

    table = Table(title="Tale of the Tape", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="bold")
    table.add_column(comparison.team_a.display_name, justify="center")
    table.add_column(comparison.team_b.display_name, justify="center")
    for _, row in comparison.stat_comparison.iterrows():
        table.add_row(
            str(row["Metric"]),
            str(row[comparison.team_a.display_name]),
            str(row[comparison.team_b.display_name]),
        )
    console.print(table)


def _display_update_result(result: object, eval_title: str) -> None:
    """Render evaluation, calibration, rankings, and export panels for an update run."""
    if result.evaluation:
        ev = result.evaluation
        eval_text = (
            f"Games Evaluated: [bold]{ev.get('scored', 0)}[/] of {ev.get('games_in_scope', 0)}\n"
            f"Winner Accuracy: [bold green]{ev.get('winner_accuracy', 0.0):.1%}[/]\n"
            f"Margin MAE: [bold yellow]{ev.get('margin_mae', 0.0):.1f} pts[/] | Total MAE: [bold]{ev.get('total_mae', 0.0):.1f} pts[/]\n"
            f"Brier Calibration: [bold]{ev.get('brier_score', 0.0):.3f}[/] | Margin Bias: [bold]{ev.get('margin_bias', 0.0):+.1f} pts[/]"
        )
    else:
        eval_text = "No previous pregame forecasts found for evaluation; skipped score comparison."
    console.print(Panel(eval_text, title=eval_title, expand=False))

    cal = result.calibration
    cal_text = (
        f"Calibrated Home-Field Advantage: [bold green]+{cal.get('calibrated_hfa', 2.5):.2f} pts[/] "
        f"(Actual Season Avg: {cal.get('actual_home_margin_avg', 2.5):+.2f})\n"
        f"Calibrated Margin Residual Std: [bold]{cal.get('margin_std', 13.5):.2f}[/]\n"
        f"Ranked FBS Teams: [bold]{result.rankings_count}[/] across all conferences"
    )
    console.print(Panel(cal_text, title="Adaptive Model Calibration", expand=False))

    table = Table(
        title="Updated Power Rankings (Top 10)", show_header=True, header_style="bold magenta"
    )
    table.add_column("Rank", justify="center")
    has_movement = any("movement" in t for t in result.top_teams)
    if has_movement:
        table.add_column("Chg", justify="center")
    table.add_column("Team", style="bold")
    table.add_column("Rating", justify="right")
    table.add_column("Tier", justify="center")
    for t in result.top_teams:
        row_cells = [str(t["rank"])]
        if has_movement:
            m = str(t.get("movement", "—"))
            rc = t.get("rank_change", 0)
            if rc and rc > 0:
                row_cells.append(f"[green]{m}[/]")
            elif rc and rc < 0:
                row_cells.append(f"[red]{m}[/]")
            else:
                row_cells.append(f"[dim]{m}[/]")
        row_cells.extend([str(t["team_name"]), f"{t['power_rating']:+.2f}", str(t["tier"])])
        table.add_row(*row_cells)
    console.print(table)

    if result.conference_rankings:
        conf_table = Table(
            title="Conference Power Rankings", show_header=True, header_style="bold cyan"
        )
        conf_table.add_column("Rank", justify="center")
        conf_table.add_column("Conference", style="bold")
        conf_table.add_column("Avg Rating", justify="right")
        conf_table.add_column("Top Team", style="green")
        conf_table.add_column("Top Rating", justify="right")
        for cr in result.conference_rankings:
            conf_table.add_row(
                str(cr["rank"]),
                str(cr["conference"]),
                f"{cr['avg_rating']:+.2f}",
                str(cr["top_team"]),
                f"{cr['top_team_rating']:+.2f}",
            )
        console.print(conf_table)

    if result.forecast_dir is not None:
        slate_label = (
            "Postseason"
            if result.mode == "postseason" or result.upcoming_season_type == "postseason"
            else f"Week {result.upcoming_week}"
        )
        console.print(
            f"[bold green]✓ {slate_label} forecasts ready ({result.upcoming_predictions_count} games):[/] {result.forecast_dir}"
        )
    elif result.final_rankings_dir is not None:
        console.print(f"[bold green]✓ Final power rankings saved:[/] {result.final_rankings_dir}")
    console.print(f"[bold green]✓ Updated Excel workbook:[/] {result.workbook_path}")


@app.command(name="sunday-update")
@app.command(name="weekly-update")
def sunday_update(
    season: int = typer.Option(2026, "--season", "-s", help="Season year"),
    completed_week: int | None = typer.Option(
        None, "--completed-week", "-c", help="Week that just finished"
    ),
    upcoming_week: int | None = typer.Option(
        None, "--upcoming-week", "-u", help="Upcoming week to forecast"
    ),
    mode: str = typer.Option(
        "weekly", "--mode", "-m", help="Update mode: weekly, final, or postseason"
    ),
    final: bool = typer.Option(
        False, "--final", help="Shortcut for --mode final (end-of-season final rankings & export)"
    ),
    postseason: bool = typer.Option(
        False, "--postseason", help="Shortcut for --mode postseason (non-weekly bowls & CFP slate)"
    ),
    completed_season_type: str = typer.Option(
        "regular",
        "--completed-season-type",
        help="Season type of completed games (regular/postseason)",
    ),
    api_key: str | None = typer.Option(
        None, "--api-key", "-k", envvar="CFBD_API_KEY", help="CFBD API key"
    ),
    min_history: int = typer.Option(3, "--min-history", help="Minimum prior games threshold"),
    offline: bool = typer.Option(
        False,
        "--offline",
        help="Run offline using existing downloaded dataset without CFBD API calls",
    ),
    as_of: str | None = typer.Option(
        None,
        "--as-of",
        help="Optional timestamp cutoff for upcoming game filtering",
    ),
) -> None:
    """Execute weekly, final end-of-season, or postseason model update & forecasts."""
    from .weekly_update import run_sunday_update

    resolved_mode = "final" if final else ("postseason" if postseason else mode)
    if resolved_mode == "weekly" and completed_week is None and upcoming_week is None:
        raise typer.BadParameter(
            "Weekly mode requires --completed-week and/or --upcoming-week (or use --final / --postseason)."
        )

    paths = Paths()
    mode_label = "Sunday" if resolved_mode == "weekly" else resolved_mode
    console.print(f"[bold green]Starting {mode_label} update cycle for Season {season}...[/]")
    result = run_sunday_update(
        data_dir=paths.data_dir,
        season=season,
        completed_week=completed_week,
        upcoming_week=upcoming_week,
        api_key=api_key,
        emit=lambda msg: console.print(f"  [cyan]•[/] {msg}"),
        min_history_games=min_history,
        offline=offline,
        as_of=as_of,
        mode=resolved_mode,
        completed_season_type=completed_season_type,
    )
    eval_title = (
        f"Week {completed_week} Model Evaluation"
        if completed_week is not None
        else f"Season {season} Postseason Model Evaluation"
    )
    _display_update_result(result, eval_title)


@app.command(name="final-update")
def final_update(
    season: int = typer.Option(2026, "--season", "-s", help="Season year"),
    completed_week: int | None = typer.Option(
        None, "--completed-week", "-c", help="Optional final regular-season week to ingest/evaluate"
    ),
    season_type: str = typer.Option(
        "regular", "--season-type", help="Season type of final set (regular or postseason)"
    ),
    api_key: str | None = typer.Option(
        None, "--api-key", "-k", envvar="CFBD_API_KEY", help="CFBD API key"
    ),
    min_history: int = typer.Option(3, "--min-history", help="Minimum prior games threshold"),
    offline: bool = typer.Option(
        False, "--offline", help="Run offline using existing downloaded dataset"
    ),
    as_of: str | None = typer.Option(None, "--as-of", help="Optional timestamp cutoff"),
) -> None:
    """Finalize end-of-season Power Rankings, calibration, and Excel exports without an upcoming week."""
    from .weekly_update import run_sunday_update

    paths = Paths()
    console.print(f"[bold green]Running final end-of-season set for Season {season}...[/]")
    result = run_sunday_update(
        data_dir=paths.data_dir,
        season=season,
        completed_week=completed_week,
        upcoming_week=None,
        api_key=api_key,
        emit=lambda msg: console.print(f"  [cyan]•[/] {msg}"),
        min_history_games=min_history,
        offline=offline,
        as_of=as_of,
        mode="final",
        completed_season_type=season_type,
    )
    eval_title = (
        f"Week {completed_week} Final Evaluation"
        if completed_week is not None
        else f"Season {season} Final Evaluation"
    )
    _display_update_result(result, eval_title)


@app.command(name="postseason-update")
def postseason_update(
    season: int = typer.Option(2026, "--season", "-s", help="Season year"),
    completed_week: int | None = typer.Option(
        None,
        "--completed-week",
        "-c",
        help="Optional final regular-season week to ingest/evaluate before forecasting bowls",
    ),
    completed_season_type: str = typer.Option(
        "regular", "--completed-season-type", help="Season type for --completed-week"
    ),
    api_key: str | None = typer.Option(
        None, "--api-key", "-k", envvar="CFBD_API_KEY", help="CFBD API key"
    ),
    min_history: int = typer.Option(3, "--min-history", help="Minimum prior games threshold"),
    offline: bool = typer.Option(
        False, "--offline", help="Run offline using existing downloaded dataset"
    ),
    as_of: str | None = typer.Option(None, "--as-of", help="Optional timestamp cutoff"),
) -> None:
    """Ingest non-weekly postseason slate (Bowls & CFP), update rankings, and forecast matchups."""
    from .weekly_update import run_sunday_update

    paths = Paths()
    console.print(
        f"[bold green]Running postseason update & bowl/CFP forecasts for Season {season}...[/]"
    )
    result = run_sunday_update(
        data_dir=paths.data_dir,
        season=season,
        completed_week=completed_week,
        upcoming_week=None,
        api_key=api_key,
        emit=lambda msg: console.print(f"  [cyan]•[/] {msg}"),
        min_history_games=min_history,
        offline=offline,
        as_of=as_of,
        mode="postseason",
        completed_season_type=completed_season_type,
        upcoming_season_type="postseason",
    )
    eval_title = (
        f"Week {completed_week} Model Evaluation"
        if completed_week is not None
        else f"Season {season} Postseason Evaluation"
    )
    _display_update_result(result, eval_title)


@app.command(name="simulate-bracket")
def simulate_bracket_cmd(
    teams: str | None = typer.Option(
        None,
        "--teams",
        "-t",
        help="Comma-separated seeded teams (4, 8, 12, or 16). Defaults to top N ranked teams.",
    ),
    size: int = typer.Option(
        12, "--size", help="Bracket size if --teams is omitted (4, 8, 12, or 16)"
    ),
    neutral_first_round: bool = typer.Option(
        False,
        "--neutral-first-round",
        help="Use neutral sites for Round 1 instead of higher-seed campus",
    ),
    season: int | None = typer.Option(None, "--season", "-s", help="Filter to specific season"),
    dataset: str | None = typer.Option(None, "--dataset", "-d", help="Optional dataset ID or path"),
) -> None:
    """Simulate a 4, 8, 12, or 16-team playoff bracket using opponent-adjusted Power Rankings."""
    paths = Paths()
    games, stats, names = _resolve_source_data(paths, dataset=dataset)
    if season is not None:
        games = games[games["season"] == season]
    rankings = fit_power_rankings(games, stats, team_names=names)
    df = rankings.to_dataframe()
    if teams:
        seeds = [item.strip() for item in teams.split(",") if item.strip()]
    else:
        if size not in (4, 8, 12, 16):
            raise typer.BadParameter("--size must be 4, 8, 12, or 16")
        seeds = df.head(size)["team_id"].tolist()

    try:
        bracket_df = rankings.simulate_bracket(seeds, first_round_home=not neutral_first_round)
    except (KeyError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    table = Table(
        title=f"CFP / Postseason Bracket Simulation ({len(seeds)}-Team)",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Seed", justify="right")
    table.add_column("Team", style="bold")
    table.add_column("Power Rank", justify="right")
    table.add_column("Rating", justify="right")
    prob_cols = [c for c in bracket_df.columns if c.startswith("prob_")]
    for col in prob_cols:
        table.add_column(col.replace("prob_", "").title() + " %", justify="right")
    for _, row in bracket_df.iterrows():
        cells = [
            f"#{int(row['seed'])}",
            str(row["team_name"]),
            f"#{int(row['power_rank'])}",
            f"{row['power_rating']:+.1f}",
        ]
        for col in prob_cols:
            cells.append(f"{float(row[col]):.1%}")
        table.add_row(*cells)
    console.print(table)


@app.command(name="matchup-matrix")
def matchup_matrix_cmd(
    teams: str | None = typer.Option(
        None,
        "--teams",
        "-t",
        help="Comma-separated team IDs or names. Defaults to top N ranked teams.",
    ),
    top: int = typer.Option(
        8, "--top", min=2, max=16, help="Number of top teams if --teams omitted"
    ),
    neutral: bool = typer.Option(True, "--neutral/--home-away", help="Neutral-site vs Team A home"),
    season: int | None = typer.Option(None, "--season", "-s", help="Filter to specific season"),
    dataset: str | None = typer.Option(None, "--dataset", "-d", help="Optional dataset ID or path"),
) -> None:
    """Display a pairwise win-probability and spread matrix for postseason matchup analysis."""
    paths = Paths()
    games, stats, names = _resolve_source_data(paths, dataset=dataset)
    if season is not None:
        games = games[games["season"] == season]
    rankings = fit_power_rankings(games, stats, team_names=names)
    df = rankings.to_dataframe()
    if teams:
        team_list = [item.strip() for item in teams.split(",") if item.strip()]
    else:
        team_list = df.head(top)["team_id"].tolist()
    try:
        matrix_df = rankings.matchup_matrix(team_list, neutral_site=neutral)
    except KeyError as exc:
        raise typer.BadParameter(str(exc)) from exc

    ordered_names = list(dict.fromkeys(matrix_df["team_a"].tolist()))
    table = Table(
        title=f"Postseason Matchup Matrix ({'Neutral Site' if neutral else 'Row Team Home'})",
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("Team vs Opp", style="bold")
    for opp in ordered_names:
        table.add_column(opp[:12], justify="center")
    lookup = {(row["team_a"], row["team_b"]): row for _, row in matrix_df.iterrows()}
    for team_a in ordered_names:
        cells = [team_a]
        for team_b in ordered_names:
            if team_a == team_b:
                cells.append("—")
            else:
                entry = lookup[(team_a, team_b)]
                cells.append(f"{entry['win_probability']:.0%} ({entry['projected_spread']:+.1f})")
        table.add_row(*cells)
    console.print(table)


if __name__ == "__main__":
    app()
