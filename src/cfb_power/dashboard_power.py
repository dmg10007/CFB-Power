"""UI components and data loaders for Power Rankings and Matchup Analyzer in Streamlit."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from .power_ranking import MatchupComparison, PowerRankings, fit_power_rankings
from .team_names import resolve_team_conferences, resolve_team_names


def _get_active_source_paths(data_dir: Path) -> tuple[Path | None, Path | None, float]:
    """Find active games and stats CSV files and compute combined timestamp."""
    processed_dir = data_dir / "processed"
    games_csv = processed_dir / "games.csv"
    stats_csv = processed_dir / "team_game_stats.csv"

    if not games_csv.is_file() or not stats_csv.is_file():
        datasets_dir = data_dir / "datasets"
        if datasets_dir.is_dir():
            candidates = sorted(
                [d for d in datasets_dir.iterdir() if d.is_dir() and (d / "games.csv").is_file()],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if candidates:
                games_csv = candidates[0] / "games.csv"
                stats_csv = candidates[0] / "team_game_stats.csv"

    if not games_csv.is_file() or not stats_csv.is_file():
        return None, None, 0.0

    mtimes = [games_csv.stat().st_mtime, stats_csv.stat().st_mtime]
    for extra in ("team_talent.json", "returning_production.json", "advanced_metrics.json"):
        extra_path = processed_dir / extra
        if extra_path.is_file():
            mtimes.append(extra_path.stat().st_mtime)

    return games_csv, stats_csv, max(mtimes)


def load_enrichment_data(
    data_dir: Path, season: int = 2026, allow_fetch: bool = True
) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, float]]]:
    """Load or fetch talent, returning production, and advanced metrics.

    First checks local JSON files in `data_dir / 'processed'` or active dataset.
    If missing or empty, allow_fetch is True, and an API key is available,
    queries CFBD, caches to disk, and returns populated dictionaries.
    """
    talent_scores: dict[str, float] = {}
    returning_production: dict[str, float] = {}
    advanced_metrics: dict[str, dict[str, float]] = {}

    processed_dir = data_dir / "processed"
    talent_path = processed_dir / "team_talent.json"
    ret_path = processed_dir / "returning_production.json"
    adv_path = processed_dir / "advanced_metrics.json"

    # Check active dataset dir if not in processed
    if not talent_path.is_file() or not adv_path.is_file():
        datasets_dir = data_dir / "datasets"
        if datasets_dir.is_dir():
            candidates = sorted(
                [d for d in datasets_dir.iterdir() if d.is_dir() and (d / "games.csv").is_file()],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if candidates:
                cand = candidates[0]
                if not talent_path.is_file() and (cand / "team_talent.json").is_file():
                    talent_path = cand / "team_talent.json"
                if not ret_path.is_file() and (cand / "returning_production.json").is_file():
                    ret_path = cand / "returning_production.json"
                if not adv_path.is_file() and (cand / "advanced_metrics.json").is_file():
                    adv_path = cand / "advanced_metrics.json"

    if talent_path.is_file():
        try:
            with open(talent_path, encoding="utf-8") as f:
                talent_scores = json.load(f)
        except Exception:
            pass

    if ret_path.is_file():
        try:
            with open(ret_path, encoding="utf-8") as f:
                returning_production = json.load(f)
        except Exception:
            pass

    if adv_path.is_file():
        try:
            with open(adv_path, encoding="utf-8") as f:
                advanced_metrics = json.load(f)
        except Exception:
            pass

    # If missing and allowed, fetch and cache
    if allow_fetch and (not talent_scores or not advanced_metrics):
        api_key = os.getenv("CFBD_API_KEY")
        if not api_key:
            key_file = data_dir / "cfbd_api_key.txt"
            if key_file.is_file():
                api_key = key_file.read_text(encoding="utf-8").strip()
        if not api_key:
            try:
                from dotenv import dotenv_values

                env_vals = dotenv_values()
                api_key = env_vals.get("CFBD_API_KEY")
            except Exception:
                pass

        if api_key:
            try:
                from .ingestion.cfbd_bulk_advanced import parse_season_advanced_stats
                from .ingestion.cfbd_client import CfbdClient

                client = CfbdClient(api_key=api_key)
                if not talent_scores:
                    t_data = client.get_talent(season)
                    if t_data:
                        talent_scores = {
                            row["team"]: float(row["talent"])
                            for row in t_data
                            if isinstance(row, dict)
                            and "team" in row
                            and row.get("talent") is not None
                        }
                        try:
                            processed_dir.mkdir(parents=True, exist_ok=True)
                            (processed_dir / "team_talent.json").write_text(
                                json.dumps(talent_scores, indent=2), encoding="utf-8"
                            )
                        except Exception:
                            pass

                if not returning_production:
                    r_data = client.get_returning_production(season)
                    if r_data:
                        returning_production = {
                            row["team"]: float(row["percentPPA"])
                            for row in r_data
                            if isinstance(row, dict)
                            and "team" in row
                            and row.get("percentPPA") is not None
                        }
                        try:
                            processed_dir.mkdir(parents=True, exist_ok=True)
                            (processed_dir / "returning_production.json").write_text(
                                json.dumps(returning_production, indent=2), encoding="utf-8"
                            )
                        except Exception:
                            pass

                if not advanced_metrics:
                    s_adv = client.get_season_advanced_stats(season)
                    if s_adv:
                        advanced_metrics = parse_season_advanced_stats(s_adv)
                        try:
                            processed_dir.mkdir(parents=True, exist_ok=True)
                            (processed_dir / "advanced_metrics.json").write_text(
                                json.dumps(advanced_metrics, indent=2), encoding="utf-8"
                            )
                        except Exception:
                            pass
            except Exception:
                pass

    return talent_scores, returning_production, advanced_metrics


@st.cache_resource(show_spinner=False)
def load_power_rankings_resource(
    data_dir_str: str, source_mtime: float
) -> tuple[PowerRankings | None, pd.DataFrame | None, dict[str | int, str]]:
    """Load active games and stats, fit power rankings engine, and return DataFrame and names."""
    data_dir = Path(data_dir_str)
    games_csv, stats_csv, _ = _get_active_source_paths(data_dir)
    if games_csv is None or stats_csv is None:
        return None, None, {}

    try:
        games = pd.read_csv(games_csv)
        stats = pd.read_csv(stats_csv)
        names = resolve_team_names(data_dir)
        confs = resolve_team_conferences(data_dir)

        season = (
            int(games["season"].dropna().iloc[0])
            if "season" in games and not games["season"].dropna().empty
            else 2026
        )
        talent, ret_prod, adv_metrics = load_enrichment_data(data_dir, season=season)

        rankings = fit_power_rankings(
            games,
            stats,
            team_names=names,
            team_conferences=confs,
            conference_weight=0.15,
            talent_scores=talent,
            returning_production=ret_prod,
            advanced_metrics=adv_metrics,
        )
        df = rankings.to_dataframe()
        return rankings, df, names
    except Exception:
        return None, None, {}


def get_live_power_rankings(
    data_dir: Path,
) -> tuple[PowerRankings | None, pd.DataFrame | None, dict[str | int, str]]:
    """Retrieve PowerRankings object, DataFrame, and team names."""
    _, _, mtime = _get_active_source_paths(data_dir)
    return load_power_rankings_resource(str(data_dir), mtime)


def render_power_rankings_tab(
    rankings: PowerRankings | None, rankings_df: pd.DataFrame | None
) -> None:
    """Render the polished Power Rankings tab."""
    st.subheader("🏆 Opponent-Adjusted Power Rankings")
    st.caption(
        "Composite ratings synthesize Ridge regression scoring margins, game-control efficiency, "
        "SOS schedule adjustments, and exponential recency weighting."
    )

    if rankings_df is None or rankings_df.empty:
        st.info(
            "No active games dataset found. Ingest games or activate a dataset to view power rankings."
        )
        return

    # Top KPI Metrics Cards
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    best_overall = rankings_df.iloc[0]
    best_offense = rankings_df.sort_values("offensive_rating", ascending=False).iloc[0]
    best_defense = rankings_df.sort_values("defensive_rating", ascending=False).iloc[0]
    toughest_sos = rankings_df.sort_values("strength_of_schedule", ascending=False).iloc[0]

    kpi1.metric(
        "#1 Overall Team",
        f"{best_overall['team_name']}",
        f"{best_overall['power_rating']:+.1f} rating",
    )
    kpi2.metric(
        "Top Offense",
        f"{best_offense['team_name']}",
        f"{best_offense['offensive_rating']:+.1f} pts/G",
    )
    kpi3.metric(
        "Top Defense",
        f"{best_defense['team_name']}",
        f"{best_defense['defensive_rating']:+.1f} rating",
    )
    kpi4.metric(
        "Toughest Schedule",
        f"{toughest_sos['team_name']}",
        f"{toughest_sos['strength_of_schedule']:+.1f} SOS",
    )

    # Biggest Movers of the Week if movement data exists
    if "rank_change" in rankings_df.columns:
        valid_moves = rankings_df[rankings_df["previous_rank"].notna()]
        if not valid_moves.empty:
            riser = valid_moves.sort_values("rank_change", ascending=False).iloc[0]
            faller = valid_moves.sort_values("rank_change", ascending=True).iloc[0]
            if riser["rank_change"] > 0 or faller["rank_change"] < 0:
                m1, m2 = st.columns(2)
                if riser["rank_change"] > 0:
                    m1.success(
                        f"🚀 **Biggest Riser:** {riser['team_name']} ({riser['movement']} to #{riser['rank']}, prev #{int(riser['previous_rank'])})"
                    )
                if faller["rank_change"] < 0:
                    m2.warning(
                        f"📉 **Biggest Faller:** {faller['team_name']} ({faller['movement']} to #{faller['rank']}, prev #{int(faller['previous_rank'])})"
                    )

    # Filter Controls
    fc1, fc2, fc3 = st.columns([2, 1, 1])
    with fc1:
        search_query = st.text_input(
            "🔍 Search team name", placeholder="e.g. Ohio State, Georgia, Alabama..."
        )
    with fc2:
        available_tiers = list(rankings_df["tier"].unique())
        selected_tiers = st.multiselect("Filter by Tier", available_tiers, default=available_tiers)
    with fc3:
        confs_list = (
            ["All"] + sorted([c for c in rankings_df["conference"].unique() if c])
            if "conference" in rankings_df.columns
            else ["All"]
        )
        selected_conf = st.selectbox("Conference", confs_list)

    filtered_df = rankings_df[rankings_df["tier"].isin(selected_tiers)]
    if selected_conf != "All" and "conference" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["conference"] == selected_conf]
    if search_query.strip():
        filtered_df = filtered_df[
            filtered_df["team_name"].str.contains(search_query.strip(), case=False, na=False)
        ]

    # Column formatting config
    column_config = {
        "rank": st.column_config.NumberColumn("Rank", format="#%d", width="small"),
        "movement": st.column_config.TextColumn(
            "Change",
            width="small",
            help="Movement since last week (▲ moved up, ▼ moved down, — unchanged)",
        ),
        "team_name": st.column_config.TextColumn("Team", width="medium"),
        "conference": st.column_config.TextColumn("Conf", width="small"),
        "tier": st.column_config.TextColumn("Tier", width="small"),
        "record": st.column_config.TextColumn("Record", width="small"),
        "previous_rank": st.column_config.NumberColumn(
            "Last Wk",
            format="#%d",
            width="small",
            help="Rank from prior week",
        ),
        "power_rating": st.column_config.NumberColumn(
            "Overall Rating",
            format="%+.2f",
            help="Composite power rating (+/- points vs average FBS team)",
        ),
        "offensive_rating": st.column_config.NumberColumn(
            "Offense", format="%+.2f", help="Points scored relative to average opponent"
        ),
        "defensive_rating": st.column_config.NumberColumn(
            "Defense", format="%+.2f", help="Defensive point suppression (+ is better)"
        ),
        "strength_of_schedule": st.column_config.NumberColumn(
            "SOS", format="%+.2f", help="Strength of Schedule rating (+ is harder)"
        ),
        "recent_form_rating": st.column_config.NumberColumn(
            "Recent Form", format="%+.2f", help="Recency-weighted 3-game trajectory"
        ),
        "yards_per_play": st.column_config.NumberColumn("Yds/Play Off", format="%.2f"),
        "yards_per_play_allowed": st.column_config.NumberColumn("Yds/Play Def", format="%.2f"),
        "third_down_rate": st.column_config.NumberColumn("3rd Down %", format="%.1f%%"),
        "third_down_rate_allowed": st.column_config.NumberColumn("3rd Down Def %", format="%.1f%%"),
        "success_rate": st.column_config.NumberColumn("Success Rate Off", format="%.1f%%"),
        "success_rate_allowed": st.column_config.NumberColumn("Success Rate Def", format="%.1f%%"),
        "ppa_per_play": st.column_config.NumberColumn("EPA/Play Off", format="%+.3f"),
        "ppa_per_play_allowed": st.column_config.NumberColumn("EPA/Play Def", format="%+.3f"),
        "havoc_rate": st.column_config.NumberColumn("Havoc Rate", format="%.1f%%"),
        "talent_score": st.column_config.NumberColumn(
            "Talent Score", format="%.1f", help="247 Composite Roster Talent"
        ),
        "stuff_rate": st.column_config.NumberColumn("Stuff Rate Off", format="%.1f%%"),
        "def_stuff_rate": st.column_config.NumberColumn("Stuff Rate Def", format="%.1f%%"),
        "line_yards": st.column_config.NumberColumn("Line Yards", format="%.2f"),
        "power_success": st.column_config.NumberColumn("Power Success", format="%.1f%%"),
        "turnover_margin_pg": st.column_config.NumberColumn("TO Margin/G", format="%+.2f"),
        "time_of_possession_min": st.column_config.NumberColumn("TOP (Min)", format="%.1f"),
    }

    display_cols = [c for c in column_config.keys() if c in filtered_df.columns]
    st.dataframe(
        filtered_df[display_cols],
        column_config=column_config,
        use_container_width=True,
        hide_index=True,
    )

    if rankings is not None:
        conf_df = rankings.conference_rankings()
        if not conf_df.empty and len(conf_df) > 1:
            with st.expander("🏛️ Conference Strength Rankings Hierarchy", expanded=False):
                st.dataframe(
                    conf_df,
                    column_config={
                        "rank": st.column_config.NumberColumn("Rank", format="#%d"),
                        "conference": st.column_config.TextColumn("Conference"),
                        "teams_count": st.column_config.NumberColumn("Teams"),
                        "avg_rating": st.column_config.NumberColumn("Avg Rating", format="%+.2f"),
                        "median_rating": st.column_config.NumberColumn("Median", format="%+.2f"),
                        "avg_offense": st.column_config.NumberColumn("Avg Off", format="%+.2f"),
                        "avg_defense": st.column_config.NumberColumn("Avg Def", format="%+.2f"),
                        "top_team": st.column_config.TextColumn("Top Team"),
                        "top_team_rating": st.column_config.NumberColumn(
                            "Top Rating", format="%+.2f"
                        ),
                    },
                    use_container_width=True,
                    hide_index=True,
                )

    st.download_button(
        "📥 Download Power Rankings (CSV)",
        filtered_df.to_csv(index=False),
        file_name="cfb_power_rankings.csv",
        mime="text/csv",
    )


def _load_upcoming_slate_options(
    data_dir: Path | None, team_names: dict[str | int, str]
) -> list[dict]:
    """Load upcoming unplayed games from active processed games.csv or latest predictions run."""
    if data_dir is None:
        return []
    options: list[dict] = []
    games_csv = data_dir / "processed" / "games.csv"
    if games_csv.is_file():
        try:
            df = pd.read_csv(games_csv)
            upcoming = df[~df["completed"].astype(bool)]
            if not upcoming.empty:
                for _, row in upcoming.sort_values(["game_date", "game_id"]).iterrows():
                    hid = row["home_team_id"]
                    aid = row["away_team_id"]
                    h_name = team_names.get(hid) or team_names.get(str(hid)) or str(hid)
                    a_name = team_names.get(aid) or team_names.get(str(aid)) or str(aid)
                    neutral = bool(row.get("neutral_site", False))
                    stype = str(row.get("season_type", "regular"))
                    sep = "vs" if neutral else "@"
                    label = f"[{stype.title()}] {a_name} {sep} {h_name}"
                    options.append(
                        {
                            "label": label,
                            "home_name": h_name,
                            "away_name": a_name,
                            "neutral_site": neutral,
                        }
                    )
        except Exception:
            pass
    return options


def render_matchup_analyzer_tab(
    rankings: PowerRankings | None,
    rankings_df: pd.DataFrame | None,
    data_dir: Path | None = None,
) -> None:
    """Render the interactive head-to-head matchup analyzer."""
    st.subheader("⚔️ Head-to-Head Matchup Analyzer")
    st.caption(
        "Compare any two FBS teams using opponent-adjusted ratings, situational metrics, and efficiency splits."
    )

    if rankings is None or rankings_df is None or rankings_df.empty:
        st.info(
            "Power rankings data is required for matchup analysis. Please assemble games first."
        )
        return

    # Sort teams alphabetically by name
    sorted_teams = rankings_df.sort_values("team_name")
    team_options = {row["team_name"]: row["team_id"] for _, row in sorted_teams.iterrows()}
    team_names_list = list(team_options.keys())

    default_team_a_idx = 0
    default_team_b_idx = min(1, len(team_names_list) - 1)
    if "Notre Dame" in team_names_list:
        default_team_a_idx = team_names_list.index("Notre Dame")
    if "Ohio State" in team_names_list:
        default_team_b_idx = team_names_list.index("Ohio State")
    default_neutral = False

    # Optional quick-load from upcoming/postseason schedule
    id_to_name = {v: k for k, v in team_options.items()}
    upcoming_opts = _load_upcoming_slate_options(data_dir, id_to_name)
    if upcoming_opts:
        preset_labels = ["Custom Matchup"] + [o["label"] for o in upcoming_opts]
        picked_preset = st.selectbox(
            "Quick-Load Scheduled / Bowl Matchup",
            preset_labels,
            key="analyzer_preset",
        )
        if picked_preset != "Custom Matchup":
            match = next((o for o in upcoming_opts if o["label"] == picked_preset), None)
            if match:
                if match["home_name"] in team_names_list:
                    default_team_a_idx = team_names_list.index(match["home_name"])
                if match["away_name"] in team_names_list:
                    default_team_b_idx = team_names_list.index(match["away_name"])
                default_neutral = match["neutral_site"]

    col_a, col_vs, col_b = st.columns([5, 1, 5])
    with col_a:
        team_a_name = st.selectbox(
            "Team A (Home / Favorite)", team_names_list, index=default_team_a_idx
        )
    with col_vs:
        st.markdown(
            "<h3 style='text-align: center; margin-top: 25px;'>VS</h3>", unsafe_allow_html=True
        )
    with col_b:
        team_b_name = st.selectbox(
            "Team B (Away / Underdog)", team_names_list, index=default_team_b_idx
        )

    team_a_id = team_options[team_a_name]
    team_b_id = team_options[team_b_name]

    # Settings and Adjustments (expanded range for bowl opt-outs / portal transfers)
    with st.expander("⚙️ Matchup Settings & Key Player / Bowl Opt-Out Adjustments", expanded=False):
        set_col1, set_col2, set_col3 = st.columns(3)
        with set_col1:
            neutral_site = st.checkbox("Neutral Site Game (No HFA)", value=default_neutral)
        with set_col2:
            adj_a = st.slider(f"{team_a_name} QB/Opt-Out Adj (pts)", -14.0, 14.0, 0.0, 0.5)
        with set_col3:
            adj_b = st.slider(f"{team_b_name} QB/Opt-Out Adj (pts)", -14.0, 14.0, 0.0, 0.5)

    if team_a_id == team_b_id:
        st.warning("Select two different teams to generate a matchup comparison.")
        return

    try:
        comparison: MatchupComparison = rankings.compare_teams(
            team_a_id, team_b_id, neutral_site=neutral_site, team_a_adj=adj_a, team_b_adj=adj_b
        )
    except Exception as exc:
        st.error(f"Error computing matchup: {exc}")
        return

    favored = comparison.favored_team_name
    spread = abs(comparison.projected_spread)
    win_prob = (
        comparison.team_a_win_probability
        if comparison.projected_spread >= 0
        else comparison.team_b_win_probability
    )

    # Matchup Outcome Banner
    st.markdown("---")
    banner1, banner2, banner3, banner4 = st.columns(4)
    banner1.metric(
        "Projected Winner",
        f"🏆 {favored}",
        f"-{spread:.1f} pts spread" if spread >= 0.2 else "Pick'em",
    )
    banner2.metric(
        "Projected Score",
        f"{team_a_name} {comparison.team_a_expected_points:.0f} - {comparison.team_b_expected_points:.0f} {team_b_name}",
        f"{team_a_name} ({comparison.team_a_expected_points:.1f}) · {team_b_name} ({comparison.team_b_expected_points:.1f})",
    )
    banner3.metric(
        "Projected Total",
        f"{comparison.projected_total:.1f} pts",
        "Over / Under line",
    )
    banner4.metric(
        "Win Probability",
        f"{favored} {win_prob:.1%}",
        f"Underdog: {1.0 - win_prob:.1%}",
    )

    # Win Probability Progress Bar
    prob_a = comparison.team_a_win_probability
    st.caption(
        f"Win Probability Split: **{team_a_name} {prob_a:.1%}** vs **{team_b_name} {1.0 - prob_a:.1%}**"
    )
    st.progress(prob_a)

    if comparison.weather_advisory:
        st.info(f"⛅ **Environmental Impact:** {comparison.weather_advisory}")

    # Tale of the Tape Side-by-Side Comparison
    st.subheader("📋 Tale of the Tape (Situational & Efficiency Comparison)")

    prof_a = comparison.team_a_profile
    prof_b = comparison.team_b_profile
    top_a = getattr(
        prof_a, "time_of_possession_min", getattr(prof_a, "time_of_possession_sec", 0.0) / 60.0
    )
    top_b = getattr(
        prof_b, "time_of_possession_min", getattr(prof_b, "time_of_possession_sec", 0.0) / 60.0
    )

    tape_data = [
        {
            "Metric": "Power Rank",
            team_a_name: f"#{prof_a.rank} ({prof_a.movement})",
            "Statistical Edge": (
                f"👑 {team_a_name} (#{prof_a.rank})"
                if prof_a.rank < prof_b.rank
                else (f"👑 {team_b_name} (#{prof_b.rank})" if prof_b.rank < prof_a.rank else "Tied")
            ),
            team_b_name: f"#{prof_b.rank} ({prof_b.movement})",
        },
        {
            "Metric": "Power Rating",
            team_a_name: f"{prof_a.power_rating:+.2f}",
            "Statistical Edge": f"👑 {team_a_name} (+{prof_a.power_rating - prof_b.power_rating:.2f})"
            if prof_a.power_rating > prof_b.power_rating
            else f"👑 {team_b_name} (+{prof_b.power_rating - prof_a.power_rating:.2f})",
            team_b_name: f"{prof_b.power_rating:+.2f}",
        },
        {
            "Metric": "Offensive Rating",
            team_a_name: f"{prof_a.offensive_rating:+.2f}",
            "Statistical Edge": f"👑 {team_a_name}"
            if prof_a.offensive_rating > prof_b.offensive_rating
            else f"👑 {team_b_name}",
            team_b_name: f"{prof_b.offensive_rating:+.2f}",
        },
        {
            "Metric": "Defensive Rating",
            team_a_name: f"{prof_a.defensive_rating:+.2f}",
            "Statistical Edge": f"👑 {team_a_name}"
            if prof_a.defensive_rating > prof_b.defensive_rating
            else f"👑 {team_b_name}",
            team_b_name: f"{prof_b.defensive_rating:+.2f}",
        },
        {
            "Metric": "Strength of Schedule",
            team_a_name: f"{prof_a.strength_of_schedule:+.2f}",
            "Statistical Edge": f"Harder: {team_a_name}"
            if prof_a.strength_of_schedule > prof_b.strength_of_schedule
            else f"Harder: {team_b_name}",
            team_b_name: f"{prof_b.strength_of_schedule:+.2f}",
        },
        {
            "Metric": "Recent Form (L3)",
            team_a_name: f"{prof_a.recent_form_rating:+.2f}",
            "Statistical Edge": f"👑 {team_a_name}"
            if prof_a.recent_form_rating > prof_b.recent_form_rating
            else f"👑 {team_b_name}",
            team_b_name: f"{prof_b.recent_form_rating:+.2f}",
        },
        {
            "Metric": "Yards / Play (Offense)",
            team_a_name: f"{prof_a.yards_per_play:.2f}",
            "Statistical Edge": f"👑 {team_a_name}"
            if prof_a.yards_per_play > prof_b.yards_per_play
            else f"👑 {team_b_name}",
            team_b_name: f"{prof_b.yards_per_play:.2f}",
        },
        {
            "Metric": "Yards / Play Allowed (Defense)",
            team_a_name: f"{prof_a.yards_per_play_allowed:.2f}",
            "Statistical Edge": f"👑 {team_a_name}"
            if prof_a.yards_per_play_allowed < prof_b.yards_per_play_allowed
            else f"👑 {team_b_name}",
            team_b_name: f"{prof_b.yards_per_play_allowed:.2f}",
        },
        {
            "Metric": "3rd Down Conversion %",
            team_a_name: f"{prof_a.third_down_rate:.1%}",
            "Statistical Edge": f"👑 {team_a_name}"
            if prof_a.third_down_rate > prof_b.third_down_rate
            else f"👑 {team_b_name}",
            team_b_name: f"{prof_b.third_down_rate:.1%}",
        },
        {
            "Metric": "Havoc Rate (Defense)",
            team_a_name: f"{prof_a.havoc_rate:.1%}",
            "Statistical Edge": f"👑 {team_a_name}"
            if prof_a.havoc_rate > prof_b.havoc_rate
            else f"👑 {team_b_name}",
            team_b_name: f"{prof_b.havoc_rate:.1%}",
        },
        {
            "Metric": "Turnover Margin / Game",
            team_a_name: f"{prof_a.turnover_margin_pg:+.2f}",
            "Statistical Edge": f"👑 {team_a_name}"
            if prof_a.turnover_margin_pg > prof_b.turnover_margin_pg
            else f"👑 {team_b_name}",
            team_b_name: f"{prof_b.turnover_margin_pg:+.2f}",
        },
        {
            "Metric": "Penalty Yards / Game",
            team_a_name: f"{prof_a.penalty_yards_pg:.1f}",
            "Statistical Edge": f"👑 {team_a_name}"
            if prof_a.penalty_yards_pg < prof_b.penalty_yards_pg
            else f"👑 {team_b_name}",
            team_b_name: f"{prof_b.penalty_yards_pg:.1f}",
        },
        {
            "Metric": "Time of Possession",
            team_a_name: f"{top_a:.1f} min",
            "Statistical Edge": f"👑 {team_a_name}" if top_a > top_b else f"👑 {team_b_name}",
            team_b_name: f"{top_b:.1f} min",
        },
    ]

    if getattr(prof_a, "talent_score", 0.0) > 0 or getattr(prof_b, "talent_score", 0.0) > 0:
        tape_data.insert(
            2,
            {
                "Metric": "Roster Talent Composite",
                team_a_name: f"{prof_a.talent_score:.1f}",
                "Statistical Edge": f"👑 {team_a_name}"
                if prof_a.talent_score > prof_b.talent_score
                else f"👑 {team_b_name}",
                team_b_name: f"{prof_b.talent_score:.1f}",
            },
        )

    if getattr(prof_a, "line_yards", 0.0) > 0 or getattr(prof_b, "line_yards", 0.0) > 0:
        tape_data.extend(
            [
                {
                    "Metric": "Line Yards (Offense)",
                    team_a_name: f"{prof_a.line_yards:.2f} yds",
                    "Statistical Edge": f"👑 {team_a_name}"
                    if prof_a.line_yards > prof_b.line_yards
                    else f"👑 {team_b_name}",
                    team_b_name: f"{prof_b.line_yards:.2f} yds",
                },
                {
                    "Metric": "Defensive Stuff Rate",
                    team_a_name: f"{prof_a.def_stuff_rate:.1%}",
                    "Statistical Edge": f"👑 {team_a_name}"
                    if prof_a.def_stuff_rate > prof_b.def_stuff_rate
                    else f"👑 {team_b_name}",
                    team_b_name: f"{prof_b.def_stuff_rate:.1%}",
                },
                {
                    "Metric": "Power Success (Short Yardage)",
                    team_a_name: f"{prof_a.power_success:.1%}",
                    "Statistical Edge": f"👑 {team_a_name}"
                    if prof_a.power_success > prof_b.power_success
                    else f"👑 {team_b_name}",
                    team_b_name: f"{prof_b.power_success:.1%}",
                },
            ]
        )

    if getattr(prof_a, "ppa_per_play", 0.0) != 0.0 or getattr(prof_b, "ppa_per_play", 0.0) != 0.0:
        tape_data.extend(
            [
                {
                    "Metric": "EPA / Play (Offense)",
                    team_a_name: f"{prof_a.ppa_per_play:+.3f}",
                    "Statistical Edge": f"👑 {team_a_name}"
                    if prof_a.ppa_per_play > prof_b.ppa_per_play
                    else f"👑 {team_b_name}",
                    team_b_name: f"{prof_b.ppa_per_play:+.3f}",
                },
                {
                    "Metric": "Success Rate (Offense)",
                    team_a_name: f"{prof_a.success_rate:.1%}",
                    "Statistical Edge": f"👑 {team_a_name}"
                    if prof_a.success_rate > prof_b.success_rate
                    else f"👑 {team_b_name}",
                    team_b_name: f"{prof_b.success_rate:.1%}",
                },
            ]
        )

    tape_df = pd.DataFrame(tape_data)
    st.table(tape_df)

    if comparison.edge_summary:
        with st.expander("⚡ Situational & Trench Edge Breakdown", expanded=True):
            for edge in comparison.edge_summary:
                st.markdown(f"- {edge}")


def render_postseason_lab_tab(
    rankings: PowerRankings | None,
    rankings_df: pd.DataFrame | None,
    data_dir: Path | None = None,
) -> None:
    """Render postseason predictive analysis: CFP/Bowl Bracket Simulator and Matchup Matrix."""
    st.subheader("🏟️ Postseason Predictive Analysis & Bracket Lab")
    st.caption(
        "Use final season Power Rankings to simulate playoff brackets, analyze hypothetical neutral-site "
        "bowl pairings, and model opt-out or roster impacts."
    )

    if rankings is None or rankings_df is None or rankings_df.empty:
        st.info(
            "Power rankings data is required for postseason predictive analysis. Please assemble games first."
        )
        return

    ranked_names = rankings_df["team_name"].tolist()
    name_to_id = {row["team_name"]: row["team_id"] for _, row in rankings_df.iterrows()}

    bracket_section, matrix_section = st.tabs(
        ["🏆 CFP / Playoff Bracket Simulator", "🔢 Pairwise Bowl & CFP Matrix"]
    )

    with bracket_section:
        c1, c2 = st.columns([1.2, 1.8])
        with c1:
            bracket_size = st.selectbox(
                "Bracket Format",
                options=[12, 8, 4, 16],
                index=0,
                format_func=lambda n: (
                    "12-Team CFP (Top 4 Byes)" if n == 12 else f"{n}-Team Single Elimination"
                ),
                key="postseason_bracket_size",
            )
            first_round_home = st.checkbox(
                "Campus Home-Field Advantage in Round 1",
                value=True,
                key="postseason_r1_home",
                help="Applies calibrated HFA for seeds #5-#8 hosting Round 1 on campus; all Quarterfinals+ are neutral.",
            )
        with c2:
            default_seeds = ranked_names[:bracket_size]
            selected_teams = st.multiselect(
                f"Select {bracket_size} Teams (in Seed Order #1 → #{bracket_size})",
                options=ranked_names,
                default=default_seeds,
                max_selections=bracket_size,
                key="postseason_bracket_teams",
            )

        roster_adjs: dict[str | int, float] = {}
        if selected_teams:
            with st.expander("🩺 Optional Bowl Opt-Out / QB Adjustments (pts)", expanded=False):
                adj_cols = st.columns(3)
                for idx, t_name in enumerate(selected_teams):
                    with adj_cols[idx % 3]:
                        val = st.number_input(
                            f"#{idx + 1} {t_name}",
                            min_value=-14.0,
                            max_value=14.0,
                            value=0.0,
                            step=0.5,
                            key=f"bracket_adj_{t_name}",
                        )
                        if val != 0.0:
                            roster_adjs[name_to_id[t_name]] = float(val)

        if len(selected_teams) != bracket_size:
            st.warning(
                f"Select exactly {bracket_size} teams in seed order to run the bracket simulation "
                f"(currently {len(selected_teams)} selected)."
            )
        else:
            seed_ids = [name_to_id[t] for t in selected_teams]
            bracket_df = rankings.simulate_bracket(
                seed_ids,
                first_round_home=first_round_home,
                roster_adjustments=roster_adjs or None,
            )
            top_fav = bracket_df.sort_values("prob_champion", ascending=False).iloc[0]
            k1, k2, k3 = st.columns(3)
            k1.metric("Projected National Champion", str(top_fav["team_name"]))
            k2.metric("Title Win Probability", f"{float(top_fav['prob_champion']):.1%}")
            k3.metric("Simulated Field Size", f"{bracket_size} Teams")

            prob_cols = [c for c in bracket_df.columns if c.startswith("prob_")]
            col_cfg = {
                "seed": st.column_config.NumberColumn("Seed", format="#%d", width="small"),
                "team_name": st.column_config.TextColumn("Team", width="medium"),
                "power_rank": st.column_config.NumberColumn("Power Rank", format="#%d"),
                "power_rating": st.column_config.NumberColumn("Rating", format="%+.2f"),
            }
            for pcol in prob_cols:
                label = pcol.replace("prob_", "").title() + " %"
                col_cfg[pcol] = st.column_config.ProgressColumn(
                    label, format="%.1f%%", min_value=0.0, max_value=1.0
                )

            display_bracket = bracket_df.sort_values("prob_champion", ascending=False)
            show_cols = [c for c in col_cfg if c in display_bracket.columns]
            st.dataframe(
                display_bracket[show_cols],
                column_config=col_cfg,
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "📥 Download Bracket Simulation (CSV)",
                display_bracket.to_csv(index=False),
                file_name="postseason_bracket_simulation.csv",
                mime="text/csv",
            )

    with matrix_section:
        m1, m2 = st.columns([2.5, 1.0])
        with m1:
            matrix_teams = st.multiselect(
                "Teams to Cross-Compare (2 to 12 teams)",
                options=ranked_names,
                default=ranked_names[: min(8, len(ranked_names))],
                max_selections=12,
                key="postseason_matrix_teams",
            )
        with m2:
            matrix_neutral = st.checkbox(
                "Neutral Site Matchups",
                value=True,
                key="postseason_matrix_neutral",
            )

        if len(matrix_teams) < 2:
            st.info("Select at least 2 teams to generate the pairwise matchup matrix.")
        else:
            matrix_ids = [name_to_id[t] for t in matrix_teams]
            long_df = rankings.matchup_matrix(matrix_ids, neutral_site=matrix_neutral)
            ordered = [t for t in matrix_teams]
            prob_pivot = long_df.pivot(
                index="team_a", columns="team_b", values="win_probability"
            ).reindex(index=ordered, columns=ordered)
            spread_pivot = long_df.pivot(
                index="team_a", columns="team_b", values="projected_spread"
            ).reindex(index=ordered, columns=ordered)

            view_metric = st.radio(
                "Matrix Metric (Row Team vs Column Opponent)",
                ["Win Probability (%)", "Projected Spread (Row Team Margin)"],
                horizontal=True,
                key="postseason_matrix_metric",
            )
            if view_metric.startswith("Win"):
                formatted = prob_pivot.map(lambda v: "—" if pd.isna(v) else f"{float(v):.1%}")
                for t in ordered:
                    formatted.loc[t, t] = "—"
                st.dataframe(formatted, use_container_width=True)
            else:
                formatted = spread_pivot.map(lambda v: "—" if pd.isna(v) else f"{float(v):+.1f}")
                for t in ordered:
                    formatted.loc[t, t] = "—"
                st.dataframe(formatted, use_container_width=True)

            st.download_button(
                "📥 Download Pairwise Matchup Data (CSV)",
                long_df.to_csv(index=False),
                file_name="postseason_matchup_matrix.csv",
                mime="text/csv",
            )
