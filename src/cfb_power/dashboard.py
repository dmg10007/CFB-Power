"""Run with python -m streamlit run src/cfb_power/dashboard.py on localhost."""

import json
import os
import queue
import threading
import time
from pathlib import Path


def _render_forecast_cards(st, pd, display_df):
    """Render game forecast cards using native Streamlit widgets for dark-mode support."""
    for idx in range(0, len(display_df), 2):
        row_cols = st.columns(2)
        for col_idx, (_, game) in enumerate(display_df.iloc[idx : idx + 2].iterrows()):
            with row_cols[col_idx]:
                home_name = game.get("home_team", "Home")
                away_name = game.get("away_team", "Away")
                fav_name = game.get("favorite") or (
                    home_name if game.get("projected_spread_home", 0.0) >= 0 else away_name
                )
                model_spr = game.get("model_spread")
                if model_spr is None or pd.isna(model_spr):
                    model_spr = -abs(game.get("projected_spread_home", 0.0))

                total_val = game.get("projected_total", 0.0)
                prob_val = game.get("home_win_probability", 0.5)
                home_pts = game.get("home_expected_points", 0.0)
                away_pts = game.get("away_expected_points", 0.0)
                kickoff = game.get("kickoff_utc", "")

                favored_str = f"{fav_name} {model_spr:+.1f}"

                with st.container(border=True):
                    notes = str(game.get("game_notes") or "").strip()
                    date_line = f"🏆 **{notes}** · 📅 {kickoff}" if notes else f"📅 {kickoff}"
                    st.markdown(date_line)
                    st.markdown(f"**{away_name}** @ **{home_name}**")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Proj Score", f"{away_pts:.0f} – {home_pts:.0f}")
                    c2.metric("Model Line", favored_str)
                    c3.metric("O/U", f"{total_val:.1f}")
                    st.caption(
                        f"Win Probability: {home_name} **{prob_val:.1%}** · "
                        f"{away_name} **{1.0 - prob_val:.1%}**"
                    )

                    m_spread_val = game.get("market_spread")
                    est_val = game.get("estimated_value")
                    val_pick = game.get("value_pick")
                    v_tier_val = game.get("value_tier")
                    if m_spread_val is not None and not pd.isna(m_spread_val):
                        val_str = (
                            f" · Value: {val_pick} (+{est_val:.1f} pts)"
                            if est_val and val_pick
                            else ""
                        )
                        tier_emoji = (
                            "🟢"
                            if v_tier_val == "Strong Value"
                            else "🟡"
                            if v_tier_val == "Moderate Value"
                            else "⚪"
                        )
                        st.caption(
                            f"**Market:** {fav_name} {m_spread_val:+.1f}{val_str} "
                            f"{tier_emoji} {v_tier_val}"
                        )


def main():
    import importlib
    import sys

    import pandas as pd
    import streamlit as st
    from dotenv import dotenv_values

    # Invalidate cached modules so code modifications take effect on page reload
    if "pytest" not in sys.modules:
        for mod in (
            "cfb_power.power_ranking",
            "cfb_power.dashboard_power",
            "cfb_power.team_names",
            "cfb_power.dashboard_service",
            "cfb_power.results_ui",
        ):
            if mod in sys.modules:
                try:
                    importlib.reload(sys.modules[mod])
                except (ImportError, TypeError):
                    pass

    from cfb_power.dashboard_power import (
        get_live_power_rankings,
        render_matchup_analyzer_tab,
        render_postseason_lab_tab,
        render_power_rankings_tab,
    )
    from cfb_power.dashboard_service import (
        TIMEZONE_MAP,
        convert_kickoff_series,
        get_timezone_abbreviation,
        read_key,
        read_timezone,
        save_key,
        save_timezone,
    )
    from cfb_power.ingestion.cfbd_client import CfbdClient
    from cfb_power.results_ui import render_results
    from cfb_power.revisions_ui import render_review
    from cfb_power.team_names import enrich_predictions_frame, resolve_team_names

    root = Path(__file__).resolve().parents[2]
    settings = dotenv_values(root / ".env")
    data_dir = Path(settings.get("CFB_DATA_DIR") or os.getenv("CFB_DATA_DIR", "data"))
    if not data_dir.is_absolute():
        data_dir = root / data_dir

    st.set_page_config(
        page_title="CFB Power - College Football Ratings & Forecasting",
        page_icon="🏈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("🏈 College Football Power Rankings & Matchup Forecaster")
    st.caption(
        "Opponent-adjusted Ridge ratings · situational efficiency analytics · weekly game forecasts"
    )

    persisted_tz = read_timezone(root)
    if "selected_tz" not in st.session_state:
        st.session_state.selected_tz = persisted_tz
    if "sidebar_tz" not in st.session_state:
        st.session_state.sidebar_tz = st.session_state.selected_tz
    if "forecast_tz" not in st.session_state:
        st.session_state.forecast_tz = st.session_state.selected_tz

    def sync_tz_from_sidebar():
        st.session_state.selected_tz = st.session_state.sidebar_tz
        st.session_state.forecast_tz = st.session_state.sidebar_tz

    def sync_tz_from_forecast():
        st.session_state.selected_tz = st.session_state.forecast_tz
        st.session_state.sidebar_tz = st.session_state.forecast_tz

    with st.sidebar:
        st.markdown("### 🏈 Controls")
        if st.button("🔄 Reload Data & Clear Cache"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

        st.markdown("---")
        st.markdown("### 🕒 Kickoff Timezone")
        st.selectbox(
            "Display Timezone",
            options=list(TIMEZONE_MAP.keys()),
            key="sidebar_tz",
            on_change=sync_tz_from_sidebar,
            help="Choose the timezone used to display kickoff times across the dashboard.",
        )

    # Load power rankings and team names
    rankings_obj, rankings_df, team_names = get_live_power_rankings(data_dir)
    if not team_names:
        team_names = resolve_team_names(data_dir)

    (
        rankings_tab,
        matchup_tab,
        postseason_tab,
        forecasts_tab,
        sunday_tab,
        results_tab,
        settings_tab,
    ) = st.tabs(
        [
            "🏆 Power Rankings",
            "⚔️ Matchup Analyzer",
            "🏟️ Postseason Lab",
            "📈 Game Forecasts",
            "🔄 Season & Postseason Update",
            "📊 Results Report",
            "⚙️ Settings",
        ]
    )

    busy = any(
        name in st.session_state and st.session_state[name][0].is_alive()
        for name in ("job", "report_job", "sunday_job")
    )

    with rankings_tab:
        render_power_rankings_tab(rankings_obj, rankings_df)

    with matchup_tab:
        render_matchup_analyzer_tab(rankings_obj, rankings_df, data_dir=data_dir)

    with postseason_tab:
        render_postseason_lab_tab(rankings_obj, rankings_df, data_dir=data_dir)

    with forecasts_tab:
        st.subheader("📈 Matchup Forecasts (Regular Season & Postseason)")
        runs = []
        for path in sorted((data_dir / "runs").glob("*/predictions_*/manifest.json"), reverse=True):
            try:
                manifest = json.loads(path.read_text())
                if manifest.get("status") == "ready":
                    runs.append((path.parent, manifest))
            except (OSError, ValueError):
                continue

        if not runs:
            st.info(
                "No published forecast runs yet. Run Update & forecast or predict-upcoming to generate forecasts."
            )
        else:
            selected = st.selectbox(
                "Select forecast run",
                range(len(runs)),
                format_func=lambda i: str(runs[i][0].relative_to(data_dir)),
            )
            run, manifest = runs[selected]

            for warning in manifest.get("warnings", []):
                st.warning(warning)

            from hashlib import sha256

            valid = all(
                (run / item["file"]).is_file()
                and sha256((run / item["file"]).read_bytes()).hexdigest() == item["sha256"]
                for item in manifest["outputs"]
            )
            if not valid:
                st.error("Run artifacts failed integrity verification; not displaying them.")
            else:
                raw_preds = pd.read_csv(run / "predictions.csv")
                preds = enrich_predictions_frame(raw_preds, team_names)

                # Slate Summary Metrics
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Games Forecasted", len(preds))
                avg_total = preds["projected_total"].mean() if "projected_total" in preds else 0.0
                m2.metric("Avg Projected Total", f"{avg_total:.1f} pts")
                avg_spread = (
                    preds["projected_spread_home"].abs().mean()
                    if "projected_spread_home" in preds
                    else 0.0
                )
                m3.metric("Avg Projected Margin", f"{avg_spread:.1f} pts")
                home_fav_pct = (
                    (preds["projected_spread_home"] > 0).mean()
                    if "projected_spread_home" in preds
                    else 0.5
                )
                m4.metric("Home Teams Favored", f"{home_fav_pct:.1%}")

                active_tz = st.session_state.selected_tz
                tz_abbrev = get_timezone_abbreviation(active_tz)

                # Filtering
                f1, f2, f3, f4 = st.columns([2.5, 1.2, 1.3, 1.0])
                with f1:
                    filter_q = st.text_input("🔍 Filter games by team name", key="forecast_filter")
                with f2:
                    only_value = st.checkbox(
                        "🎯 Value Plays Only",
                        help="Filter to matchups with ≥ 2.0 pts spread or total edge against the market",
                    )
                with f3:
                    st.selectbox(
                        "🕒 Timezone",
                        options=list(TIMEZONE_MAP.keys()),
                        key="forecast_tz",
                        on_change=sync_tz_from_forecast,
                        help="Convert kickoff times to this timezone",
                    )
                with f4:
                    view_mode = st.radio("View", ["Table", "Cards"], horizontal=True)

                display_df = preds.copy()
                if "kickoff_utc" in display_df.columns:
                    display_df["kickoff_utc"] = convert_kickoff_series(
                        display_df["kickoff_utc"], active_tz
                    )
                if only_value and "value_tier" in display_df.columns:
                    display_df = display_df[
                        display_df["value_tier"].isin(["Strong Value", "Moderate Value"])
                    ]
                if filter_q.strip():
                    display_df = display_df[
                        display_df["home_team"].str.contains(filter_q, case=False, na=False)
                        | display_df["away_team"].str.contains(filter_q, case=False, na=False)
                    ]

                pred_config = {
                    "game_notes": st.column_config.TextColumn("Bowl / Note", width="medium"),
                    "season_type": st.column_config.TextColumn("Phase", width="small"),
                    "matchup": st.column_config.TextColumn("Matchup", width="medium"),
                    "kickoff_utc": st.column_config.TextColumn(f"Kickoff ({tz_abbrev})"),
                    "favorite": st.column_config.TextColumn(
                        "Favorite", help="Projected / Market Favorite"
                    ),
                    "model_spread": st.column_config.NumberColumn(
                        "Model Spread",
                        format="%+.1f",
                        help="Model spread relative to favorite (e.g. -8.2 means favored by 8.2)",
                    ),
                    "market_spread": st.column_config.NumberColumn(
                        "Market Spread",
                        format="%+.1f",
                        help="Consensus market spread relative to favorite (e.g. -13.5)",
                    ),
                    "estimated_value": st.column_config.NumberColumn(
                        "Estimated Value",
                        format="%+.1f",
                        help="Point value/edge comparing Model vs Market spread (+ indicates value on pick)",
                    ),
                    "value_pick": st.column_config.TextColumn(
                        "Value Pick", help="Specific side with spread betting value"
                    ),
                    "projected_total": st.column_config.NumberColumn("Model Total", format="%.1f"),
                    "market_total": st.column_config.NumberColumn("Market O/U", format="%.1f"),
                    "total_edge": st.column_config.NumberColumn(
                        "Total Edge",
                        format="%+.1f",
                        help="Positive = Edge on OVER; Negative = Edge on UNDER",
                    ),
                    "value_tier": st.column_config.TextColumn(
                        "Value Tier", width="small", help="Value rating relative to market line"
                    ),
                    "home_expected_points": st.column_config.NumberColumn(
                        "Home Proj Pts", format="%.1f"
                    ),
                    "away_expected_points": st.column_config.NumberColumn(
                        "Away Proj Pts", format="%.1f"
                    ),
                    "home_win_probability": st.column_config.ProgressColumn(
                        "Home Win %", format="%.1f%%", min_value=0.0, max_value=1.0
                    ),
                    "low_history": st.column_config.CheckboxColumn("Low History"),
                }

                if view_mode == "Table":
                    cols_to_show = [c for c in pred_config.keys() if c in display_df.columns]
                    st.dataframe(
                        display_df[cols_to_show],
                        column_config=pred_config,
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    # Visual Card View
                    st.markdown("#### Game Forecast Cards")
                    _render_forecast_cards(st, pd, display_df)

                with st.expander("Skipped games & exclusions"):
                    st.dataframe(pd.read_csv(run / "skipped.csv"), use_container_width=True)

                st.markdown("---")
                dl1, dl2, dl3 = st.columns(3)
                with dl1:
                    st.download_button(
                        "📥 Download predictions.csv",
                        preds.to_csv(index=False),
                        file_name="predictions.csv",
                        mime="text/csv",
                    )
                with dl2:
                    st.download_button(
                        "📥 Download skipped.csv",
                        (run / "skipped.csv").read_bytes(),
                        file_name="skipped.csv",
                    )
                with dl3:
                    if (run / "upcoming_predictions.xlsx").is_file():
                        st.download_button(
                            "📥 Download upcoming_predictions.xlsx",
                            (run / "upcoming_predictions.xlsx").read_bytes(),
                            file_name="upcoming_predictions.xlsx",
                        )

    with sunday_tab:
        st.subheader("🔄 Season, Final Set & Postseason Update")
        st.caption(
            "Run weekly regular-season updates, lock in a final end-of-season set of Power Rankings, "
            "or ingest and forecast the non-weekly postseason Bowl & CFP slate."
        )
        mode_choice = st.radio(
            "Update Mode",
            [
                "Final Season Set (End of Season / Lock Rankings)",
                "Postseason (Bowls & CFP - Non-Weekly)",
                "Weekly Regular Season Update",
            ],
            horizontal=True,
            key="update_mode_choice",
        )
        selected_mode = (
            "final"
            if mode_choice.startswith("Final")
            else ("postseason" if mode_choice.startswith("Postseason") else "weekly")
        )

        u_comp: int | None = None
        u_next: int | None = None
        u_comp_stype = "regular"

        if selected_mode == "weekly":
            col1, col2, col3 = st.columns(3)
            with col1:
                u_season = int(
                    st.number_input(
                        "Season", min_value=2000, max_value=2100, value=2026, key="sunday_season"
                    )
                )
            with col2:
                u_comp = int(
                    st.number_input(
                        "Completed Week", min_value=1, max_value=25, value=15, key="sunday_comp"
                    )
                )
            with col3:
                u_next = int(
                    st.number_input(
                        "Upcoming Week to Forecast",
                        min_value=1,
                        max_value=25,
                        value=16,
                        key="sunday_next",
                    )
                )
        elif selected_mode == "final":
            col1, col2, col3 = st.columns(3)
            with col1:
                u_season = int(
                    st.number_input(
                        "Season", min_value=2000, max_value=2100, value=2026, key="sunday_season"
                    )
                )
            with col2:
                u_comp_stype = st.selectbox(
                    "Final Set Scope",
                    ["regular", "postseason"],
                    key="final_scope_type",
                    help="Choose 'regular' after Conference Championships / Army-Navy, or 'postseason' after the National Championship.",
                )
            with col3:
                include_week = st.checkbox(
                    "Specify final regular week",
                    value=False,
                    key="final_has_week",
                    disabled=u_comp_stype == "postseason",
                )
                if include_week and u_comp_stype == "regular":
                    u_comp = int(
                        st.number_input(
                            "Final Completed Week",
                            min_value=1,
                            max_value=25,
                            value=15,
                            key="final_comp_week",
                        )
                    )
        else:
            col1, col2 = st.columns(2)
            with col1:
                u_season = int(
                    st.number_input(
                        "Season", min_value=2000, max_value=2100, value=2026, key="sunday_season"
                    )
                )
            with col2:
                wrap_reg = st.checkbox(
                    "Also finalize a regular-season week first",
                    value=False,
                    key="postseason_wrap_reg",
                    help="Check this on Selection Sunday if the final regular-season week (e.g. Week 15) hasn't been ingested yet.",
                )
                if wrap_reg:
                    u_comp = int(
                        st.number_input(
                            "Final Regular Week",
                            min_value=1,
                            max_value=25,
                            value=15,
                            key="postseason_reg_week",
                        )
                    )

        u_offline = st.checkbox(
            "Offline Mode (Use existing downloaded dataset; skip CFBD API calls)",
            value=False,
            key="sunday_offline",
            help="Enable this to calibrate, finalize rankings, and forecast using previously saved snapshots without making live CFBD API requests.",
        )

        btn_label = (
            "🏁 Run Final Season Rankings & Export"
            if selected_mode == "final"
            else (
                "🏟️ Run Postseason Update & Bowl/CFP Forecasts"
                if selected_mode == "postseason"
                else "🚀 Run Sunday Model Update & Forecast"
            )
        )
        if st.button(btn_label, disabled=busy, key="btn_sunday_update"):
            events = queue.Queue()
            secret = read_key(root)

            def update_worker():
                try:
                    from cfb_power.weekly_update import run_sunday_update

                    res = run_sunday_update(
                        data_dir=data_dir,
                        season=u_season,
                        completed_week=u_comp,
                        upcoming_week=u_next,
                        api_key=secret if secret else None,
                        emit=lambda m: events.put(("log", m)),
                        offline=u_offline,
                        mode=selected_mode,
                        completed_season_type=u_comp_stype,
                    )
                    events.put(("done", res))
                except Exception as exc:
                    events.put(("error", str(exc)))

            thread = threading.Thread(target=update_worker, daemon=True)
            st.session_state.sunday_job = (thread, events)
            st.session_state.sunday_messages = []
            thread.start()
            st.rerun()

        if "sunday_job" in st.session_state:
            thread, events = st.session_state.sunday_job
            while True:
                try:
                    kind, message = events.get_nowait()
                    if kind == "done":
                        st.session_state.sunday_result = message
                        st.session_state.sunday_messages.append(
                            ("done", "Update cycle finished successfully!")
                        )
                    else:
                        st.session_state.sunday_messages.append((kind, message))
                except queue.Empty:
                    break

            for kind, message in st.session_state.sunday_messages:
                if kind == "error":
                    st.error(message)
                    if "429" in message or "quota exceeded" in message.lower():
                        st.info(
                            "💡 **CFBD API Monthly Quota Exceeded**: Your CFBD account has hit its monthly request quota. "
                            "Check **'Offline Mode'** above to run calibration, final rankings, and forecasts using your existing downloaded dataset."
                        )
                elif kind == "done":
                    st.success(message)
                else:
                    st.write(f"• {message}")

            if thread.is_alive():
                st.caption("Running update and calibration...")
                time.sleep(1)
                st.rerun()

        if "sunday_result" in st.session_state:
            res = st.session_state.sunday_result
            st.markdown("---")
            eval_heading = (
                f"📊 Week {res.completed_week} Performance vs Actual Results"
                if res.completed_week is not None
                else f"📊 Season {res.season} Evaluation"
            )
            st.subheader(eval_heading)
            if res.evaluation and "winner_accuracy" in res.evaluation:
                ev = res.evaluation
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Winner Accuracy", f"{ev.get('winner_accuracy', 0.0):.1%}")
                c2.metric("Margin MAE", f"{ev.get('margin_mae', 0.0):.1f} pts")
                c3.metric("Total MAE", f"{ev.get('total_mae', 0.0):.1f} pts")
                c4.metric("Brier Score", f"{ev.get('brier_score', 0.0):.3f}")
            else:
                st.info("No prior forecasts recorded for evaluation; score comparison skipped.")

            st.subheader("⚙️ Model Calibration Updates")
            cal = res.calibration
            cc1, cc2, cc3 = st.columns(3)
            cc1.metric("Calibrated Home Advantage", f"+{cal.get('calibrated_hfa', 2.5):.2f} pts")
            cc2.metric("Margin Residual Std", f"{cal.get('margin_std', 13.5):.2f}")
            cc3.metric("Season Games Sample", f"{cal.get('sample_size', 0)}")

            if res.forecast_dir is not None:
                slate_lbl = (
                    "Postseason"
                    if res.mode == "postseason" or res.upcoming_season_type == "postseason"
                    else f"Week {res.upcoming_week}"
                )
                st.success(
                    f"{slate_lbl} forecasts ({res.upcoming_predictions_count} games) published to {res.forecast_dir.name} and exported to Excel workbook!"
                )
            elif res.final_rankings_dir is not None:
                st.success(
                    f"Final Power Rankings ({res.rankings_count} teams) saved to {res.final_rankings_dir.name} and exported to Excel workbook!"
                )

            if res.workbook_path and Path(res.workbook_path).is_file():
                st.download_button(
                    "📥 Download Master Excel Workbook (cfb_forecast_export.xlsx)",
                    Path(res.workbook_path).read_bytes(),
                    file_name=Path(res.workbook_path).name,
                    key="dl_master_workbook_after_update",
                )

        st.markdown("---")
        with st.expander("🔍 Snapshot & Revision Audit (Offline / Advanced)", expanded=False):
            st.caption(
                "Inspect local snapshots or manually approve conflicting revisions without making live CFBD API calls."
            )
            render_review(data_dir, busy)

    with results_tab:
        render_results(root, data_dir, busy)

    with settings_tab:
        st.subheader("⚙️ Settings & API Configuration")
        st.warning(
            "The key is stored as plaintext in your local .env, owner-readable only. Never share that file."
        )
        st.write("API key saved" if read_key(root) else "No API key configured")
        with st.form("credentials", clear_on_submit=True):
            key = st.text_input("CFBD API key", type="password")
            save = st.form_submit_button("Save key", disabled=busy)
        if save:
            try:
                save_key(root, key)
                st.success("API key saved. Future dashboard requests use this key.")
            except Exception:
                st.error("Could not save key. Check input and project-folder permissions.")
        if st.button("Test saved key", disabled=busy):
            try:
                saved = read_key(root)
                if not saved:
                    raise ValueError("Missing key")
                CfbdClient(api_key=saved).get_json("/teams", {"classification": "fbs"})
                st.success("API request succeeded.")
            except Exception:
                st.error(
                    "Key test failed. Check the saved key, connection, and CFBD account quota."
                )

        st.markdown("---")
        st.subheader("🕒 Default Kickoff Timezone")
        st.caption("Configure the default kickoff timezone loaded on dashboard startup.")
        current_persisted_tz = read_timezone(root)
        current_idx = (
            list(TIMEZONE_MAP.keys()).index(current_persisted_tz)
            if current_persisted_tz in TIMEZONE_MAP
            else 0
        )
        with st.form("tz_preferences"):
            saved_tz = st.selectbox(
                "Default Timezone",
                options=list(TIMEZONE_MAP.keys()),
                index=current_idx,
            )
            save_tz_btn = st.form_submit_button("Save default timezone", disabled=busy)
        if save_tz_btn:
            try:
                save_timezone(root, saved_tz)
                st.session_state.selected_tz = saved_tz
                st.session_state.sidebar_tz = saved_tz
                st.session_state.forecast_tz = saved_tz
                st.success(f"Default timezone saved as {saved_tz}.")
            except Exception as exc:
                st.error(f"Could not save timezone preference: {exc}")


if __name__ == "__main__":
    main()
