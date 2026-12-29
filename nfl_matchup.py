"""NFL player matchup analyzer. Data: nflverse (nflverse.com) and FTN Data via nflverse.

Install:  pip install streamlit pandas numpy pyarrow nflreadpy
Run:      streamlit run nfl_matchup.py  (or deploy on Streamlit Community Cloud)
"""
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

import numpy as np
import pandas as pd
import streamlit as st

os.environ["NFLREADPY_CACHE"] = "off"
import nflreadpy as nfl

SEASON = nfl.get_current_season()
HISTORY_START = 2016
OFFENSE = ["QB", "RB", "WR", "TE"]
COLS = {
    "QB": ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
           "carries", "rushing_yards", "rushing_tds"],
    "RB": ["carries", "rushing_yards", "rushing_tds", "targets", "receptions",
           "receiving_yards", "receiving_tds"],
    "WR": ["targets", "receptions", "receiving_yards", "receiving_tds", "carries", "rushing_yards"],
    "TE": ["targets", "receptions", "receiving_yards", "receiving_tds"],
    "DEF": ["def_tackles_solo", "def_tackle_assists", "def_sacks", "def_qb_hits",
            "def_interceptions", "def_pass_defended"],
    "K": ["fg_made", "fg_att", "fg_long", "pat_made", "pat_att"],
}
# Features used to decide who is "similar" (per-game averages)
SIMILAR = {
    "QB": ["attempts", "passing_yards", "passing_air_yards", "carries", "rushing_yards"],
    "RB": ["carries", "rushing_yards", "targets", "receiving_yards"],
    "WR": ["targets", "receiving_yards", "receiving_air_yards", "target_share", "air_yards_share"],
    "TE": ["targets", "receiving_yards", "receiving_air_yards", "target_share"],
    "DEF": ["def_tackles_solo", "def_tackle_assists", "def_sacks", "def_qb_hits", "def_pass_defended"],
    "K": ["fg_att", "pat_att"],
}


def pdf(frame):
    return frame.to_pandas()


@st.cache_data(ttl=3600, show_spinner="Loading schedule, rosters and box scores...")
def load_core():
    sched = pdf(nfl.load_schedules([SEASON]))
    roster = pdf(nfl.load_rosters([SEASON])).dropna(subset=["gsis_id"]).drop_duplicates("gsis_id", keep="last")
    stats = pdf(nfl.load_player_stats(list(range(HISTORY_START, SEASON + 1)), summary_level="week"))
    stats["group"] = stats["position_group"].where(stats["position_group"].isin(OFFENSE), "DEF")
    stats.loc[stats["position"] == "K", "group"] = "K"
    return sched, roster, stats


def load_seasons(loader, years, columns):
    """One season at a time, keeping only needed columns, to save memory and avoid type clashes."""
    frames = []
    for year in years:
        frame = loader([year])
        frames.append(pdf(frame.select([c for c in columns if c in frame.columns])))
    return pd.concat(frames, ignore_index=True).reindex(columns=columns)


@st.cache_resource(ttl=21600, show_spinner="Loading every play since 2016 (first run takes a while)...")
def load_plays():
    keys = ["game_id", "play_id"]
    every = range(HISTORY_START, SEASON + 1)
    keep = keys + ["season", "posteam", "defteam", "pass", "rush", "epa", "yards_gained",
                   "qb_dropback", "passer_player_id", "receiver_player_id", "rusher_player_id",
                   "pass_touchdown", "rush_touchdown", "interception"]
    plays = load_seasons(nfl.load_pbp, every, keep)
    plays = plays[(plays["pass"] == 1) | (plays["rush"] == 1)]

    # FTN charting (blitzes) starts in 2022
    ftn = load_seasons(nfl.load_ftn_charting, range(2022, SEASON + 1),
                       ["nflverse_game_id", "nflverse_play_id", "n_blitzers", "n_defense_box"])
    ftn = ftn.rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
    # Coverage charting is only released after a season ends
    part = load_seasons(nfl.load_participation, range(HISTORY_START, SEASON),
                        ["nflverse_game_id", "play_id", "defense_man_zone_type",
                         "defense_coverage_type", "defenders_in_box"])
    part = part.rename(columns={"nflverse_game_id": "game_id"})

    for extra in (ftn, part):
        plays = plays.merge(extra.drop_duplicates(keys), on=keys, how="left")
    plays["n_defense_box"] = plays["n_defense_box"].fillna(plays["defenders_in_box"])
    plays["Blitz"] = plays["n_blitzers"].map(lambda n: None if pd.isna(n) else ("Blitz" if n > 0 else "No blitz"))
    plays["Box"] = plays["n_defense_box"].map(lambda n: None if pd.isna(n) else ("8+ in box" if n >= 8 else "7 or fewer"))
    plays["Coverage"] = plays["defense_coverage_type"].replace("", np.nan)
    plays["Man/zone"] = plays["defense_man_zone_type"].replace("", np.nan)
    return plays


def rank_table(values, hardest_is_low):
    """Rank 1 = easiest matchup, 32 = toughest."""
    out = values.to_frame("Value")
    out["Rank"] = out["Value"].rank(ascending=not hardest_is_low, method="min").astype(int)
    return out.sort_values("Rank")


def difficulty(stats, plays, group, opp):
    cur = plays[plays["season"] == SEASON]
    tables = {}
    if group in OFFENSE:
        s = stats[(stats["season"] == SEASON) & (stats["season_type"] == "REG") & (stats["group"] == group)]
        allowed = s.groupby(["opponent_team", "week"])["fantasy_points_ppr"].sum().groupby("opponent_team").mean()
        tables[f"PPR points allowed to {group}s per game"] = rank_table(allowed, True)
        tables["Pass defense (EPA per play)"] = rank_table(cur[cur["pass"] == 1].groupby("defteam")["epa"].mean(), True)
        tables["Run defense (EPA per play)"] = rank_table(cur[cur["rush"] == 1].groupby("defteam")["epa"].mean(), True)
    else:
        tables["Offense overall (EPA per play)"] = rank_table(cur.groupby("posteam")["epa"].mean(), False)
        tables["Pass offense (EPA per play)"] = rank_table(cur[cur["pass"] == 1].groupby("posteam")["epa"].mean(), False)
        tables["Run offense (EPA per play)"] = rank_table(cur[cur["rush"] == 1].groupby("posteam")["epa"].mean(), False)

    st.subheader(f"1. Matchup difficulty vs {opp}")
    st.caption("1 = easiest, 32 = toughest. Current season.")
    for col, (label, t) in zip(st.columns(len(tables)), tables.items()):
        if opp in t.index:
            col.metric(label, f"#{t.loc[opp, 'Rank']} of {len(t)}", f"{t.loc[opp, 'Value']:.2f}", delta_color="off")
    with st.expander("All 32 teams"):
        for label, t in tables.items():
            st.write(label)
            st.dataframe(t, width="stretch")


def split(frame, by):
    g = frame.dropna(subset=[by]).groupby(by)
    return pd.DataFrame({
        "Plays": g.size(),
        "Yards/play": g["yards_gained"].mean(),
        "EPA/play": g["epa"].mean(),
        "TDs": g["pass_touchdown"].sum() + g["rush_touchdown"].sum(),
    })


def scheme(plays, pid, group, opp, since):
    st.subheader(f"2. Performance vs {opp}'s scheme")
    if group not in OFFENSE:
        st.info("Scheme splits cover QBs, RBs, WRs and TEs only. See the offense ranks above.")
        return
    views = []
    if group == "QB":
        passer = plays["passer_player_id"].fillna(plays["rusher_player_id"])
        views.append(("Dropbacks", plays[(plays["qb_dropback"] == 1) & (passer == pid)], ["Blitz", "Man/zone", "Coverage"]))
    else:
        views.append(("Targets", plays[plays["receiver_player_id"] == pid], ["Man/zone", "Coverage", "Blitz"]))
        if group == "RB":
            views.append(("Carries", plays[(plays["rusher_player_id"] == pid) & (plays["rush"] == 1)], ["Box"]))

    for name, mine, dims in views:
        mine = mine[mine["season"] >= since]
        for dim in dims:
            table = split(mine, dim)
            if table.empty:
                continue
            seasons = sorted(mine.dropna(subset=[dim])["season"].unique())
            # Opponent tendency: latest season that has this charting
            d = plays.dropna(subset=[dim])
            d = d[d["season"] == d["season"].max()]
            d = d[d["rush"] == 1] if name == "Carries" else d[d["pass"] == 1]
            usage = pd.crosstab(d["defteam"], d[dim], normalize="index")
            table[f"{opp} usage %"] = (usage.loc[opp] * 100).reindex(table.index) if opp in usage.index else np.nan
            ranks = usage.rank(ascending=False, method="min")
            table["Usage rank (1 = most)"] = ranks.loc[opp].reindex(table.index) if opp in ranks.index else np.nan
            st.write(f"**{name} by {dim.lower()}** (player: {', '.join(map(str, seasons))}; "
                     f"{opp} tendency: {d['season'].max()})")
            st.dataframe(table.round(2), width="stretch")
    st.caption("Small samples are noisy, so check the Plays column. Player splits use the seasons you pick; "
               "opponent usage uses the latest season charted.")


def target_share(plays, pid, team, opp, since):
    st.subheader(f"Target share against {opp}'s defensive looks")
    throws = plays[(plays["pass"] == 1) & plays["receiver_player_id"].notna()]
    mine = throws[throws["receiver_player_id"] == pid]
    # Team targets, counted only in games where this player was targeted
    games = mine[["game_id", "posteam"]].drop_duplicates()
    pool = throws.merge(games, on=["game_id", "posteam"])

    # Current QB = most throws over the team's last three games this season
    cur = throws[(throws["season"] == SEASON) & (throws["posteam"] == team)]
    recent = cur[cur["game_id"].isin(sorted(cur["game_id"].unique())[-3:])]
    passers = recent["passer_player_id"].dropna()
    if not passers.empty and st.checkbox("Only throws from the team's current quarterback",
                                         value=True, key=f"qb_{pid}"):
        pool = pool[pool["passer_player_id"] == passers.mode().iloc[0]]
    pool = pool[pool["season"] >= since]
    if pool.empty:
        st.info("No targets to show. Try unchecking the quarterback box.")
        return

    st.write(f"Overall target share: {(pool['receiver_player_id'] == pid).mean():.1%}")
    for dim in ["Coverage", "Man/zone", "Blitz"]:
        d = plays[(plays["pass"] == 1)].dropna(subset=[dim])
        d = d[d["season"] == d["season"].max()]
        usage = d[d["defteam"] == opp][dim].value_counts(normalize=True)  # most used first
        rows = []
        for look, rate in usage.items():
            faced = pool[pool[dim] == look]
            got = int((faced["receiver_player_id"] == pid).sum())
            rows.append({dim: look, f"{opp} uses it %": round(rate * 100, 1),
                         "Player targets": got, "Team targets": len(faced),
                         "Target share": f"{got / len(faced):.1%}" if len(faced) else "No throws"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Coverage covers seasons through {SEASON - 1}; blitz data runs 2022 to {SEASON}. "
               "Check the team targets count before trusting a percentage.")


@st.cache_data(ttl=1800, show_spinner="Checking injury reports...")
def load_injuries():
    return pdf(nfl.load_injuries([SEASON]))


@st.cache_data(ttl=1800, show_spinner="Looking for recent news...")
def load_news(name):
    query = urllib.parse.quote(f'"{name}" NFL when:7d')
    url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=10) as response:
        items = ET.fromstring(response.read()).findall("./channel/item")
    items.sort(key=lambda i: parsedate_to_datetime(i.findtext("pubDate")), reverse=True)
    return [(i.findtext("title"), i.findtext("link"), i.findtext("pubDate")[:16]) for i in items[:8]]


def injuries_and_news(roster, player, group, opp, week):
    st.subheader("Injuries and news")
    pid, team, pos = player["gsis_id"], player["team"], player["position"]
    positions = {pos} if group == "DEF" else {pos, "QB"}
    cols = ["full_name", "position", "report_status", "report_primary_injury", "practice_status"]
    try:
        inj = load_injuries()
        if week is not None:
            inj = inj[inj["week"] <= week]
        for title, club, keep in (
            (f"{player['full_name']}", team, lambda d: d["gsis_id"] == pid),
            (f"{team} teammates ({', '.join(sorted(positions))})", team,
             lambda d: d["position"].isin(positions) & (d["gsis_id"] != pid)),
            (f"Opponent: {opp} injury report", opp, lambda d: d["position"].notna()),
        ):
            club_rows = inj[inj["team"] == club]
            st.write(f"**{title}**")
            if club_rows.empty:
                st.write("No injury report available.")
                continue
            latest = club_rows["week"].max()
            rows = club_rows[club_rows["week"] == latest]
            rows = rows[keep(rows)]
            st.caption(f"Week {latest} report" + ("" if week is None or latest == week
                       else f". The week {week} report is not in the data yet."))
            if rows.empty:
                st.write("No one listed.")
            else:
                st.dataframe(rows[cols], hide_index=True, width="stretch")
    except Exception as error:
        st.warning(f"Injury reports could not be loaded: {error}")

    # Injured reserve and similar players often drop off the weekly report
    out = roster[(roster["team"] == team) & roster["position"].isin(positions)
                 & roster["status"].isin(["RES", "INA", "PUP", "NFI", "SUS"])]
    if not out.empty:
        st.write("**Reserve or inactive on the roster** (RES includes injured reserve)")
        st.dataframe(out[["full_name", "position", "status"]], hide_index=True, width="stretch")

    st.write("**Headlines from the past 7 days**")
    try:
        news = load_news(player["full_name"])
        if not news:
            st.write("No recent headlines found.")
        for title, link, date in news:
            safe = title.replace("[", "(").replace("]", ")").replace("$", "\\$")
            st.markdown(f"- [{safe}]({link}) ({date})")
    except Exception as error:
        st.warning(f"News could not be loaded: {error}")


def box(frame, group):
    cols = ["season", "week", "season_type", "team", "opponent_team"] + COLS[group]
    if group in OFFENSE:
        cols.append("fantasy_points_ppr")
    cols = [c for c in cols if c in frame.columns]
    return frame.sort_values(["season", "week"], ascending=False)[cols]


def similar(stats, pid, group, opp, n=8):
    feats = [f for f in SIMILAR[group] if f in stats.columns]
    cur = stats[(stats["season"] == SEASON) & (stats["group"] == group)]
    if group == "DEF":
        cur = cur[cur["position_group"].isin(cur.loc[cur["player_id"] == pid, "position_group"])]
    avg = cur.groupby("player_id")[feats].mean().fillna(0)
    avg = avg[(cur.groupby("player_id").size() >= 4) | (avg.index == pid)]
    if pid not in avg.index:
        return None
    z = (avg - avg.mean()) / avg.std().replace(0, 1)
    dist = np.sqrt(((z - z.loc[pid]) ** 2).mean(axis=1)).drop(pid).sort_values().head(30)

    rows = []
    for other, d in dist.items():
        games = cur[cur["player_id"] == other]
        for _, g in games[games["opponent_team"] == opp].iterrows():
            row = {"Player": g["player_display_name"], "Similarity": round(100 / (1 + d)), "Week": g["week"]}
            row.update({c: g[c] for c in COLS[group] if c in g})
            if group in OFFENSE:
                row["PPR"] = g["fantasy_points_ppr"]
                row["vs own avg"] = round(g["fantasy_points_ppr"] - games["fantasy_points_ppr"].mean(), 1)
            rows.append(row)
        if len({r["Player"] for r in rows}) >= n:
            break
    return pd.DataFrame(rows)


def main():
    st.set_page_config(page_title="NFL matchup analyzer", layout="wide")
    sched, roster, stats = load_core()
    labels = {r.gsis_id: f"{r.full_name} ({r.position}, {r.team})" for r in roster.itertuples()}

    # Start screen: ask for a player before showing anything else
    if st.session_state.get("pid") not in labels:
        st.title("Which player do you want to search?")
        choice = st.selectbox("Player name", sorted(labels, key=labels.get), index=None,
                              format_func=labels.get, placeholder="Type a current NFL player's name",
                              key="search")
        if choice:
            st.session_state["pid"] = choice
            st.rerun()
        return

    pid = st.session_state["pid"]
    st.button("Search another player", on_click=lambda: st.session_state.pop("pid", None))
    st.title(labels[pid])
    player = roster[roster["gsis_id"] == pid].iloc[0]
    mine = stats[stats["player_id"] == pid]
    if mine.empty:
        st.warning("No NFL box scores for this player yet (rookie without snaps, injury, or offensive lineman).")
        return
    group = mine.sort_values(["season", "week"])["group"].iloc[-1]
    team = player["team"]

    games = sched[((sched["home_team"] == team) | (sched["away_team"] == team)) & sched["home_score"].isna()]
    teams = sorted(set(sched["home_team"]) - {team})
    default = None
    if not games.empty:
        g = games.sort_values("week").iloc[0]
        default = g["away_team"] if g["home_team"] == team else g["home_team"]
        st.write(f"Week {g['week']}: {g['away_team']} at {g['home_team']}, {g['gameday']}")
    else:
        st.write("No upcoming game is on the schedule. Pick an opponent to analyze.")
    opp = st.selectbox("Opponent", teams, index=teams.index(default) if default in teams else None,
                       key=f"opp_{pid}")
    if opp is None:
        return

    plays = load_plays()
    try:
        inj = load_injuries()
        own = inj[inj["gsis_id"] == pid].sort_values("week").tail(1)
        if not own.empty and not games.empty and own["week"].iloc[0] == games["week"].min():
            row = own.iloc[0]
            status = row["report_status"] if pd.notna(row["report_status"]) else row["practice_status"]
            st.warning(f"On this week's injury report: {status} ({row['report_primary_injury']})")
    except Exception:
        pass  # the Injuries tab shows the error
    tabs = st.tabs(["Matchup", "Scheme", "History", "Game log", "Similar players", "Injuries & news"])
    with tabs[5]:
        week = None if games.empty else int(games["week"].min())
        injuries_and_news(roster, player, group, opp, week)
    with tabs[0]:
        difficulty(stats, plays, group, opp)
    with tabs[1]:
        since = st.slider("Player stats from season", HISTORY_START, SEASON, HISTORY_START, key=f"since_{pid}")
        scheme(plays, pid, group, opp, since)
        if group in ("RB", "WR", "TE"):
            target_share(plays, pid, team, opp, since)

    with tabs[2]:
        st.subheader(f"3. History vs {opp} (since {HISTORY_START})")
        history = mine[mine["opponent_team"] == opp]
        if history.empty:
            st.info("This player has not faced this team.")
        else:
            st.dataframe(box(history, group), hide_index=True, width="stretch")
    with tabs[3]:
        st.subheader(f"4. {SEASON} game log")
        season = mine[mine["season"] == SEASON]
        if season.empty:
            st.info("No games this season.")
        else:
            if group in OFFENSE:
                recent = season.sort_values("week")["fantasy_points_ppr"]
                a, b = st.columns(2)
                a.metric("PPR per game, season", f"{recent.mean():.1f}")
                b.metric("PPR per game, last 3", f"{recent.tail(3).mean():.1f}")
            st.dataframe(box(season, group), hide_index=True, width="stretch")
    with tabs[4]:
        st.subheader(f"5. Similar players vs {opp} this season")
        comps = similar(stats, pid, group, opp)
        if comps is None or comps.empty:
            st.info("Not enough data to find comparable players who have faced this team.")
        else:
            st.dataframe(comps, hide_index=True, width="stretch")
            st.caption("Similarity is based on per-game usage and production; higher is closer.")

main()
