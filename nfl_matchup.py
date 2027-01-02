"""NFL player matchup analyzer. Data: nflverse (nflverse.com) and FTN Data via nflverse.

Install:  pip install streamlit pandas numpy pyarrow nflreadpy
Run:      streamlit run nfl_matchup.py  (or deploy on Streamlit Community Cloud)
"""
import json
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import numpy as np
import pandas as pd
import streamlit as st

from extras import nfl_context
from lineups import show_lineups
from line_check import games_view, popular_bets, line_checker, price_board, without_teammates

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


PROP_STATS = {
    "Passing yards": ["passing_yards"], "Passing TDs": ["passing_tds"], "Completions": ["completions"],
    "Pass attempts": ["attempts"], "Interceptions thrown": ["passing_interceptions"],
    "Rushing yards": ["rushing_yards"], "Rush attempts": ["carries"],
    "Receiving yards": ["receiving_yards"], "Receptions": ["receptions"],
    "Rush + receiving yards": ["rushing_yards", "receiving_yards"],
    "Rush + receiving TDs": ["rushing_tds", "receiving_tds"],
    "Field goals made": ["fg_made"], "Sacks": ["def_sacks"],
    "Tackles + assists": ["def_tackles_solo", "def_tackle_assists"],
}
# Put the stats that fit each position first
FIRST_STAT = {"QB": "Passing yards", "RB": "Rushing yards", "WR": "Receiving yards",
              "TE": "Receiving yards", "K": "Field goals made", "DEF": "Tackles + assists"}


@st.cache_data(ttl=21600)
def load_all_schedules():
    return nfl.load_schedules(list(range(2016, nfl.get_current_season() + 1))).to_pandas()


def pdf(frame):
    return frame.to_pandas()


def add_snaps(stats):
    """Add 'Snap %': offense, defense or special teams share depending on the player."""
    try:
        cols = ["season", "week", "pfr_player_id", "offense_pct", "defense_pct", "st_pct"]
        snaps = pd.concat([pdf(nfl.load_snap_counts([year]).select(cols))
                           for year in range(HISTORY_START, SEASON + 1)], ignore_index=True)
        ids = pdf(nfl.load_players()).dropna(subset=["gsis_id", "pfr_id"])[["gsis_id", "pfr_id"]]
        snaps = snaps.merge(ids.drop_duplicates("pfr_id"), left_on="pfr_player_id", right_on="pfr_id")
        snaps = snaps.drop_duplicates(["gsis_id", "season", "week"])
        stats = stats.merge(snaps[["gsis_id", "season", "week", "offense_pct", "defense_pct", "st_pct"]],
                            left_on=["player_id", "season", "week"], right_on=["gsis_id", "season", "week"],
                            how="left")
        share = stats["offense_pct"].where(stats["group"] != "DEF", stats["defense_pct"])
        share = share.where(stats["group"] != "K", stats["st_pct"])
        return stats.assign(**{"Snap %": (100 * share).round()}).drop(
            columns=["gsis_id", "offense_pct", "defense_pct", "st_pct"])
    except Exception as error:
        st.warning(f"Snap counts could not be loaded: {error}")
        return stats.assign(**{"Snap %": float("nan")})


@st.cache_data(ttl=3600, show_spinner="Loading schedule, rosters and box scores...")
def load_core():
    sched = pdf(nfl.load_schedules([SEASON]))
    roster = pdf(nfl.load_rosters([SEASON])).dropna(subset=["gsis_id"]).drop_duplicates("gsis_id", keep="last")
    stats = pdf(nfl.load_player_stats(list(range(HISTORY_START, SEASON + 1)), summary_level="week"))
    stats["group"] = stats["position_group"].where(stats["position_group"].isin(OFFENSE), "DEF")
    stats.loc[stats["position"] == "K", "group"] = "K"
    stats = add_snaps(stats)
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
                   "pass_touchdown", "rush_touchdown", "interception", "yardline_100", "air_yards"]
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


@st.cache_data(ttl=21600, max_entries=50, show_spinner="Counting pass-play snaps...")
def route_share(pid):
    """'Routes': pass plays the player was on the field for, by game.

    Built from on-field player lists, so a snap spent pass blocking still counts.
    """
    flags = load_plays()[["game_id", "play_id", "qb_dropback"]]
    frames = []
    for year in range(HISTORY_START, SEASON + 1):
        try:
            part = load_seasons(nfl.load_participation, [year], ["nflverse_game_id", "play_id", "offense_players"])
        except Exception:
            continue  # this season has not been released
        frames.append(part[part["offense_players"].astype(str).str.contains(pid, regex=False)])
    empty = pd.DataFrame(columns=["season", "week", "Routes"])
    if not frames:
        return empty
    on_field = pd.concat(frames).rename(columns={"nflverse_game_id": "game_id"})
    on_field = on_field.merge(flags, on=["game_id", "play_id"])
    if on_field.empty:
        return empty
    ids = on_field["game_id"].str.split("_", expand=True)
    on_field = on_field.assign(season=ids[0].astype(int), week=ids[1].astype(int))
    count = on_field.groupby(["season", "week"])["qb_dropback"].sum()
    return count.round().rename("Routes").reset_index()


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

    st.subheader(f"Matchup difficulty vs {opp}")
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


def scheme(plays, pid, group, opp, since, position_ids):
    st.subheader(f"Performance vs {opp}'s scheme")
    if group not in OFFENSE:
        st.info("Scheme splits cover QBs, RBs, WRs and TEs only. See the offense ranks above.")
        return
    views = []
    if group == "QB":
        passer = plays["passer_player_id"].fillna(plays["rusher_player_id"])
        views.append(("Dropbacks", plays[(plays["qb_dropback"] == 1) & (passer == pid)], ["Blitz", "Man/zone", "Coverage"]))
        # Scrambles and designed runs
        views.append(("Rushes", plays[plays["rusher_player_id"] == pid], ["Blitz", "Man/zone", "Coverage", "Box"]))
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
            if name in ("Rushes", "Carries"):
                table.insert(1, "Rush yards", mine.dropna(subset=[dim]).groupby(dim)["yards_gained"].sum())
            seasons = sorted(mine.dropna(subset=[dim])["season"].unique())
            # Opponent tendency against this position, latest charted season
            d = plays.dropna(subset=[dim])
            d = d[d["season"] == d["season"].max()]
            if name == "Dropbacks":
                who = d["passer_player_id"].fillna(d["rusher_player_id"])
            else:
                who = d["rusher_player_id" if name in ("Rushes", "Carries") else "receiver_player_id"]
            d = d[who.isin(position_ids)]
            usage = pd.crosstab(d["defteam"], d[dim], normalize="index")
            if opp in usage.index:
                table[f"{opp} usage vs {group}s %"] = (usage.loc[opp] * 100).reindex(table.index)
                ranks = usage.rank(ascending=False, method="min")
                table["Usage rank (1 = most)"] = ranks.loc[opp].reindex(table.index)
                allowed = d.groupby(["defteam", dim])["epa"].mean().unstack()
                table[f"EPA {opp} allows to {group}s"] = allowed.loc[opp].reindex(table.index)
                easy = allowed.rank(ascending=False, method="min")
                table["Matchup rank (1 = easiest)"] = easy.loc[opp].reindex(table.index)
            st.write(f"**{name} by {dim.lower()}** (player: {', '.join(map(str, seasons))}; "
                     f"{opp} tendency: {d['season'].max()})")
            st.dataframe(table.round(2), width="stretch")
    st.caption("Small samples are noisy, so check the Plays column. Player splits use the seasons you pick; "
               "opponent usage uses the latest season charted.")


def target_share(plays, pid, team, opp, since, position_ids):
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
        usage = d[(d["defteam"] == opp) & d["receiver_player_id"].isin(position_ids)][dim].value_counts(normalize=True)  # most used first
        rows = []
        for look, rate in usage.items():
            faced = pool[pool[dim] == look]
            got = int((faced["receiver_player_id"] == pid).sum())
            rows.append({dim: look, f"{opp} usage at this position %": round(rate * 100, 1),
                         "Player targets": got, "Team targets": len(faced),
                         "Target share": f"{got / len(faced):.1%}" if len(faced) else "No throws"})
        if not any(row["Team targets"] for row in rows):
            seasons = ", ".join(str(int(y)) for y in sorted(pool["season"].unique()))
            st.info(f"No {dim.lower()} table: none of the counted throws ({seasons}) have {dim.lower()} "
                    f"charted. Coverage for {SEASON} isn't released until after the season. Unchecking the "
                    "quarterback box or moving the season slider back may add older throws.")
            continue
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


def averages(games, group):
    """Per-game yards, catches (completions for QBs) and PPR points."""
    parts = {"QB": [("passing_yards", "pass yards"), ("completions", "completions"), ("rushing_yards", "rush yards")],
             "RB": [("rushing_yards", "rush yards"), ("receiving_yards", "receiving yards"), ("receptions", "receptions")]}
    stats = parts.get(group, [("receiving_yards", "receiving yards"), ("receptions", "receptions")])
    text = [f"{games[column].fillna(0).mean():.1f} {label}" for column, label in stats]
    return ", ".join(text + [f"{games['fantasy_points_ppr'].mean():.1f} PPR"])


def matchup_summary(stats, plays, roster, player, group, opp, week):
    st.subheader("Matchup summary")
    pid, team = player["gsis_id"], player["team"]
    mine = stats[stats["player_id"] == pid].sort_values(["season", "week"])
    season, history = mine[mine["season"] == SEASON], mine[mine["opponent_team"] == opp]
    lines = []
    if group in OFFENSE:
        ranks = defense_ranks(stats, group)
        if opp in ranks.index:
            lines.append(f"**Matchup:** {opp} ranks #{ranks[opp]} of {len(ranks)} against {group}s (1 = easiest).")
        if len(season):
            lines.append(f"**Form (per game):** {averages(season, group)} this season.")
            lines.append(f"**Last 3 (per game):** {averages(season.tail(3), group)}.")
        if len(history):
            lines.append(f"**History (per game):** {averages(history, group)} across {len(history)} games vs {opp} since 2016.")

        # Most-used look against this position, and how the player has done against it
        ids = set(stats.loc[stats["group"] == group, "player_id"])
        passer = plays["passer_player_id"].fillna(plays["rusher_player_id"])
        is_mine = (passer == pid) & (plays["qb_dropback"] == 1) if group == "QB" else plays["receiver_player_id"] == pid
        theirs = passer.isin(ids) if group == "QB" else plays["receiver_player_id"].isin(ids)
        for dim in ["Coverage", "Blitz"]:
            d = plays[theirs & plays[dim].notna()]
            d = d[(d["season"] == d["season"].max()) & (d["defteam"] == opp)]
            if d.empty:
                continue
            look = "Blitz" if dim == "Blitz" else d[dim].mode().iloc[0]
            rate = (d[dim] == look).mean()
            faced = plays[is_mine & (plays[dim] == look) & (plays["season"] >= SEASON - 1)]
            result = (f"the player averages {faced['yards_gained'].mean():.1f} yards and "
                      f"{faced['epa'].mean():.2f} EPA on {len(faced)} plays against it since {SEASON - 1}"
                      if len(faced) else "the player has no recent plays against it")
            lines.append(f"**{dim}:** {opp} used {look.replace('_', ' ').title()} {rate:.0%} of the time; {result}.")
        comps = similar(stats, pid, group, opp)
        if comps is not None and not comps.empty:
            lines.append(f"**Similar players:** {comps['vs own avg'].mean():+.1f} PPR vs their own averages "
                         f"against {opp} ({len(comps)} games).")
    else:
        lines.append(f"**Sample:** {len(season)} games this season and {len(history)} against {opp} since 2016.")
    try:
        inj = load_injuries()
        if week is not None:
            inj = inj[inj["week"] == week]
        own = inj[inj["gsis_id"] == pid]
        out = inj[(inj["team"] == team) & inj["report_status"].isin(["Out", "Doubtful"])
                  & inj["position"].isin([player["position"], "QB"]) & (inj["gsis_id"] != pid)]
        status = own["report_status"].dropna()
        lines.append(f"**Health:** {status.iloc[0] if len(status) else 'no game status listed'}. "
                     f"Key teammates out or doubtful: {', '.join(out['full_name']) or 'none listed'}.")
    except Exception:
        lines.append("**Health:** injury report unavailable.")
    st.markdown("\n".join(f"- {line}" for line in lines))


def box(frame, group):
    cols = ["season", "week", "season_type", "team", "opponent_team", "Snap %", "Routes"] + COLS[group]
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
            row["Snap %"] = g.get("Snap %")
            row.update({c: g[c] for c in COLS[group] if c in g})
            if group in OFFENSE:
                row["PPR"] = g["fantasy_points_ppr"]
                row["vs own avg"] = round(g["fantasy_points_ppr"] - games["fantasy_points_ppr"].mean(), 1)
            rows.append(row)
        if len({r["Player"] for r in rows}) >= n:
            break
    return pd.DataFrame(rows)


MARKETS = {"player_pass_yds": ("Passing yards", "passing_yards"),
           "player_rush_yds": ("Rushing yards", "rushing_yards"),
           "player_reception_yds": ("Receiving yards", "receiving_yards"),
           "player_receptions": ("Receptions", "receptions")}
ODDS_URL = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl/events"


def upcoming(sched):
    """Next week on the schedule and each team's opponent in it."""
    games = sched[sched["home_score"].isna()]
    if games.empty:
        return None, {}
    week = int(games["week"].min())
    games = games[games["week"] == week]
    opponents = dict(zip(games["home_team"], games["away_team"]))
    opponents.update(zip(games["away_team"], games["home_team"]))
    return week, opponents


def defense_ranks(stats, group):
    """1 = allows the most PPR points to this position (easiest)."""
    s = stats[(stats["season"] == SEASON) & (stats["season_type"] == "REG") & (stats["group"] == group)]
    allowed = s.groupby(["opponent_team", "week"])["fantasy_points_ppr"].sum().groupby("opponent_team").mean()
    return allowed.rank(ascending=False, method="min").astype(int)


def starting_qbs(sched, roster, status):
    """Each team's most recent starting QB who is still active and not ruled out or doubtful."""
    active = set(zip(roster.loc[roster["status"] == "ACT", "gsis_id"], roster.loc[roster["status"] == "ACT", "team"]))
    starters = {}
    for g in sched[sched["home_score"].notna()].sort_values("week", ascending=False).itertuples():
        for team, qb in ((g.home_team, g.home_qb_id), (g.away_team, g.away_qb_id)):
            if team not in starters and (qb, team) in active and status.get(qb) not in ("Out", "Doubtful"):
                starters[team] = qb
    return set(starters.values())


def top_players(roster, stats, status):
    """RB1, WR1, WR2 and TE1 by opportunities (carries + targets) over each team's last three games."""
    season = stats[stats["season"] == SEASON]
    weeks = season[["team", "week"]].drop_duplicates().sort_values("week").groupby("team").tail(3)
    recent = season.merge(weeks, on=["team", "week"])
    recent = recent.assign(opps=recent["carries"].fillna(0) + recent["targets"].fillna(0))
    totals = recent.groupby(["team", "player_id"], as_index=False)["opps"].sum()

    healthy = roster[(roster["status"] == "ACT") & ~roster["gsis_id"].isin(
        [pid for pid, s in status.items() if s in ("Out", "Doubtful")])]
    totals = totals.merge(healthy[["gsis_id", "team", "position"]],
                          left_on=["player_id", "team"], right_on=["gsis_id", "team"])
    chosen = set()
    for position, count in (("RB", 1), ("WR", 2), ("TE", 1)):
        top = totals[totals["position"] == position].sort_values("opps", ascending=False)
        chosen |= set(top.groupby("team").head(count)["player_id"])
    return chosen


def best_matchups(sched, roster, stats):
    week, opponents = upcoming(sched)
    if week is None:
        st.info("No upcoming games on the schedule.")
        return
    st.caption(f"Week {week}. Matchups ranked by PPR points the defense allows to the position. "
               "1 = easiest, 32 = hardest.")
    everyone = st.checkbox("Include backups", key="backups")
    avg = stats[stats["season"] == SEASON].groupby("player_id")["fantasy_points_ppr"].agg(["mean", "size"])
    try:
        inj = load_injuries()
        status = inj[inj["week"] == week].set_index("gsis_id")["report_status"].dropna().to_dict()
    except Exception:
        status = {}
        st.warning("Injury report unavailable, so injured players may be listed.")
    starters = starting_qbs(sched, roster, status) | top_players(roster, stats, status)
    by_game = st.container()
    st.subheader("All matchups by position")
    every_tab, *position_tabs = st.tabs(["All positions", *OFFENSE])
    combined = []
    for col, group in zip(position_tabs, OFFENSE):
        ranks = defense_ranks(stats, group)
        rows = []
        for r in roster[(roster["position"] == group) & (roster["status"] == "ACT")].itertuples():
            if not everyone and r.gsis_id not in starters:
                continue
            opp = opponents.get(r.team)
            if opp not in ranks.index or r.gsis_id not in avg.index:
                continue
            if status.get(r.gsis_id) in ("Out", "Doubtful"):
                continue
            rows.append({"Matchup rank": ranks[opp], "Player": r.full_name, "Position": group, "Team": r.team, "Opponent": opp,
                         "PPR per game": round(avg.loc[r.gsis_id, "mean"], 1),
                         "Games": int(avg.loc[r.gsis_id, "size"]), "Injury": status.get(r.gsis_id, "")})
        with col:
            if rows:
                table = pd.DataFrame(rows).sort_values(["Matchup rank", "PPR per game"], ascending=[True, False])
                st.dataframe(table, hide_index=True, width="stretch")
            else:
                st.info("No players to show.")
        combined += rows
    with by_game:
        st.subheader(f"Week {week} games")
        slate = []
        for g in sched[sched["week"] == week].sort_values("gameday").itertuples():
            note = g.gameday if pd.isna(g.home_score) else f"Final {g.away_score:.0f}-{g.home_score:.0f}"
            slate.append((g.away_team, g.home_team, note))
        games_view(slate, combined, "PPR per game")
    with every_tab:
        if combined:
            st.dataframe(pd.DataFrame(combined).sort_values(["Matchup rank", "PPR per game"], ascending=[True, False]),
                         hide_index=True, width="stretch")


def get_json(url, **params):
    with urllib.request.urlopen(f"{url}?{urllib.parse.urlencode(params)}", timeout=15) as response:
        return json.load(response)


@st.cache_data(ttl=3600, show_spinner=False)
def load_events(key):
    return get_json(ODDS_URL, apiKey=key)


@st.cache_data(ttl=3600, show_spinner="Loading prop lines...")
def load_props(key, event_id):
    return get_json(f"{ODDS_URL}/{event_id}/odds", apiKey=key, regions="us",
                    markets=",".join(MARKETS), oddsFormat="decimal")


def clean(name):
    words = "".join(c for c in name.lower() if c.isalnum() or c == " ").split()
    return " ".join(w for w in words if w not in ("jr", "sr", "ii", "iii", "iv"))


def prop_lines(stats):
    try:
        key = st.secrets["ODDS_API_KEY"]
    except Exception:
        st.info("To see prop lines, get a free key at the-odds-api.com and add it in your Streamlit "
                "app's Secrets as ODDS_API_KEY.")
        return
    try:
        now = datetime.now(timezone.utc)
        events = {}
        for e in load_events(key):
            start = datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00"))
            if now < start < now + timedelta(days=8):
                events[e["id"]] = f"{e['away_team']} at {e['home_team']}"
        picked = st.multiselect("Games (each one uses API credits)", list(events), format_func=events.get)
        if not picked:
            return
        probs = {}
        for event_id in picked:
            for book in load_props(key, event_id).get("bookmakers", []):
                for market in book["markets"]:
                    sides = {}
                    for o in market["outcomes"]:
                        sides.setdefault((o["description"], o.get("point")), {})[o["name"]] = o["price"]
                    for (name, line), price in sides.items():
                        if line is not None and {"Over", "Under"} <= price.keys():
                            over, under = 1 / price["Over"], 1 / price["Under"]
                            # Dividing by the total removes the sportsbook's margin
                            probs.setdefault((name, market["key"], line), []).append(over / (over + under))
    except Exception as error:
        st.warning(f"Prop lines could not be loaded: {error}")
        return

    price_board([load_props(key, event_id) for event_id in picked])
    season = stats[stats["season"] == SEASON]
    names = season["player_display_name"].map(clean)
    rows = []
    for (name, market, line), values in probs.items():
        label, column = MARKETS[market]
        games = season.loc[names == clean(name), column].dropna()
        if len(games) < 6:
            continue
        over = sum(values) / len(values)
        side = "Over" if over >= 0.5 else "Under"
        hits = (games > line) if side == "Over" else (games < line)
        rows.append({"Player": name, "Prop": label, "Pick": side, "Line": line,
                     "Market chance %": round(100 * max(over, 1 - over), 1),
                     "Season hit rate %": round(100 * hits.mean(), 1),
                     "Games": len(games), "Books": len(values)})
    if not rows:
        st.info("No lines posted yet for these games, or no players with 6 or more games.")
        return
    order = st.radio("Sort by", ["Market chance %", "Season hit rate %"], horizontal=True)
    st.dataframe(pd.DataFrame(rows).sort_values(order, ascending=False), hide_index=True, width="stretch")
    st.caption("These are estimates, not predictions. Market chance comes from the sportsbooks' prices; "
               "hit rate is how often the player cleared this line this season. A likely pick is not "
               "necessarily a profitable one. Sports betting is not legal in Hawaii.")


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
        matchups, props, popular = st.tabs(["Best matchups", "Prop lines", "Popular bets"])
        with popular:
            popular_bets("NFL", roster["full_name"].dropna())
        with matchups:
            best_matchups(sched, roster, stats)
        with props:
            prop_lines(stats)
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
    routes = route_share(pid).astype({"season": int, "week": int})
    mine = mine.merge(routes, on=["season", "week"], how="left")
    try:
        inj = load_injuries()
        own = inj[inj["gsis_id"] == pid].sort_values("week").tail(1)
        if not own.empty and not games.empty and own["week"].iloc[0] == games["week"].min():
            row = own.iloc[0]
            status = row["report_status"] if pd.notna(row["report_status"]) else row["practice_status"]
            st.warning(f"On this week's injury report: {status} ({row['report_primary_injury']})")
    except Exception:
        pass  # the Injuries tab shows the error
    tabs = st.tabs(["Matchup", "Scheme", "Game log", "Similar players", "Injuries & news", "Prop line", "Without teammates"])
    with tabs[6]:
        without_teammates(stats[stats["team"] == team].merge(routes, on=["season", "week"], how="left"), pid, team, SEASON, PROP_STATS,
                          ("player_id", "player_display_name", "team", "week"), pid)
    with tabs[5]:
        ordered = dict(sorted(PROP_STATS.items(), key=lambda item: item[0] != FIRST_STAT[group]))
        schedules = load_all_schedules()
        homes = set(zip(schedules["season"], schedules["week"], schedules["home_team"]))
        located = mine.assign(home_away=["home" if k in homes else "away"
                                         for k in zip(mine["season"], mine["week"], mine["team"])])
        notes = []
        try:
            inj = load_injuries()
            if not games.empty:
                inj = inj[inj["week"] == games["week"].min()]
            status = inj.loc[inj["gsis_id"] == pid, "report_status"].dropna()
            if len(status):
                notes.append(f"Player is listed as {status.iloc[0]}. Wait for final news.")
            out = inj[(inj["team"] == team) & inj["report_status"].isin(["Out", "Doubtful"])
                      & inj["position"].isin([player["position"], "QB"]) & (inj["gsis_id"] != pid)]
            if len(out):
                notes.append(f"Out or doubtful: {', '.join(out['full_name'])}. His role may change; "
                             "check the Without teammates tab.")
        except Exception:
            notes.append("Injury report unavailable, so health is not considered.")
        peers = stats[(stats["season"] == SEASON) & (stats["group"] == group)]
        line_checker(located, ordered, SEASON, opp, "opponent_team", ["season", "week"], pid,
                     peers, "week", notes)
    with tabs[4]:
        week = None if games.empty else int(games["week"].min())
        injuries_and_news(roster, player, group, opp, week)
    with tabs[0]:
        matchup_summary(stats, plays, roster, player, group, opp,
                        None if games.empty else int(games["week"].min()))
        nfl_context(games, plays, pid, team, SEASON)
        show_lineups("football/nfl", [team, opp])
        difficulty(stats, plays, group, opp)
    with tabs[1]:
        since = st.slider("Player stats from season", HISTORY_START, SEASON, HISTORY_START, key=f"since_{pid}")
        scheme(plays, pid, group, opp, since, set(stats.loc[stats["group"] == group, "player_id"]))
        if group in ("RB", "WR", "TE"):
            target_share(plays, pid, team, opp, since, set(stats.loc[stats["group"] == group, "player_id"]))

    with tabs[2]:
        st.subheader(f"{SEASON} game log")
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
    with tabs[2]:
        st.subheader(f"History vs {opp} (since {HISTORY_START})")
        history = mine[mine["opponent_team"] == opp]
        if history.empty:
            st.info("This player has not faced this team.")
        else:
            st.dataframe(box(history, group), hide_index=True, width="stretch")
    with tabs[3]:
        st.subheader(f"Similar players vs {opp} this season")
        comps = similar(stats, pid, group, opp)
        if comps is None or comps.empty:
            st.info("Not enough data to find comparable players who have faced this team.")
        else:
            st.dataframe(comps, hide_index=True, width="stretch")
            st.caption("Similarity is based on per-game usage and production; higher is closer.")

main()
