"""NBA player matchup analyzer. Box scores: ESPN data via SportsDataverse.

Run: streamlit run nba_matchup.py
"""
import io
import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

TODAY = datetime.now(ZoneInfo("America/New_York")).date()
SEASON = TODAY.year + (TODAY.month >= 9)  # 2027 means 2026-27
FIRST = 2016
DATA = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
STATS = {"points": "PTS", "rebounds": "REB", "assists": "AST", "three_point_field_goals_made": "3PM",
         "steals": "STL", "blocks": "BLK", "turnovers": "TOV"}
LOG = ["game_date", "team_abbreviation", "opponent_team_abbreviation", "minutes", *STATS,
       "field_goals_made", "field_goals_attempted"]
MARKETS = {"player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST", "player_threes": "3PM"}


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


@st.cache_resource(ttl=10800, show_spinner="Loading box scores since 2016 (first run takes a while)...")
def load_box():
    keep = ["game_id", "season_type", "athlete_id", "athlete_display_name", "athlete_position_abbreviation",
            "starter", "did_not_play", *LOG]
    frames = []
    for year in range(FIRST, SEASON + 1):
        f = pd.read_parquet(io.BytesIO(fetch(f"{DATA}/espn_nba_player_boxscores/player_box_{year}.parquet")))
        frames.append(f.reindex(columns=keep).assign(season=year))
    box = pd.concat(frames, ignore_index=True)
    box = box[box["season_type"].isin([2, 3]) & (box["did_not_play"] != True)].copy()
    for c in ["minutes", "field_goals_made", "field_goals_attempted", *STATS]:
        box[c] = pd.to_numeric(box[c], errors="coerce")
    box = box[box["minutes"] > 0]
    box["game_date"] = pd.to_datetime(box["game_date"]).dt.date
    box["pos"] = box["athlete_position_abbreviation"].astype(str).str[-1].where(
        lambda p: p.isin(["G", "F", "C"]), "F")
    box["FPTS"] = (box["points"] + 1.2 * box["rebounds"] + 1.5 * box["assists"]
                   + 3 * box["steals"] + 3 * box["blocks"] - box["turnovers"])
    return box.sort_values("game_date")


@st.cache_data(ttl=3600)
def load_schedule():
    s = pd.read_parquet(io.BytesIO(fetch(f"{DATA}/espn_nba_schedules/nba_schedule_{SEASON}.parquet")))
    s["day"] = pd.to_datetime(s["game_date"]).dt.date
    return s[["day", "home_abbreviation", "away_abbreviation"]]


def next_slate():
    s = load_schedule()
    s = s[s["day"] >= TODAY]
    if s.empty:
        return None, {}
    day = s["day"].min()
    s = s[s["day"] == day]
    opps = dict(zip(s["home_abbreviation"], s["away_abbreviation"]))
    opps.update(zip(s["away_abbreviation"], s["home_abbreviation"]))
    return day, opps


def allowed(cur):
    """Per-game totals each defense gives up, by position."""
    cols = ["FPTS", *STATS]
    totals = cur.groupby(["opponent_team_abbreviation", "game_id", "pos"])[cols].sum()
    return totals.groupby(["opponent_team_abbreviation", "pos"]).mean()


def ranks(table, pos):
    """1 = allows the most (easiest), 30 = toughest."""
    return table.xs(pos, level="pos").rank(ascending=False, method="min").astype(int)


@st.cache_data(ttl=1800)
def load_injuries():
    data = json.loads(fetch("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"))
    return pd.DataFrame([{"Team": team.get("displayName"), "Player": i["athlete"]["displayName"],
                          "Status": i.get("status"), "Note": i.get("shortComment")}
                         for team in data["injuries"] for i in team["injuries"]],
                        columns=["Team", "Player", "Status", "Note"])


def injuries():
    try:
        return load_injuries()
    except Exception:
        st.warning("Injury report unavailable.")
        return pd.DataFrame(columns=["Team", "Player", "Status", "Note"])


def show(frame):
    st.dataframe(frame, hide_index=True, width="stretch")


def best_matchups(box):
    day, opps = next_slate()
    if day is None:
        st.info("No upcoming games found.")
        return
    cur = box[box["season"] == SEASON]
    table = allowed(cur)
    cutoff = st.slider("Show matchups ranked up to", 1, 15, 5)
    st.caption(f"Games on {day}. Usual starters only. Rank 1 = easiest defense for the position.")
    out = set(injuries().query("Status == 'Out'")["Player"])
    latest = cur.groupby("athlete_id").tail(1)
    for tab, pos, label in zip(st.tabs(["Guards", "Forwards", "Centers"]), "GFC",
                               ["Guards", "Forwards", "Centers"]):
        rank = ranks(table, pos)["FPTS"]
        rows = []
        for p in latest[latest["pos"] == pos].itertuples():
            opp = opps.get(p.team_abbreviation)
            games = cur[cur["athlete_id"] == p.athlete_id]
            usual_starter = games.tail(5)["starter"].astype(bool).sum() >= 3
            recent = (TODAY - p.game_date).days <= 14
            if opp in rank.index and rank[opp] <= cutoff and usual_starter and recent \
                    and p.athlete_display_name not in out:
                rows.append({"Matchup rank": rank[opp], "Player": p.athlete_display_name,
                             "Team": p.team_abbreviation, "Opponent": opp,
                             "Fantasy pts": round(games["FPTS"].mean(), 1),
                             "PTS": round(games["points"].mean(), 1)})
        with tab:
            if rows:
                show(pd.DataFrame(rows).sort_values(["Matchup rank", "Fantasy pts"], ascending=[True, False]))
            else:
                st.info(f"No {label.lower()} at this cutoff.")


@st.cache_data(ttl=3600)
def odds(url):
    return json.loads(fetch(url))


def clean(name):
    words = "".join(c for c in name.lower() if c.isalnum() or c == " ").split()
    return " ".join(w for w in words if w not in ("jr", "sr", "ii", "iii", "iv"))


def prop_lines(box):
    try:
        key = st.secrets["ODDS_API_KEY"]
    except Exception:
        st.info("Add ODDS_API_KEY in this app's Secrets to see prop lines.")
        return
    base = "https://api.the-odds-api.com/v4/sports/basketball_nba/events"
    try:
        now = datetime.now(timezone.utc)
        events = {}
        for e in odds(f"{base}?apiKey={key}"):
            start = datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00"))
            if now < start < now + timedelta(days=2):
                events[e["id"]] = f"{e['away_team']} at {e['home_team']}"
        picked = st.multiselect("Games (each one uses API credits)", list(events), format_func=events.get)
        probs = {}
        for event in picked:
            query = urllib.parse.urlencode({"apiKey": key, "regions": "us", "oddsFormat": "decimal",
                                            "markets": ",".join(MARKETS)})
            for book in odds(f"{base}/{event}/odds?{query}").get("bookmakers", []):
                for market in book["markets"]:
                    sides = {}
                    for o in market["outcomes"]:
                        sides.setdefault((o["description"], o.get("point")), {})[o["name"]] = o["price"]
                    for (name, line), price in sides.items():
                        if line is not None and {"Over", "Under"} <= price.keys():
                            over, under = 1 / price["Over"], 1 / price["Under"]
                            probs.setdefault((name, market["key"], line), []).append(over / (over + under))
    except Exception as error:
        st.warning(f"Prop lines could not be loaded: {error}")
        return
    if not picked:
        return
    cur = box[box["season"] == SEASON]
    names = cur["athlete_display_name"].map(clean)
    column = {v: k for k, v in STATS.items()}
    rows = []
    for (name, market, line), values in probs.items():
        games = cur.loc[names == clean(name), column[MARKETS[market]]]
        if len(games) < 6:
            continue
        over = np.mean(values)
        side = "Over" if over >= 0.5 else "Under"
        hit = (games > line) if side == "Over" else (games < line)
        rows.append({"Player": name, "Prop": MARKETS[market], "Pick": side, "Line": line,
                     "Market chance %": round(100 * max(over, 1 - over), 1),
                     "Season hit rate %": round(100 * hit.mean(), 1), "Games": len(games)})
    if rows:
        show(pd.DataFrame(rows).sort_values("Market chance %", ascending=False))
        st.caption("Estimates, not predictions. Sports betting is not legal in Hawaii.")
    else:
        st.info("No usable lines yet.")


def game_log(games):
    show(games.sort_values("game_date", ascending=False)[LOG].rename(columns=STATS))


def similar(cur, pid, opp):
    feats = ["minutes", "field_goals_attempted", *STATS]
    avg = cur.groupby("athlete_id")[feats].mean()
    avg = avg[(cur.groupby("athlete_id").size() >= 8) | (avg.index == pid)]
    if pid not in avg.index:
        return pd.DataFrame()
    z = (avg - avg.mean()) / avg.std().replace(0, 1)
    dist = np.sqrt(((z - z.loc[pid]) ** 2).mean(axis=1)).drop(pid).sort_values().head(30)
    rows = []
    for other, d in dist.items():
        games = cur[cur["athlete_id"] == other]
        for _, g in games[games["opponent_team_abbreviation"] == opp].iterrows():
            rows.append({"Player": g["athlete_display_name"], "Similarity": round(100 / (1 + d)),
                         "Date": g["game_date"], **{v: g[k] for k, v in STATS.items()},
                         "Fantasy vs own avg": round(g["FPTS"] - games["FPTS"].mean(), 1)})
        if len({r["Player"] for r in rows}) >= 8:
            break
    return pd.DataFrame(rows)


def player_page(box, pid):
    mine = box[box["athlete_id"] == pid]
    cur = box[box["season"] == SEASON]
    last = mine.iloc[-1]
    name, team, pos = last["athlete_display_name"], last["team_abbreviation"], last["pos"]
    st.button("Search another player", on_click=lambda: st.session_state.pop("nba_pid", None))
    st.title(f"{name} ({pos}, {team})")
    day, opps = next_slate()
    teams = sorted(set(cur["opponent_team_abbreviation"]) - {team})
    default = opps.get(team)
    opp = st.selectbox("Opponent", teams, index=teams.index(default) if default in teams else None,
                       key=f"opp_{pid}")
    if opp is None:
        return
    tabs = st.tabs(["Matchup", "Style", "History", "Game log", "Similar players", "Injuries & news"])
    table = allowed(cur)
    rank = ranks(table, pos)
    with tabs[0]:
        st.caption(f"What {opp} allows to position {pos} per game. 1 = easiest, 30 = toughest.")
        if opp in rank.index:
            for col, (key, label) in zip(st.columns(4), [("FPTS", "Fantasy pts"), ("points", "Points"),
                                                         ("rebounds", "Rebounds"), ("assists", "Assists")]):
                col.metric(label, f"#{rank.loc[opp, key]}", f"{table.loc[(opp, pos), key]:.1f}", delta_color="off")
    with tabs[1]:
        threes = table.xs(pos, level="pos")["three_point_field_goals_made"]
        alike = (threes - threes.get(opp, threes.mean())).abs().sort_values().head(8).index
        st.write(f"Against defenses that give up 3s to this position about as often as {opp}, "
                 "compared with all opponents this season:")
        games = mine[mine["season"] == SEASON]
        show(pd.DataFrame([{"Sample": label, "Games": len(g), **g[list(STATS)].mean().round(1).rename(STATS)}
                           for label, g in [("Similar defenses", games[games["opponent_team_abbreviation"].isin(alike)]),
                                            ("All games", games)]]))
        st.caption("A style proxy only. It does not measure zone, switching or drop coverage.")
    with tabs[2]:
        history = mine[mine["opponent_team_abbreviation"] == opp]
        if history.empty:
            st.info("No games against this team since 2016.")
        else:
            game_log(history)
    with tabs[3]:
        games = mine[mine["season"] == SEASON]
        show(pd.DataFrame([{"Sample": label, **g[list(STATS)].mean().round(1).rename(STATS)}
                           for label, g in [("Season", games), ("Last 5", games.tail(5))]]))
        game_log(games)
    with tabs[4]:
        comps = similar(cur, pid, opp)
        if comps.empty:
            st.info("No comparable players have faced this team yet.")
        else:
            show(comps)
    with tabs[5]:
        report = injuries()
        mates = set(cur.loc[cur["team_abbreviation"] == team, "athlete_display_name"])
        rivals = set(cur.loc[cur["team_abbreviation"] == opp, "athlete_display_name"])
        for label, group in [(name, {name}), (f"{team} teammates", mates - {name}), (f"{opp} players", rivals)]:
            st.write(f"**{label}**")
            rows = report[report["Player"].isin(group)]
            if rows.empty:
                st.write("No one listed.")
            else:
                show(rows[["Player", "Status", "Note"]])
        st.write("**Recent headlines**")
        try:
            query = urllib.parse.quote(f'"{name}" NBA when:7d')
            feed = fetch(f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en")
            for item in ET.fromstring(feed).findall("./channel/item")[:8]:
                title = item.findtext("title").replace("[", "(").replace("]", ")").replace("$", "\\$")
                st.markdown(f"- [{title}]({item.findtext('link')})")
        except Exception:
            st.warning("News unavailable.")


def main():
    st.set_page_config(page_title="NBA matchup analyzer", layout="wide")
    box = load_box()
    st.caption(f"Box scores through {box['game_date'].max()}")
    if "nba_pid" in st.session_state:
        player_page(box, st.session_state["nba_pid"])
        return
    st.title("Which player do you want to search?")
    latest = box[box["season"] == SEASON].groupby("athlete_id").tail(1)
    labels = {r.athlete_id: f"{r.athlete_display_name} ({r.team_abbreviation})" for r in latest.itertuples()}
    choice = st.selectbox("Player name", sorted(labels, key=labels.get), index=None,
                          format_func=labels.get, placeholder="Type a current NBA player's name")
    if choice:
        st.session_state["nba_pid"] = choice
        st.rerun()
    matchups, props = st.tabs(["Best matchups", "Prop lines"])
    with matchups:
        best_matchups(box)
    with props:
        prop_lines(box)


main()
