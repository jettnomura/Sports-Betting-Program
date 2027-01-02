"""College football and men's college basketball pages. Box scores: ESPN via SportsDataverse."""
import io
import json
import re
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd
import streamlit as st

from lineups import show_lineups, show_matchups
from line_check import basketball_day, games_view, line_checker, popular_bets, without_teammates

DATA = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
ESPN = "https://site.api.espn.com/apis/site/v2/sports"
NOW = datetime.now(timezone.utc)
SPORTS = {
    "CFB": {"path": "football/college-football", "season": NOW.year - (NOW.month < 7), "group": 80,
            "release": "espn_cfb_player_box", "score": "Yards",
            "stats": {"Passing yards": ["pass_yards"], "Passing TDs": ["pass_tds"], "Rushing yards": ["rush_yards"],
                      "Receptions": ["receptions"], "Receiving yards": ["rec_yards"],
                      "Rush + receiving yards": ["rush_yards", "rec_yards"],
                      "Rush + receiving TDs": ["rush_tds", "rec_tds"]}},
    "CBB": {"path": "basketball/mens-college-basketball", "season": NOW.year + (NOW.month >= 9), "group": 50,
            "release": "espn_mens_college_basketball_player_boxscores", "score": "points",
            "stats": {"Points": ["points"], "Rebounds": ["rebounds"], "Assists": ["assists"],
                      "3-pointers made": ["three_point_field_goals_made"],
                      "Pts + Reb + Ast": ["points", "rebounds", "assists"]}},
}


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


@st.cache_data(ttl=21600)
def poll(path):
    """Current AP Top 25 as {abbreviation: rank}; falls back to the first poll listed."""
    try:
        polls = json.loads(fetch(f"{ESPN}/{path}/rankings"))["rankings"]
        chosen = next((p for p in polls if "AP" in p.get("name", "")), polls[0])
        return {r["team"]["abbreviation"]: r["current"] for r in chosen["ranks"]}
    except Exception:
        st.warning("Poll rankings could not be loaded.")
        return {}


def ranked(team, ranks_now):
    return f"#{ranks_now[team]} {team}" if team in ranks_now else team


def with_ranks(table, ranks_now):
    """Add each opponent's current rank beside its name."""
    column = table.columns.get_loc("opponent_team") + 1
    table = table.copy()
    table.insert(column, "Opp AP rank now",
                 [str(ranks_now.get(t, "NR")) for t in table["opponent_team"]])
    return table


def football_rows(raw, names):
    """Turn one row per stat category into one row per player per game."""
    raw = raw.rename(columns={c: re.sub(r"[^a-z0-9]", "", c.lower()) for c in raw.columns})
    number = lambda column: pd.to_numeric(raw.get(column, pd.Series(index=raw.index, dtype=float)), errors="coerce")
    attempts = raw.get("completionspassingattempts", pd.Series("", index=raw.index)).astype(str)
    out = pd.DataFrame({
        "game_id": raw["gameid"], "team_id": raw["teamid"].astype(str), "athlete_id": raw["athleteid"],
        "athlete_display_name": raw["athletename"],
        "pass_attempts": pd.to_numeric(attempts.str.split("/").str[-1], errors="coerce"),
        "pass_yards": number("passingyards"), "pass_tds": number("passingtouchdowns"),
        "carries": number("rushingattempts"), "rush_yards": number("rushingyards"),
        "rush_tds": number("rushingtouchdowns"), "receptions": number("receptions"),
        "rec_yards": number("receivingyards"), "rec_tds": number("receivingtouchdowns")})
    keys = ["game_id", "team_id", "athlete_id", "athlete_display_name"]
    games = out.dropna(subset=["athlete_id"]).groupby(keys, as_index=False).sum(min_count=1)
    games = games[games[["pass_attempts", "carries", "receptions"]].notna().any(axis=1)].fillna(0)
    # The other team in the same game is the opponent
    sides = games[["game_id", "team_id"]].drop_duplicates()
    pairs = sides.merge(sides, on="game_id", suffixes=("", "_opp"))
    games = games.merge(pairs[pairs["team_id"] != pairs["team_id_opp"]], on=["game_id", "team_id"])
    games["team"] = games["team_id"].map(names).fillna(games["team_id"])
    games["opponent_team"] = games["team_id_opp"].map(names).fillna(games["team_id_opp"])
    games["Yards"] = games["pass_yards"] + games["rush_yards"] + games["rec_yards"]
    return games


@st.cache_resource(ttl=10800, show_spinner="Loading college box scores (first run is slow)...")
def load(sport):
    cfg = SPORTS[sport]
    names = {}
    if sport == "CFB":
        listing = json.loads(fetch(f"{ESPN}/{cfg['path']}/teams?limit=1000"))
        names = {t["team"]["id"]: t["team"]["abbreviation"] for t in listing["sports"][0]["leagues"][0]["teams"]}
    frames = []
    # Six seasons covers any current college player's career
    for year in range(cfg["season"] - 5, cfg["season"] + 1):
        try:
            raw = pd.read_parquet(io.BytesIO(fetch(f"{DATA}/{cfg['release']}/player_box_{year}.parquet")))
        except Exception:
            if year == cfg["season"]:
                raise
            continue
        if sport == "CFB":
            games = football_rows(raw, names)
        else:
            games = raw.rename(columns={"team_abbreviation": "team", "opponent_team_abbreviation": "opponent_team"})
            games = games.reindex(columns=["game_id", "game_date", "athlete_id", "athlete_display_name", "team",
                                           "opponent_team", "athlete_position_abbreviation", "home_away", "minutes",
                                           "points", "rebounds", "assists", "three_point_field_goals_made"])
            for c in ["minutes", "points", "rebounds", "assists", "three_point_field_goals_made"]:
                games[c] = pd.to_numeric(games[c], errors="coerce")
            games = games[games["minutes"] > 0]
        frames.append(games.assign(season=year))
    box = pd.concat(frames, ignore_index=True)
    # Game number within each team's season, used for ordering
    box["week"] = box.groupby(["team", "season"])["game_id"].rank(method="dense").astype(int)
    if sport == "CFB":
        use = box.groupby(["season", "athlete_id"])[["pass_attempts", "carries", "receptions"]].mean()
        pos = pd.Series("WR/TE", index=use.index).mask(use["carries"] > use["receptions"], "RB").mask(
            use["pass_attempts"] >= 5, "QB")
        box = box.join(pos.rename("pos"), on=["season", "athlete_id"])
    else:
        box["game_date"] = pd.to_datetime(box["game_date"]).dt.date
        box["week"] = box.groupby(["team", "season"])["game_date"].rank(method="dense").astype(int)
        box["pos"] = box["athlete_position_abbreviation"].astype(str).str[-1]
        box["pos"] = box["pos"].where(box["pos"].isin(["G", "F", "C"]), "F")
    return box.sort_values(["season", "week"])


@st.cache_data(ttl=300)
def slate(sport):
    """Upcoming and current games from ESPN's scoreboard: (away, home, note)."""
    cfg = SPORTS[sport]
    url = f"{ESPN}/{cfg['path']}/scoreboard?groups={cfg['group']}&limit=500"
    if sport == "CBB":
        events = basketball_day("mens-college-basketball", "&groups=50&limit=500")[1]
    else:
        events = json.loads(fetch(url)).get("events", [])
    games = []
    for e in events:
        teams = {c["homeAway"]: c["team"].get("abbreviation", "?") for c in e["competitions"][0]["competitors"]}
        games.append((teams["away"], teams["home"], e["status"]["type"]["shortDetail"]))
    return games


def ranks(cur, pos, columns):
    """1 = the defense gives up the most to this position."""
    enough = cur.groupby("opponent_team")["game_id"].nunique()
    totals = cur[cur["pos"] == pos].groupby(["opponent_team", "game_id"])[columns].sum().sum(axis=1)
    per_game = totals.groupby(level=0).mean()
    per_game = per_game[per_game.index.isin(enough[enough >= 5].index)]
    return per_game.rank(ascending=False, method="min").astype(int)


def home(sport, box, games):
    cfg, score = SPORTS[sport], SPORTS[sport]["score"]
    matchups, popular = st.tabs(["Games and best matchups", "Popular bets"])
    cur = box[box["season"] == cfg["season"]]
    with popular:
        popular_bets("college football" if sport == "CFB" else "college basketball",
                     cur["athlete_display_name"].dropna())
    with matchups:
        if not games:
            st.info("No games on the scoreboard right now.")
            return
        opps = {a: h for a, h, _ in games} | {h: a for a, h, _ in games}
        playing = cur[cur["team"].isin(opps)]
        avg = playing.groupby("athlete_id").agg(name=("athlete_display_name", "last"), team=("team", "last"),
                                                pos=("pos", "last"), value=(score, "mean"), games=(score, "size"))
        # Keep the main contributors: top five per team
        avg = avg[avg["games"] >= 3].sort_values("value", ascending=False).groupby("team").head(5)
        tables = {p: ranks(cur, p, [score]) for p in avg["pos"].unique()}
        label = f"{score.title()} per game"
        rows = [{"Matchup rank": int(tables[r.pos][opps[r.team]]), "Player": r.name, "Team": r.team,
                 "Position": r.pos, "Opponent": opps[r.team], label: round(r.value, 1)}
                for r in avg.itertuples(index=False) if opps[r.team] in tables[r.pos].index]
        st.caption("1 = easiest matchup for that position. Top contributors only.")
        now = poll(cfg["path"])
        for row in rows:
            row["Team AP rank"] = str(now.get(row["Team"], "NR"))
            row["Opp AP rank"] = str(now.get(row["Opponent"], "NR"))
        notes = [(a, h, f"{ranked(a, now)} at {ranked(h, now)} · {note}") for a, h, note in games]
        games_view(notes, rows, label)


def player_page(sport, box, games, pid):
    cfg = SPORTS[sport]
    cur = box[box["season"] == cfg["season"]]
    mine = box[box["athlete_id"] == pid]
    last = mine.iloc[-1]
    name, team, pos = last["athlete_display_name"], last["team"], last["pos"]
    st.button("Search another player", key=f"{sport}_back",
              on_click=lambda: st.session_state.pop(f"{sport}_pid", None))
    now = poll(cfg["path"])
    st.title(f"{name} ({pos}, {ranked(team, now)})")
    default = next((h if a == team else a for a, h, _ in games if team in (a, h)), None)
    teams = sorted(set(cur["opponent_team"].dropna()) - {team})
    opp = st.selectbox("Opponent", teams, index=teams.index(default) if default in teams else None,
                       format_func=lambda t: ranked(t, now), key=f"{sport}_opp_{pid}")
    if opp is None:
        return
    season = mine[mine["season"] == cfg["season"]]
    history = mine[mine["opponent_team"] == opp]
    stats = {k: v for k, v in cfg["stats"].items() if mine[v].fillna(0).to_numpy().any()}
    cols = ["season", "week", *(["game_date", "minutes"] if sport == "CBB" else []), "opponent_team",
            *dict.fromkeys(c for parts in stats.values() for c in parts)]
    tabs = st.tabs(["Matchup", "Game log", "Prop line", "Without teammates"])
    with tabs[0]:
        lines = []
        for label, parts in list(stats.items())[:6]:
            if len(parts) > 1 or not len(season):
                continue
            table = ranks(cur, pos, parts)
            place = f"; {opp} ranks #{table[opp]} of {len(table)} vs {pos}" if opp in table.index else ""
            lines.append(f"**{label}:** {season[parts[0]].mean():.1f} per game, "
                         f"{season[parts[0]].tail(5).mean():.1f} over the last 5{place}.")
        st.markdown("\n".join(f"- {text}" for text in lines) or "No games this season.")
        st.caption("Rank 1 = gives up the most (easiest). Strength of schedule is not adjusted for.")
        if sport == "CBB":
            show_matchups(cfg["path"], team, opp, name, cur)
        else:
            show_lineups(cfg["path"], [team, opp])
    with tabs[1]:
        st.subheader(f"{cfg['season']} games")
        st.dataframe(with_ranks(season[cols].iloc[::-1], now), hide_index=True, width="stretch")
        st.subheader(f"History vs {opp}")
        if history.empty:
            st.info("No earlier meetings found.")
        else:
            st.dataframe(with_ranks(history[cols].iloc[::-1], now), hide_index=True, width="stretch")
    with tabs[2]:
        line_checker(mine, stats, cfg["season"], opp, "opponent_team", ["season", "week"], f"{sport}{pid}",
                     cur[cur["pos"] == pos], "game_id",
                     ["College injury news is not included. Check that he is playing."])
    with tabs[3]:
        without_teammates(box, pid, team, cfg["season"], stats,
                          ("athlete_id", "athlete_display_name", "team", "game_id"), f"{sport}{pid}")


def page(sport, title):
    st.set_page_config(layout="wide")
    try:
        box = load(sport)
    except Exception as error:
        st.error(f"{title} data could not be loaded: {error}")
        return
    try:
        games = slate(sport)
    except Exception:
        games = []
        st.warning("Today's games could not be loaded.")
    if f"{sport}_pid" in st.session_state:
        player_page(sport, box, games, st.session_state[f"{sport}_pid"])
        return
    st.title(f"{title}: which player do you want to search?")
    latest = box[box["season"] == SPORTS[sport]["season"]].groupby("athlete_id").tail(1)
    labels = {r.athlete_id: f"{r.athlete_display_name} ({r.team})" for r in latest.itertuples()}
    choice = st.selectbox("Player name", sorted(labels, key=labels.get), index=None, format_func=labels.get,
                          placeholder="Type a player's name", key=f"{sport}_search")
    if choice is not None:
        st.session_state[f"{sport}_pid"] = choice
        st.rerun()
    home(sport, box, games)


def football():
    page("CFB", "College football")


def basketball():
    page("CBB", "College basketball")
