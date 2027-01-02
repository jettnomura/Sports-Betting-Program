"""NBA player matchup analyzer. Box scores: ESPN data via SportsDataverse.

Run: streamlit run nba_matchup.py
"""
import io
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import streamlit as st

from extras import nba_context
from lineups import show_matchups
from line_check import basketball_day, games_view, popular_bets, line_checker, price_board, without_teammates

TODAY = datetime.now(ZoneInfo("America/New_York")).date()
SEASON = TODAY.year + (TODAY.month >= 9)  # 2027 means 2026-27
FIRST = 2016
DATA = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
STATS = {"points": "PTS", "rebounds": "REB", "assists": "AST", "three_point_field_goals_made": "3PM",
         "steals": "STL", "blocks": "BLK", "turnovers": "TOV"}
LOG = ["game_date", "team_abbreviation", "opponent_team_abbreviation", "minutes", *STATS,
       "field_goals_made", "field_goals_attempted"]
MARKETS = {"player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST", "player_threes": "3PM"}


PROP_STATS = {
    "Points": ["points"], "Rebounds": ["rebounds"], "Assists": ["assists"],
    "3-pointers made": ["three_point_field_goals_made"],
    "Pts + Reb + Ast": ["points", "rebounds", "assists"], "Pts + Reb": ["points", "rebounds"],
    "Pts + Ast": ["points", "assists"], "Reb + Ast": ["rebounds", "assists"],
    "Steals": ["steals"], "Blocks": ["blocks"], "Turnovers": ["turnovers"],
}


DEFENDER_EXTRA = {"free_throws_made": "FTM", "free_throws_attempted": "FTA",
                  "three_point_field_goals_attempted": "3PA", "offensive_rebounds": "OREB",
                  "defensive_rebounds": "DREB", "fouls": "PF", "plus_minus": "+/-"}


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def five_positions(box):
    """PG, SG, SF, PF or C. Uses the listed position when it is specific, otherwise estimates it:
    guards with more assists per minute are PGs, forwards with more rebounds per minute are PFs."""
    listed = box["athlete_position_abbreviation"].astype(str).str.upper()
    totals = box.assign(listed=listed).groupby(["season", "athlete_id"]).agg(
        listed=("listed", "last"), minutes=("minutes", "sum"),
        assists=("assists", "sum"), rebounds=("rebounds", "sum"))
    group = totals["listed"].str[-1].where(lambda g: g.isin(["G", "F", "C"]), "F")
    pos = group.replace({"G": "SG", "F": "SF"})
    # Medians come from regular contributors so deep bench players do not skew them
    for letter, stat, high in [("G", "assists", "PG"), ("F", "rebounds", "PF")]:
        rate = (totals[stat] / totals["minutes"]).where(group == letter)
        middle = rate.where(totals["minutes"] >= 200).groupby(level="season").transform("median")
        middle = middle.fillna(rate.groupby(level="season").transform("median"))
        pos = pos.mask((group == letter) & (rate >= middle), high)
    pos = pos.where(~totals["listed"].isin(["PG", "SG", "SF", "PF", "C"]), totals["listed"])
    try:  # Optional manual corrections: columns player,pos
        fixes = pd.read_csv("nba_positions.csv").set_index("player")["pos"]
    except Exception:
        fixes = pd.Series(dtype=object)
    result = pd.Series(pos.reindex(pd.MultiIndex.from_frame(box[["season", "athlete_id"]])).to_numpy(),
                       index=box.index)
    return box["athlete_display_name"].map(fixes).fillna(result)


@st.cache_resource(ttl=10800, show_spinner="Loading box scores since 2016 (first run takes a while)...")
def load_box():
    keep = ["game_id", "season_type", "athlete_id", "athlete_display_name", "athlete_position_abbreviation",
            "starter", "did_not_play", "home_away", *DEFENDER_EXTRA, *LOG]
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
    box["pos"] = five_positions(box)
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
    try:
        first = basketball_day("nba")[0]  # moves on once every game has finished
    except Exception:
        first = TODAY
    s = s[s["day"] >= first]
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
    everyone = st.checkbox("Include bench players", key="bench")
    st.caption(f"Games on {day}. 1 = easiest defense for the position, 30 = hardest.")
    out = set(injuries().query("Status == 'Out'")["Player"])
    latest = cur.groupby("athlete_id").tail(1)
    by_game = st.container()
    st.subheader("All matchups by position")
    every_tab, *position_tabs = st.tabs(["All positions", "PG", "SG", "SF", "PF", "C"])
    combined = []
    for tab, pos in zip(position_tabs, ["PG", "SG", "SF", "PF", "C"]):
        rank = ranks(table, pos)["FPTS"]
        rows = []
        for p in latest[latest["pos"] == pos].itertuples():
            opp = opps.get(p.team_abbreviation)
            games = cur[cur["athlete_id"] == p.athlete_id]
            usual_starter = games.tail(5)["starter"].astype(bool).sum() >= 3
            recent = (TODAY - p.game_date).days <= 14
            if opp in rank.index and (everyone or usual_starter) and recent \
                    and p.athlete_display_name not in out:
                rows.append({"Matchup rank": rank[opp], "Player": p.athlete_display_name, "Position": pos,
                             "Team": p.team_abbreviation, "Opponent": opp,
                             "Fantasy pts": round(games["FPTS"].mean(), 1),
                             "PTS": round(games["points"].mean(), 1)})
        with tab:
            if rows:
                show(pd.DataFrame(rows).sort_values(["Matchup rank", "Fantasy pts"], ascending=[True, False]))
            else:
                st.info(f"No {pos}s to show.")
        combined += rows
    with by_game:
        st.subheader(f"Games on {day}")
        schedule = load_schedule()
        slate = [(g.away_abbreviation, g.home_abbreviation, f"{day:%b %d}")
                 for g in schedule[schedule["day"] == day].itertuples()]
        games_view(slate, combined, "Fantasy pts")
    with every_tab:
        if combined:
            show(pd.DataFrame(combined).sort_values(["Matchup rank", "Fantasy pts"], ascending=[True, False]))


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
    price_board([odds(f"{base}/{e}/odds?{query}") for e in picked])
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


SCHEME_SOURCE = "https://bankrollszn.com/nba-defensive-schemes"


def parse_schemes(page):
    """Read the team table from the page, whether it arrives as HTML or Markdown."""
    text = re.sub(r"</t[dh]>", " | ", page)
    text = re.sub(r"</tr>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    row = re.compile(r"([A-Z]{2,4})\s*\|\s*(Drop heavy|Switch heavy|Mixed)\s*\|\s*(Balanced|Plays big|Plays small)"
                     r"\s*\|[^|\n]*\|\s*([+-]?\d[\d.]*)\s*\|\s*([+-]?\d[\d.]*)\s*\|\s*(\d[\d.]*)")
    rows = [{"team": t, "scheme": scheme.replace(" heavy", "-heavy"), "drop_score": float(drop),
             "switch_score": float(switch), "bigs_on_floor": float(bigs), "size_style": size.split()[-1].title()}
            for t, scheme, size, drop, switch, bigs in row.findall(text)]
    return pd.DataFrame(rows)


@st.cache_data(ttl=10800, show_spinner="Checking for new scheme ratings...")
def load_schemes():
    """Live ratings when all 30 teams can be read, otherwise the saved copy."""
    try:
        request = urllib.request.Request(SCHEME_SOURCE, headers={"User-Agent": "Mozilla/5.0",
                                                                 "Accept": "text/markdown, text/html"})
        with urllib.request.urlopen(request, timeout=15) as response:
            table = parse_schemes(response.read().decode("utf-8", "ignore"))
        if len(table) == 30 and table["team"].nunique() == 30:
            table = table.set_index("team")
            table.attrs["as_of"] = f"read from the site {datetime.now(ZoneInfo('Pacific/Honolulu')):%b %d, %I:%M %p} HST"
            return table
    except Exception:
        pass
    try:
        table = pd.read_csv("nba_schemes.csv").set_index("team")
    except Exception:
        table = pd.DataFrame(columns=["scheme", "drop_score", "switch_score", "bigs_on_floor", "size_style"])
    table.attrs["as_of"] = "from the saved copy dated 12/29/2026 (live update unavailable)"
    return table


def compare(games, teams, label, peers):
    """Player averages against a group of teams next to all games."""
    groups = [(label, games[games["opponent_team_abbreviation"].isin(teams)]), ("All games", games)]
    show(pd.DataFrame([{"Sample": name, "Games": len(g), **g[list(STATS)].mean().round(1).rename(STATS)}
                       for name, g in groups]))
    pos = peers["pos"].iloc[0]
    theirs = peers[peers["opponent_team_abbreviation"].isin(teams)][list(STATS)].mean()
    usual = peers[list(STATS)].mean()
    st.caption(f"All position {pos} players, per player game, against these teams vs all teams: "
               + ", ".join(f"{v} {theirs[k]:.1f} vs {usual[k]:.1f}" for k, v in list(STATS.items())[:4]))


def style_tab(games, cur, opp, pos):
    st.subheader(f"Defensive schemes {opp} likes to run")
    schemes = load_schemes()
    peers = cur[cur["pos"] == pos]
    if opp not in schemes.index:
        st.info("No scheme rating for this opponent.")
    else:
        team = schemes.loc[opp]
        st.write(f"**{opp}: {team['scheme']}**, size style {team['size_style'].lower()} "
                 f"({team['bigs_on_floor']:.2f} bigs on the floor)")

        st.write("**Player averages by opponent scheme, this season**")
        faced = games["opponent_team_abbreviation"].map(schemes["scheme"])
        rows = [{"Scheme": name + (" (tonight's type)" if name == team["scheme"] else ""), "Games": len(group),
                 **group[[*STATS, "FPTS"]].mean().round(1).rename(STATS)}
                for name, group in games.groupby(faced)]
        if rows:
            show(pd.DataFrame(rows))
        for column, label in [("drop_score", "drop"), ("switch_score", "switch")]:
            alike = (schemes[column] - team[column]).abs().drop(opp).sort_values().head(7).index.tolist() + [opp]
            st.write(f"**Teams with a similar {label} rating** ({opp}: {team[column]:+.2f}): {', '.join(alike)}")
            compare(games, alike, f"Similar {label} rating", peers)
    st.caption(f"Scheme ratings from [BankrollSZN]({SCHEME_SOURCE}), {schemes.attrs.get('as_of', '')}. "
               "They are applied to every game this season, even if a team has since changed its approach.")

    st.subheader(f"Measured tendencies against position {pos} this season")
    st.caption("Calculated from box scores. Rank 1 = most per game. These describe results, not play calls.")
    peers = cur[cur["pos"] == pos]
    per_game = peers.groupby(["opponent_team_abbreviation", "game_id"])[list(STATS)].sum()
    allowed_by_team = per_game.groupby("opponent_team_abbreviation").mean()
    for column, label in [("three_point_field_goals_made", "Allows threes"), ("assists", "Allows assists"),
                          ("turnovers", "Forces turnovers"), ("rebounds", "Allows rebounds")]:
        values = allowed_by_team[column]
        if opp not in values.index:
            continue
        rank = int(values.rank(ascending=False, method="min")[opp])
        st.write(f"**{label}:** {values[opp]:.1f} per game, #{rank} of {len(values)}")
        alike = (values - values[opp]).abs().drop(opp).sort_values().head(7).index.tolist() + [opp]
        compare(games, alike, "Similar defenses", peers)


ZONES = ["Paint", "Midrange", "3-pointers"]


@st.cache_data(ttl=10800, max_entries=12, show_spinner="Loading shot locations...")
def load_shots(year):
    cols = ["game_id", "athlete_id_1", "shooting_play", "scoring_play", "type_text", "text",
            "coordinate_x_raw", "coordinate_y_raw"]
    raw = fetch(f"{DATA}/espn_nba_pbp/play_by_play_{year}.parquet")
    s = pd.read_parquet(io.BytesIO(raw), columns=cols)
    s = s[(s["shooting_play"] == True) & ~s["type_text"].str.contains("Free Throw", na=False)
          & (s["coordinate_x_raw"].abs() < 100) & (s["coordinate_y_raw"].abs() < 100)].copy()
    x, y = s["coordinate_x_raw"], s["coordinate_y_raw"]  # feet; hoop is at (25, 0)
    three = s["text"].str.contains("three point", case=False, na=False)
    paint = ((x - 25).abs() <= 8) & (y <= 13.75)
    s["zone"] = np.where(three, "3-pointers", np.where(paint, "Paint", "Midrange"))
    s["made"] = s["scoring_play"].astype(bool)
    s["points"] = np.where(s["made"], np.where(three, 3, 2), 0)
    s["athlete_id"] = s["athlete_id_1"]
    return s[["game_id", "athlete_id", "coordinate_x_raw", "coordinate_y_raw", "zone", "made", "points"]]


def court(ax):
    line = {"color": "white", "linewidth": 2.5}
    for x0, x1, y0, y1 in [(0, 50, -5.25, -5.25), (17, 17, -5.25, 13.75), (33, 33, -5.25, 13.75),
                           (17, 33, 13.75, 13.75), (3, 3, -5.25, 8.95), (47, 47, -5.25, 8.95)]:
        ax.plot([x0, x1], [y0, y1], **line)
    angle = np.linspace(np.radians(22.1), np.radians(157.9), 100)
    ax.plot(25 + 23.75 * np.cos(angle), 23.75 * np.sin(angle), **line)
    for cx, cy, r in [(25, 0, 0.75), (25, 13.75, 6)]:
        ax.add_patch(plt.Circle((cx, cy), r, fill=False, **line))
    ax.set(xlim=(0, 50), ylim=(-5.25, 35), aspect="equal")
    ax.axis("off")


# Where each zone's label sits, in feet (hoop at (25, 0))
SPOTS = [(25, 3), (13, 0), (25, 11.8), (37, 0), (7.6, 8), (13.3, 16.5), (25, 19.5), (36.7, 16.5),
         (42.4, 8), (2.8, -2.7), (47.2, -2.7), (8, 30), (25, 30), (42, 30)]


def zone_ids(x, y, three=None):
    """Zone number (index into SPOTS) for court locations."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    corner = (np.abs(x - 25) >= 22) & (y <= 8.95)
    r = np.hypot(x - 25, y)
    angle = np.degrees(np.arctan2(x - 25, y))  # 0 = straight out from the hoop
    if three is None:
        three = corner | (r >= 23.75)
    side = lambda limit: np.where(angle < -limit, 0, np.where(angle > limit, 2, 1))
    deep = np.select([angle < -54, angle < -15, angle <= 15, angle <= 54], [4, 5, 6, 7], 8)
    two = np.select([r < 8, r < 16], [0, 1 + side(30)], deep)
    long = np.where(corner, np.where(x < 25, 9, 10), 11 + side(18))
    return np.where(three, long, two)


def zone_chart(shots, league):
    """Zones colored by FG% against the league average, labeled with makes / attempts."""
    def by_zone(data):
        ids = zone_ids(data["coordinate_x_raw"], data["coordinate_y_raw"], data["zone"] == "3-pointers")
        return data["made"].groupby(ids).agg(["sum", "size"]).reindex(range(len(SPOTS)), fill_value=0)

    mine, everyone = by_zone(shots), by_zone(league)
    colors = []
    for z in range(len(SPOTS)):
        made, tried = mine.loc[z]
        if not tried:
            colors.append("#c9c9c9")
            continue
        gap = made / tried - everyone.loc[z, "sum"] / max(everyone.loc[z, "size"], 1)
        colors.append("#76b947" if gap > 0.03 else "#e8694a" if gap < -0.03 else "#f2d44e")

    xs, ys = np.linspace(0, 50, 1000), np.linspace(-5.25, 42, 945)
    grid = zone_ids(*np.meshgrid(xs, ys))
    fig, ax = plt.subplots(figsize=(7, 6.6))
    ax.imshow(grid, extent=(0, 50, -5.25, 42), origin="lower", cmap=ListedColormap(colors),
              vmin=-0.5, vmax=len(SPOTS) - 0.5, interpolation="nearest")
    ax.contour(xs, ys, grid, levels=np.arange(len(SPOTS)) + 0.5, colors="#222222", linewidths=0.8)
    court(ax)
    ax.set_ylim(42, -5.25)  # hoop at the top
    for z, (px, py) in enumerate(SPOTS):
        made, tried = mine.loc[z]
        label = f"{made:.0f} / {tried:.0f}\n{made / tried:.1%}" if tried else "0 / 0\n-"
        ax.text(px, py, label, ha="center", va="center", color="white", fontsize=8 if z in (9, 10) else 10,
                bbox={"boxstyle": "round", "facecolor": "#555555", "alpha": 0.85, "edgecolor": "none"})
    fig.tight_layout()
    return fig


def draw_shots(shots, league):
    _, middle, _ = st.columns([1, 3, 1])
    with middle:
        fig = zone_chart(shots, league)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Green: above the league FG% for that zone. Yellow: within 3 points. "
                   "Red: below. Gray: no attempts.")


def allowed_map(shots, team_games, opp, title):
    """Points per game the opponent gives up in each zone, ranked against every team."""
    ids = zone_ids(shots["coordinate_x_raw"], shots["coordinate_y_raw"], shots["zone"] == "3-pointers")
    totals = shots.assign(spot=ids).groupby(["opponent_team_abbreviation", "spot"])["points"].sum()
    per_game = totals.unstack(fill_value=0).reindex(index=team_games.index, columns=range(len(SPOTS)),
                                                    fill_value=0).div(team_games, axis=0)
    order = per_game.rank(ascending=False, method="min").astype(int)
    teams = len(per_game)
    colors = ["#76b947" if r <= teams / 3 else "#e8694a" if r > 2 * teams / 3 else "#f2d44e"
              for r in order.loc[opp]]
    xs, ys = np.linspace(0, 50, 1000), np.linspace(-5.25, 42, 945)
    grid = zone_ids(*np.meshgrid(xs, ys))
    fig, ax = plt.subplots(figsize=(7, 6.6))
    ax.imshow(grid, extent=(0, 50, -5.25, 42), origin="lower", cmap=ListedColormap(colors),
              vmin=-0.5, vmax=len(SPOTS) - 0.5, interpolation="nearest")
    ax.contour(xs, ys, grid, levels=np.arange(len(SPOTS)) + 0.5, colors="#222222", linewidths=0.8)
    court(ax)
    ax.set_ylim(42, -5.25)
    for z, (px, py) in enumerate(SPOTS):
        ax.text(px, py, f"{per_game.loc[opp, z]:.1f}\n#{order.loc[opp, z]}", ha="center", va="center",
                color="white", fontsize=8 if z in (9, 10) else 10,
                bbox={"boxstyle": "round", "facecolor": "#555555", "alpha": 0.85, "edgecolor": "none"})
    ax.set_title(title)
    fig.tight_layout()
    return fig


def shot_chart(box, pid, opp, pos):
    year = st.selectbox("Shot chart season", list(range(SEASON, FIRST - 1, -1)),
                        format_func=lambda y: f"{y - 1}-{str(y)[2:]}", key=f"shots_{pid}")
    try:
        shots = load_shots(year)
    except Exception as error:
        st.warning(f"Shot locations could not be loaded: {error}")
        return
    mine = shots[shots["athlete_id"] == pid]
    if mine.empty:
        st.info("No shot locations for this player in that season.")
    else:
        draw_shots(mine, shots)

    st.subheader(f"Shots against {opp}")
    since = st.slider("Include meetings since season", FIRST, SEASON, SEASON - 2, key=f"vs_since_{pid}",
                      help="The number is the year a season ends. Going further back loads more data.")
    meetings = box[(box["athlete_id"] == pid) & (box["opponent_team_abbreviation"] == opp)
                   & (box["season"] >= since)]
    if meetings.empty:
        st.info("No meetings with this team in those seasons.")
    else:
        try:
            past = pd.concat([load_shots(int(y)) for y in sorted(meetings["season"].unique())])
        except Exception as error:
            st.warning(f"Past shot locations could not be loaded: {error}")
            past = None
        if past is not None:
            against = past[(past["athlete_id"] == pid) & past["game_id"].isin(meetings["game_id"])]
            if against.empty:
                st.info("No shot locations recorded for these meetings.")
            else:
                st.caption(f"{against['game_id'].nunique()} games. Made {int(against['made'].sum())} of "
                           f"{len(against)} shots ({against['made'].mean():.0%}).")
                draw_shots(against, past)

    st.subheader(f"Points {opp} gives up to position {pos} by zone")
    st.caption("Current season, per game. Rank 1 = gives up the most (easiest), 30 = the fewest.")
    cur = box[box["season"] == SEASON]
    try:
        now = load_shots(SEASON)
    except Exception:
        return
    joined = now.merge(cur[["game_id", "athlete_id", "opponent_team_abbreviation", "pos"]],
                       on=["game_id", "athlete_id"])
    team_games = joined.groupby("opponent_team_abbreviation")["game_id"].nunique()
    totals = joined[joined["pos"] == pos].groupby(["opponent_team_abbreviation", "zone"])["points"].sum()
    per_game = totals.unstack(fill_value=0).div(team_games, axis=0)
    if opp not in per_game.index:
        st.info("No data for this opponent yet.")
        return
    order = per_game.rank(ascending=False, method="min").astype(int)
    for col, zone in zip(st.columns(3), ZONES):
        if zone in per_game:
            col.metric(zone, f"#{order.loc[opp, zone]} of {len(order)}",
                       f"{per_game.loc[opp, zone]:.1f} pts", delta_color="off")

    st.subheader(f"Where {opp} gives up points")
    st.caption("Points per game in each zone this season, with rank below. Green: top third (gives up "
               "the most). Yellow: middle. Red: bottom third.")
    for col, data, title in zip(st.columns(2), [joined, joined[joined["pos"] == pos]],
                                ["To all players", f"To {pos}s"]):
        fig = allowed_map(data, team_games, opp, title)
        col.pyplot(fig)
        plt.close(fig)


def matchup_summary(box, pid, opp, pos, team):
    st.subheader("Matchup summary")
    cur = box[box["season"] == SEASON]
    mine = box[box["athlete_id"] == pid]
    season, history = mine[mine["season"] == SEASON], mine[mine["opponent_team_abbreviation"] == opp]
    line = lambda g: f"{g['points'].mean():.1f} pts, {g['rebounds'].mean():.1f} reb, {g['assists'].mean():.1f} ast"
    lines = []
    rank = ranks(allowed(cur), pos)
    if opp in rank.index:
        lines.append(f"**Matchup:** against position {pos}, {opp} ranks #{rank.loc[opp, 'points']} in points, "
                     f"#{rank.loc[opp, 'rebounds']} in rebounds and #{rank.loc[opp, 'assists']} in assists (1 = easiest).")
    if len(season):
        lines.append(f"**Form:** {line(season)} this season; {line(season.tail(5))} over the last 5.")
    if len(history):
        lines.append(f"**History:** {line(history)} in {len(history)} games vs {opp} since 2016.")
    try:
        shots = load_shots(SEASON)
        own = shots[shots["athlete_id"] == pid]
        joined = shots.merge(cur[["game_id", "athlete_id", "opponent_team_abbreviation", "pos"]],
                             on=["game_id", "athlete_id"])
        games = joined.groupby("opponent_team_abbreviation")["game_id"].nunique()
        given = joined[joined["pos"] == pos].groupby(["opponent_team_abbreviation", "zone"])["points"].sum()
        order = given.unstack(fill_value=0).div(games, axis=0).rank(ascending=False, method="min")
        if len(own) and opp in order.index:
            zone = own["zone"].mode().iloc[0]
            lines.append(f"**Shooting:** {(own['zone'] == zone).mean():.0%} of his shots are in the {zone.lower()} "
                         f"zone ({own.loc[own['zone'] == zone, 'made'].mean():.0%} made), where {opp} ranks "
                         f"#{order.loc[opp, zone]:.0f} against position {pos}.")
    except Exception:
        lines.append("**Shooting:** shot data unavailable.")
    schemes = load_schemes()
    if opp in schemes.index:
        kind = schemes.loc[opp, "scheme"]
        same = season[season["opponent_team_abbreviation"].map(schemes["scheme"]) == kind]
        result = f"{line(same)} in {len(same)} games against that type" if len(same) else "no games against that type yet"
        lines.append(f"**Scheme:** {opp} is rated {kind.lower()}; {result}.")
    comps = similar(cur, pid, opp)
    if not comps.empty:
        lines.append(f"**Similar players:** {comps['Fantasy vs own avg'].mean():+.1f} fantasy points vs their own "
                     f"averages against {opp} ({len(comps)} games).")
    report = injuries()
    mates = set(cur.loc[cur["team_abbreviation"] == team, "athlete_display_name"])
    out = report[report["Player"].isin(mates) & (report["Status"] == "Out")]["Player"]
    name = mine["athlete_display_name"].iloc[-1]
    status = report.loc[report["Player"] == name, "Status"]
    lines.append(f"**Health:** {status.iloc[0] if len(status) else 'not on the injury report'}. "
                 f"Teammates out: {', '.join(n for n in out if n != name) or 'none listed'}.")
    st.markdown("\n".join(f"- {text}" for text in lines))


def back_to_backs(box, pid, team):
    since = st.slider("Include seasons from", FIRST, SEASON, SEASON, key=f"b2b_since_{pid}",
                      help="The number is the year a season ends.")
    # Every date each team played, so a game the player sat out still counts
    dates = box[["team_abbreviation", "game_date"]].drop_duplicates()
    played = set(zip(dates["team_abbreviation"], pd.to_datetime(dates["game_date"])))
    day, _ = next_slate()
    if day is not None and (team, pd.Timestamp(day - timedelta(days=1))) in played:
        st.warning(f"{team} played the day before {day}, so a game that day would be a back-to-back.")

    games = box[(box["athlete_id"] == pid) & (box["season"] >= since)]
    if games.empty:
        st.info("No games in these seasons.")
        return
    keys = list(zip(games["team_abbreviation"], pd.to_datetime(games["game_date"])))
    second = np.array([(t, d - pd.Timedelta(days=1)) in played for t, d in keys])
    first = np.array([(t, d + pd.Timedelta(days=1)) in played for t, d in keys])
    cols = ["minutes", *STATS, "field_goals_made", "field_goals_attempted"]
    names = {"minutes": "MIN", "field_goals_made": "FGM", "field_goals_attempted": "FGA", **STATS}
    rows = []
    for label, sample in [("Second night of back-to-back", games[second]),
                          ("First night of back-to-back", games[first]),
                          ("Other games", games[~second & ~first]), ("All games", games)]:
        rows.append({"Sample": label, "Games": len(sample), **sample[cols].mean().round(1).rename(names)})
    st.write("**Averages**")
    show(pd.DataFrame(rows))
    for label, sample in [("second night", games[second]), ("first night", games[first])]:
        st.write(f"**Game log: {label} of back-to-backs**")
        if sample.empty:
            st.info("No games.")
        else:
            show(sample.sort_values("game_date", ascending=False)[["season", *LOG]].rename(columns=names))


def defender_view(box, pid, opp, pos):
    cur = box[(box["season"] == SEASON) & (box["team_abbreviation"] == opp)]
    latest = cur.groupby("athlete_id").tail(1)
    out = set(injuries().query("Status == 'Out'")["Player"])
    names, order = {}, {}
    for p in latest.itertuples():
        recent = cur[cur["athlete_id"] == p.athlete_id].tail(5)
        status = " - out" if p.athlete_display_name in out else ""
        names[p.athlete_id] = f"{p.athlete_display_name} ({p.pos}){status}"
        # Healthy players at the same position first, then by recent starts and minutes
        order[p.athlete_id] = (p.athlete_display_name in out, p.pos != pos,
                               -recent["starter"].astype(bool).sum(), -recent["minutes"].mean())
    if not names:
        st.info("No players found for this opponent.")
        return
    defender = st.selectbox("Defender", sorted(names, key=order.get), format_func=names.get,
                            key=f"defender_{pid}_{opp}")
    st.caption("The default is the likely counterpart by position, not a confirmed assignment. "
               "Change it if you know who will guard him.")

    mine, theirs = box[box["athlete_id"] == pid], box[box["athlete_id"] == defender]
    shared = mine.merge(theirs[["game_id", "team_abbreviation"]], on="game_id", suffixes=("", "_def"))
    ids = shared.loc[shared["team_abbreviation"] != shared["team_abbreviation_def"], "game_id"]
    if ids.empty:
        st.info("These two have not played against each other since 2016.")
        return
    met = mine["game_id"].isin(ids)
    cols = ["minutes", *STATS, "field_goals_made", "field_goals_attempted", *DEFENDER_EXTRA]
    labels = {"minutes": "MIN", "field_goals_made": "FGM", "field_goals_attempted": "FGA",
              **STATS, **DEFENDER_EXTRA}
    st.write("**Searched player's averages**")
    show(pd.DataFrame([{"Sample": name, "Games": len(g), **g[cols].apply(pd.to_numeric, errors="coerce")
                        .mean().round(1).rename(labels)}
                       for name, g in [("Facing this defender", mine[met]), ("All other games", mine[~met])]]))
    st.write("**His box scores from every meeting**")
    log = mine[met].sort_values("game_date", ascending=False)[
        ["game_date", "team_abbreviation", "opponent_team_abbreviation", *cols]]
    show(log.rename(columns={"game_date": "Date", "team_abbreviation": "Team",
                             "opponent_team_abbreviation": "Opponent", **labels}))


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
    tabs = st.tabs(["Matchup", "Style", "Game log", "Similar players", "Injuries & news", "Shot chart", "Prop line", "Without teammates", "Vs defender"])
    table = allowed(cur)
    rank = ranks(table, pos)
    with tabs[0]:
        matchup_summary(box, pid, opp, pos, team)
        nba_context(box, pid, team, opp, SEASON)
        show_matchups("basketball/nba", team, opp, mine["athlete_display_name"].iloc[-1],
                      box[box["season"] == SEASON])
        st.caption(f"What {opp} allows to position {pos} per game. 1 = easiest, 30 = toughest.")
        if opp in rank.index:
            for col, (key, label) in zip(st.columns(4), [("FPTS", "Fantasy pts"), ("points", "Points"),
                                                         ("rebounds", "Rebounds"), ("assists", "Assists")]):
                col.metric(label, f"#{rank.loc[opp, key]}", f"{table.loc[(opp, pos), key]:.1f}", delta_color="off")
    with tabs[1]:
        style_tab(mine[mine["season"] == SEASON], cur, opp, pos)
    with tabs[2]:
        games = mine[mine["season"] == SEASON]
        show(pd.DataFrame([{"Sample": label, **g[list(STATS)].mean().round(1).rename(STATS)}
                           for label, g in [("Season", games), ("Last 5", games.tail(5))]]))
        game_log(games)
    with tabs[2]:
        st.subheader(f"History vs {opp} (since {FIRST})")
        history = mine[mine["opponent_team_abbreviation"] == opp]
        if history.empty:
            st.info("No games against this team since 2016.")
        else:
            game_log(history)
        st.subheader("Back-to-backs")
        back_to_backs(box, pid, team)
    with tabs[3]:
        comps = similar(cur, pid, opp)
        if comps.empty:
            st.info("No comparable players have faced this team yet.")
        else:
            show(comps)
    with tabs[8]:
        defender_view(box, pid, opp, pos)
    with tabs[7]:
        without_teammates(box, pid, team, SEASON, PROP_STATS,
                          ("athlete_id", "athlete_display_name", "team_abbreviation", "game_id"), pid)
    with tabs[6]:
        report = injuries()
        name_now = mine["athlete_display_name"].iloc[-1]
        mates = set(box.loc[(box["season"] == SEASON) & (box["team_abbreviation"] == team), "athlete_display_name"])
        notes = [f"Player is listed as {s}. Wait for final news."
                 for s in report.loc[report["Player"] == name_now, "Status"]]
        out = report[report["Player"].isin(mates - {name_now}) & (report["Status"] == "Out")]["Player"]
        if len(out):
            notes.append(f"Teammates out: {', '.join(out)}. His role may change; check the Without teammates tab.")
        peers = box[(box["season"] == SEASON) & (box["pos"] == pos)]
        line_checker(mine, PROP_STATS, SEASON, opp, "opponent_team_abbreviation", ["season", "game_date"], pid,
                     peers, "game_id", notes)
    with tabs[5]:
        shot_chart(box, pid, opp, pos)
    with tabs[4]:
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
    matchups, props, popular = st.tabs(["Best matchups", "Prop lines", "Popular bets"])
    with popular:
        popular_bets("NBA", box.loc[box["season"] == SEASON, "athlete_display_name"].dropna())
    with matchups:
        best_matchups(box)
    with props:
        prop_lines(box)


main()
