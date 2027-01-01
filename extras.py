"""Game context: lines, rest, weather, usage, pace and red zone work."""
import json
import urllib.request

import pandas as pd
import streamlit as st

# Home stadium latitude, longitude
STADIUMS = dict((t, (float(a), float(o))) for t, a, o in (x.split(",") for x in """
ARI,33.53,-112.26 ATL,33.76,-84.40 BAL,39.28,-76.62 BUF,42.77,-78.79 CAR,35.23,-80.85 CHI,41.86,-87.62
CIN,39.10,-84.52 CLE,41.51,-81.70 DAL,32.75,-97.09 DEN,39.74,-105.02 DET,42.34,-83.05 GB,44.50,-88.06
HOU,29.68,-95.41 IND,39.76,-86.16 JAX,30.32,-81.64 KC,39.05,-94.48 LA,33.95,-118.34 LAC,33.95,-118.34
LV,36.09,-115.18 MIA,25.96,-80.24 MIN,44.97,-93.26 NE,42.09,-71.26 NO,29.95,-90.08 NYG,40.81,-74.07
NYJ,40.81,-74.07 PHI,39.90,-75.17 PIT,40.45,-80.02 SEA,47.60,-122.33 SF,37.40,-121.97 TB,27.98,-82.50
TEN,36.17,-86.77 WAS,38.91,-76.86""".split()))


@st.cache_data(ttl=1800, show_spinner=False)
def get_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def nfl_context(games, plays, pid, team, season):
    st.subheader("Game context")
    if not games.empty:
        g = games.sort_values("week").iloc[0]
        home = g["home_team"] == team
        spread, total = g.get("spread_line"), g.get("total_line")
        a, b, c = st.columns(3)
        if pd.notna(spread):  # positive spread_line means the home team is favored
            a.metric("Team spread", f"{-spread if home else spread:+g}")
        if pd.notna(total):
            b.metric("Game total", f"{total:g}")
        rest, theirs = g.get("home_rest" if home else "away_rest"), g.get("away_rest" if home else "home_rest")
        if pd.notna(rest):
            c.metric("Days of rest", f"{rest:.0f}", f"opponent {theirs:.0f}", delta_color="off")
        if g.get("roof") in ("dome", "closed"):
            st.write("**Weather:** indoors.")
        elif g.get("location") != "Neutral" and g["home_team"] in STADIUMS:
            try:
                lat, lon = STADIUMS[g["home_team"]]
                data = get_json(f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
                                "&hourly=temperature_2m,precipitation_probability,wind_speed_10m"
                                "&temperature_unit=fahrenheit&wind_speed_unit=mph&timezone=America%2FNew_York"
                                f"&start_date={g['gameday']}&end_date={g['gameday']}")["hourly"]
                hour = int(str(g.get("gametime") or "13:00")[:2])
                st.write(f"**Kickoff forecast:** {data['temperature_2m'][hour]:.0f}°F, wind "
                         f"{data['wind_speed_10m'][hour]:.0f} mph, {data['precipitation_probability'][hour]}% "
                         "chance of rain or snow. [Open-Meteo](https://open-meteo.com)")
            except Exception:
                st.write("**Weather:** forecast not available yet.")
        if pd.notna(g.get("referee")):
            st.write(f"**Referee:** {g['referee']}")

    cur = plays[plays["season"] == season]
    targets = cur[cur["receiver_player_id"] == pid]
    carries = cur[(cur["rusher_player_id"] == pid) & (cur["rush"] == 1)]
    a, b, c = st.columns(3)
    a.metric("Red zone targets", int((targets["yardline_100"] <= 20).sum()))
    b.metric("Red zone carries", int((carries["yardline_100"] <= 20).sum()))
    if targets["air_yards"].notna().any():
        c.metric("Average target depth", f"{targets['air_yards'].mean():.1f} yds")


def nba_context(box, pid, team, opp, season):
    st.subheader("Game context")
    spread = total = None
    try:
        for e in get_json("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard")["events"]:
            comp = e["competitions"][0]
            teams = {c["team"]["abbreviation"] for c in comp["competitors"]}
            if {team, opp} <= teams and comp.get("odds"):
                odds = comp["odds"][0]
                total = odds.get("overUnder")
                details = str(odds.get("details") or "").split()
                if details == ["EVEN"]:
                    spread = 0.0
                elif len(details) == 2:  # favorite and its number, such as NY -4.5
                    spread = float(details[1]) if details[0] == team else -float(details[1])
    except Exception:
        pass
    a, b, c = st.columns(3)
    a.metric(f"{team} spread", "Not posted" if spread is None else f"{spread:+g}")
    b.metric("Game total", "Not posted" if total is None else f"{total:g}")
    c.metric(f"{team} team total",
             "Not posted" if spread is None or total is None else f"{(total - spread) / 2:.1f}")
    st.caption("Lines from ESPN's feed for today's games. Team total is calculated from the spread and "
               "game total, so a sportsbook's posted number may differ.")

    cur = box[box["season"] == season]
    cols = ["field_goals_attempted", "free_throws_attempted", "turnovers", "offensive_rebounds", "minutes"]
    stats = cur[cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    keys = [cur["team_abbreviation"], cur["game_id"]]
    totals = stats.groupby(keys).sum()
    # Possessions per game is the usual estimate of pace
    possessions = (totals["field_goals_attempted"] + 0.44 * totals["free_throws_attempted"]
                   - totals["offensive_rebounds"] + totals["turnovers"]).groupby(level=0).mean()
    pace = possessions.rank(ascending=False, method="min")

    mine = cur["athlete_id"] == pid
    used = lambda d: d["field_goals_attempted"] + 0.44 * d["free_throws_attempted"] + d["turnovers"]
    team_rows = totals.reindex(pd.MultiIndex.from_arrays([k[mine] for k in keys]))
    played = stats[mine]
    bottom = (played["minutes"] * used(team_rows).to_numpy()).sum()
    a, b, c = st.columns(3)
    if bottom:
        usage = 100 * (used(played) * team_rows["minutes"].to_numpy() / 5).sum() / bottom
        a.metric("Usage rate", f"{usage:.1f}%")
    for col, club in ((b, team), (c, opp)):
        if club in pace.index:
            col.metric(f"{club} pace", f"{possessions[club]:.1f}", f"#{pace[club]:.0f} fastest", delta_color="off")
    dates = sorted(pd.to_datetime(cur.loc[cur["team_abbreviation"] == team, "game_date"].unique()))
    if dates:
        st.write(f"**Last team game:** {dates[-1]:%b %d}")
