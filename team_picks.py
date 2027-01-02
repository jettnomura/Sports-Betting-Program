"""Team picks: spread, total and winner leans from season scoring. Source: ESPN's unofficial feed."""
import json
import urllib.request
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

BASE = "https://site.api.espn.com/apis/site/v2/sports"
NOW = datetime.now(timezone.utc)
FOOTBALL_YEAR, HOOPS_YEAR = NOW.year - (NOW.month < 7), NOW.year + (NOW.month >= 9)
# path, season, home advantage in points, gap from the line needed to call a lean, scoreboard filter
SPORTS = {
    "NFL": ("football/nfl", FOOTBALL_YEAR, 1.5, 3, ""),
    "NBA": ("basketball/nba", HOOPS_YEAR, 2.5, 4, ""),
    "College football": ("football/college-football", FOOTBALL_YEAR, 2.5, 4, "?groups=80&limit=300"),
    "College basketball": ("basketball/mens-college-basketball", HOOPS_YEAR, 3.0, 4, "?groups=50&limit=500"),
}


@st.cache_data(ttl=900, show_spinner=False)
def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)


def results(path, team_id, season):
    """(points for, points against) for each finished game, oldest first."""
    games = []
    for kind in (2, 3):  # regular season, then postseason
        data = get(f"{BASE}/{path}/teams/{team_id}/schedule?season={season}&seasontype={kind}")
        for event in data.get("events", []):
            comp = event["competitions"][0]
            if not comp["status"]["type"]["completed"]:
                continue
            scores = {str(c["team"]["id"]): float(c["score"]["value"]) for c in comp["competitors"]}
            mine = scores.pop(str(team_id))
            games.append((mine, next(iter(scores.values()))))
    return pd.DataFrame(games, columns=["for", "against"])


def project(home, away, advantage):
    """Blend each offense with the other defense; recent games count a third."""
    def form(games):
        return (2 * games.mean() + games.tail(5).mean()) / 3
    h, a = form(home), form(away)
    home_points = (h["for"] + a["against"]) / 2 + advantage / 2
    away_points = (a["for"] + h["against"]) / 2 - advantage / 2
    return home_points, away_points


def favorite_margin(odds, home_abbr):
    """The line as expected home margin, from text such as 'KC -3.5'."""
    words = str(odds.get("details") or "").split()
    if words == ["EVEN"]:
        return 0.0
    if len(words) == 2:
        try:
            return -float(words[1]) if words[0] == home_abbr else float(words[1])
        except ValueError:
            return None
    return None


def save(game, market, pick, line, rating):
    st.session_state.setdefault("bets", []).append(
        {"Player": game, "Opponent": "", "Stat": market, "Pick": pick, "Line": line,
         "Rating": rating, "Result": "Pending"})


st.title("Team picks")
sport = st.radio("Sport", list(SPORTS), horizontal=True)
path, season, advantage, needed, query = SPORTS[sport]
try:
    events = get(f"{BASE}/{path}/scoreboard{query}").get("events", [])
except Exception as error:
    st.error(f"Games could not be loaded: {error}")
    events = []
events = {e["id"]: e for e in events if e["status"]["type"]["state"] == "pre"}
if not events:
    st.info("No upcoming games on the scoreboard.")
    st.stop()
event = events[st.selectbox("Game", list(events), format_func=lambda i: events[i]["name"])]
comp = event["competitions"][0]
teams = {c["homeAway"]: c["team"] for c in comp["competitors"]}
home, away = teams["home"], teams["away"]
try:
    home_games, away_games = (results(path, t["id"], season) for t in (home, away))
except Exception as error:
    st.error(f"Team results could not be loaded: {error}")
    st.stop()

st.dataframe(pd.DataFrame([
    {"Team": t["displayName"], "Games": len(g), "Wins": int((g["for"] > g["against"]).sum()),
     "Scored": round(g["for"].mean(), 1), "Allowed": round(g["against"].mean(), 1),
     "Last 5 scored": round(g["for"].tail(5).mean(), 1), "Last 5 allowed": round(g["against"].tail(5).mean(), 1)}
    for t, g in ((away, away_games), (home, home_games))]), hide_index=True, width="stretch")

if min(len(home_games), len(away_games)) < 5:
    st.info("At least five finished games per team are needed for picks.")
    st.stop()
neutral = comp.get("neutralSite", False)
home_points, away_points = project(home_games, away_games, 0 if neutral else advantage)
margin, total = home_points - away_points, home_points + away_points
st.subheader(f"Projected: {away['abbreviation']} {away_points:.0f}, {home['abbreviation']} {home_points:.0f}")

odds = (comp.get("odds") or [{}])[0] or {}
game = f"{away['abbreviation']} at {home['abbreviation']}"
line = favorite_margin(odds, home["abbreviation"])
picks = [("Winner", home["abbreviation"] if margin > 0 else away["abbreviation"], f"by {abs(margin):.1f}",
          "Lean" if abs(margin) >= needed else "Close", None)]
if line is not None:
    gap = margin - line
    side, number = (home, -line) if gap > 0 else (away, line)
    picks.append(("Spread", f"{side['abbreviation']} {number:+g}", f"{abs(gap):.1f} points from the line",
                  "Lean" if abs(gap) >= needed else "No clear edge", number))
if odds.get("overUnder") is not None:
    gap = total - odds["overUnder"]
    picks.append(("Total", f"{'Over' if gap > 0 else 'Under'} {odds['overUnder']:g}",
                  f"{abs(gap):.1f} points from the line", "Lean" if abs(gap) >= needed else "No clear edge",
                  odds["overUnder"]))
for market, pick, detail, rating, number in picks:
    a, b = st.columns([4, 1])
    a.write(f"**{market}: {pick}** · {rating} ({detail})")
    b.button("Save", key=f"{event['id']}_{market}", on_click=save, args=(game, market, pick, number, rating))
if len(picks) == 1:
    st.caption("Spread and total are not posted for this game yet.")

if sport in ("NFL", "NBA"):
    st.write("**Players listed as out**")
    try:
        report = {str(t.get("id")): t["injuries"] for t in get(f"{BASE}/{path}/injuries")["injuries"]}
        for team in (away, home):
            out = [i["athlete"]["displayName"] for i in report.get(str(team["id"]), []) if i.get("status") == "Out"]
            st.write(f"{team['abbreviation']}: {', '.join(out) or 'none listed'}")
    except Exception:
        st.write("Injury list unavailable.")
st.caption("A simple scoring average. It does not adjust for injuries, rest, weather or strength of schedule "
           "(a big gap in college), and it has not been tested against past lines.")
